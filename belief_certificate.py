"""Finite fixed-model game: exact prefix best responses and delayed revelation.
No observed bookings; all returns are conditional on scenario kernels.
"""
import itertools,json,time,hashlib,argparse
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import softmax
from scipy.optimize import linprog
P=Path(__file__).parent
MODELS=list(itertools.product([.4,.7],[0.,.4,.8]))
class Game:
 def __init__(self,grid,anchor,beta,cap=(2,2),T=8,arrival=.8,models=None,offset=(0.,0.),flight_grids=None):
  models=MODELS if models is None else list(models);self.T=T;self.M=M=len(models);offset=np.asarray(offset,float);flight_grids=[grid,grid] if flight_grids is None else flight_grids;self.states=S=list(itertools.product(*(range(c+1) for c in cap)));idx={s:i for i,s in enumerate(S)};self.initial=idx[cap];self.kern=[]
  for s in S:
   active=np.array(s)>0;p=np.array(list(itertools.product(*[flight_grids[j] if q else [0.] for j,q in enumerate(s)])));n=[idx[s]]+[idx[tuple(q-(j==k) for j,q in enumerate(s))] if s[k] else idx[s] for k in range(2)];K=np.zeros((M,len(p),3));R=np.zeros((M,len(p)))
   for m,(c,r) in enumerate(models):
    if active.any():
     u=np.log(c/((1-c)*np.exp(offset).sum()))+offset[active]-beta*(p[:,active]-anchor)/100-r*beta*np.abs(p[:,active]-p[:,active].mean(axis=1,keepdims=True))/100
     v=arrival*softmax(np.c_[np.zeros(len(p)),u],axis=1)[:,1:];K[m,:,1:][:,active]=v;R[m]=(v*p[:,active]).sum(axis=1)
    K[m,:,0]=1-K[m,:,1:].sum(axis=1)
   self.kern.append((K,R,n))
  I=len(S);self.O=np.zeros((M,T+1,I));tables=[];self.policies=[]
  def build(w,rect=False):
   V=np.zeros((T+1,I));E=np.zeros((M,T+1,I));policy=np.zeros((T+1,I),dtype=int)
   for t in range(1,T+1):
    for i,(K,R,n) in enumerate(self.kern):
     Q=R+K@V[t-1,n];q=Q.min(axis=0) if rect else w@Q;a=np.argmax(q);policy[t,i]=a;V[t,i]=q[a];E[:,t,i]=R[:,a]+np.sum(K[:,a,:]*E[:,t-1,n],axis=1)
   tables.append(E);self.policies.append(policy);return V
  for m in range(M):self.O[m]=build(np.eye(M)[m])
  self.Z=self.O[:,T,self.initial];assert np.all(self.Z>0)
  build(np.ones(M)/M,True);build(np.ones(M)/M)
  for m,n in itertools.combinations(range(M),2):
   for w in [.25,.5,.75]:build(w*np.eye(M)[m]+(1-w)*np.eye(M)[n])
  self.lib=np.stack(tables,axis=1);assert np.allclose(self.lib[:,:M,T,self.initial].diagonal(),self.Z)
  self.base=1-self.lib[:,:,T,self.initial]/self.Z[:,None]
 def response(self,q,depth,reveal):
  def recurse(t,i,b,h):
   B=len(b)
   if t==0:return np.zeros((B,self.M))
   if h==0:
    if reveal:return np.broadcast_to(self.O[:,t,i],(B,self.M))
    C=self.lib[:,:,t,i];return C[:,np.argmax(b@C,axis=1)].T
   K,R,ns=self.kern[i];A=R.shape[1];v=np.broadcast_to(R.T,(B,A,self.M)).copy()
   for e,j in enumerate(ns):
    k=K[:,:,e].T
    if not np.any(k):continue
    post=(b[:,None,:]*k[None,:,:]).reshape(B*A,self.M)
    cont=recurse(t-1,j,post,h-1).reshape(B,A,self.M);v+=k[None,:,:]*cont
   choice=np.argmax(np.einsum('bm,bam->ba',b,v),axis=1)
   return v[np.arange(B),choice,:]
  ret=recurse(self.T,self.initial,(q/self.Z)[None,:],min(depth,self.T))[0];g=1-ret/self.Z
  assert g.min()>-1e-8
  return np.maximum(0,g)
 @staticmethod
 def lp(G):
  M,N=G.shape;r=linprog(np.r_[np.zeros(N),1],A_ub=np.c_[G,-np.ones(M)],b_ub=np.zeros(M),A_eq=[np.r_[np.ones(N),0]],b_eq=[1],bounds=(0,None),method='highs');assert r.success
  q=np.maximum(0,-r.ineqlin.marginals);q=q/q.sum() if q.sum()>0 else np.ones(M)/M
  return r.fun,q,r.x[:-1]
 def solve(self,depth,reveal,iterations=24,tol=1e-9):
  G=np.maximum(0,self.base.copy());priors=[];lower=0.;bestq=np.ones(self.M)/self.M
  for _ in range(iterations):
   upper,q,w=self.lp(G)
   if upper<tol:break
   g=self.response(q,depth,reveal);lb=float(q@g)
   if lb>lower:lower=lb;bestq=q.copy()
   if upper-lb<tol:break
   G=np.column_stack([G,g]);priors.append(q.tolist())
  upper,q,w=self.lp(G);g=self.response(q,depth,reveal);lb=float(q@g)
  if lb>lower:lower=lb;bestq=q.copy()
  assert lower<=upper+1e-7
  return dict(upper=float(upper),lower=float(lower),columns=len(priors),priors=priors,weights=w.tolist(),best_prior=bestq.tolist())
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--n',type=int,default=128);ap.add_argument('--depth',type=int,default=3);ap.add_argument('--tiny',action='store_true');a=ap.parse_args();d=pd.read_csv(P/'results_expedia/experiment.csv');d['key']=d[['origin','dest','carrier','flight_date']].astype(str).agg('|'.join,axis=1);d['hash']=d.key.map(lambda s:hashlib.sha256(('beliefcert-v3|'+s).encode()).hexdigest());d=d.sort_values('hash').head(a.n);beta=-json.loads((P/'results_full/pilot.json').read_text())['survey']['coefficients']['Cost'];out=[];records=[]
 for i,r in d.iterrows():
  t=time.perf_counter();game=Game(json.loads(r.grid),r.anchor,beta,cap=(1,1) if a.tiny else (2,2),T=a.depth if a.tiny else 8)
  if a.tiny:
   sol=game.solve(a.depth,False);rel=game.solve(a.depth,True);assert abs(sol['upper']-rel['upper'])<1e-7;assert sol['upper']-sol['lower']<1e-7
   if a.depth==2:
    from test_exact_adaptive import exhaustive
    exact,_=exhaustive(json.loads(r.grid),r.anchor,beta);assert abs(exact-sol['upper'])<1e-7
   out.append(dict(index=i,key=r.key,exact_upper=sol['upper'],exact_lower=sol['lower'],seconds=time.perf_counter()-t));continue
  sol=game.solve(a.depth,False);rel=game.solve(a.depth,True);base=float(r.mixture_upper);assert sol['upper']<=base+1e-7
  ub=min(sol['upper'],float(r.augmented_mixture_upper));lb=max(rel['lower'],float(r.enhanced_lower));assert lb<=ub+1e-7
  out.append(dict(index=i,key=r.key,baseline_upper=base,augmented_upper=r.augmented_mixture_upper,old_lower=r.enhanced_lower,prefix_upper=sol['upper'],reveal_lower=rel['lower'],combined_upper=ub,combined_lower=lb,combined_gap=ub-lb,feasible_columns=sol['columns'],relaxed_columns=rel['columns'],seconds=time.perf_counter()-t));records.append(dict(index=int(i),feasible=sol,relaxed=rel))
  if len(out)%16==0:print(len(out),flush=True)
 name=f'belief_tiny{a.depth}' if a.tiny else f'belief_depth{a.depth}';pd.DataFrame(out).to_csv(P/f'results_expedia/{name}.csv',index=False);(P/f'results_expedia/{name}_policies.json').write_text(json.dumps(records));print(pd.DataFrame(out).select_dtypes('number').mean(),flush=True)
if __name__=='__main__':main()
