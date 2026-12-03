"""Continuous fixed-model ambiguity: interval DP certificate for a feasible mixture.
No observed bookings. Conversion c and menu penalty r range over [0.4,0.7] x [0,0.8].
All endpoints give exact total purchase-probability bounds; conditional shares do not
vary with c,r. Cells relax fixed parameters to state/action-specific endpoints.
"""
import argparse, heapq, hashlib, itertools, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp, softmax
from belief_certificate import Game
P=Path(__file__).parent
class Cert:
 def __init__(self,grid,anchor,beta,T=8):
  self.g=Game(grid,anchor,beta,T=T); self.T=T; self.M=self.g.M; self.initial=self.g.initial; self.states=self.g.states; self.info=[]
  self.policies=np.stack(self.g.policies); self.n=len(self.policies)
  for i,s in enumerate(self.states):
   active=np.asarray(s)>0
   p=np.array(list(itertools.product(*[grid if q else [0.] for q in s])))
   shares=np.zeros_like(p); logsum=np.zeros(len(p)); spread=np.zeros(len(p))
   if active.any():
    z=-beta*(p[:,active]-anchor)/100; shares[:,active]=softmax(z,axis=1); logsum=logsumexp(z,axis=1)-np.log(2)
    spread=beta*np.abs(p[:,active]-p[:,active].mean(axis=1,keepdims=True))[:,0]/100
   self.info.append((active,p,shares,logsum,spread,self.g.kern[i][2]))
 def interval(self,cells,pols):
  # cells B x (c_lower,c_upper,r_lower,r_upper); return oracle bounds and
  # per-policy revenue bounds. Point cells reproduce exact fixed-model DP.
  cells=np.asarray(cells,float);B=len(cells);I=len(self.states);N=len(pols)
  Ol=np.zeros((B,I));Ou=Ol.copy();Pl=np.zeros((B,N,I));Pu=Pl.copy()
  c0,c1,r0,r1=cells.T;log0=np.log(c0/(1-c0));log1=np.log(c1/(1-c1))
  probs=[]
  for active,p,h,z,d,ns in self.info:
   if active.any():
    lo=.8*expit(log0[:,None]+z-r1[:,None]*d);hi=.8*expit(log1[:,None]+z-r0[:,None]*d)
   else:lo=hi=np.zeros((B,len(p)))
   probs.append((lo,hi))
  for t in range(1,self.T+1):
   aL=np.empty_like(Ol);aU=np.empty_like(Ou);vL=np.empty_like(Pl);vU=np.empty_like(Pu)
   for i,(_,p,h,z,d,ns) in enumerate(self.info):
    lo,hi=probs[i];reward=(p*h).sum(1)
    dl=reward+Ol[:,ns[1:]]@h.T-Ol[:,i,None];du=reward+Ou[:,ns[1:]]@h.T-Ou[:,i,None]
    aL[:,i]=(Ol[:,i,None]+np.minimum(lo*dl,hi*dl)).max(1);aU[:,i]=(Ou[:,i,None]+np.maximum(lo*du,hi*du)).max(1)
    a=pols[:,t,i];hp=h[a];rl=reward[a]+np.einsum('bne,ne->bn',Pl[:,:,ns[1:]],hp)-Pl[:,:,i];ru=reward[a]+np.einsum('bne,ne->bn',Pu[:,:,ns[1:]],hp)-Pu[:,:,i]
    vL[:,:,i]=Pl[:,:,i]+np.minimum(lo[:,a]*rl,hi[:,a]*rl);vU[:,:,i]=Pu[:,:,i]+np.maximum(lo[:,a]*ru,hi[:,a]*ru)
   Ol,Ou,Pl,Pu=aL,aU,vL,vU
  return Ol[:,self.initial],Ou[:,self.initial],Pl[:,:,self.initial],Pu[:,:,self.initial]
 def fit(self,dense):
  cs=np.linspace(.4,.7,dense);rs=np.linspace(0,.8,dense);points=np.array([(c,c,r,r) for c,r in itertools.product(cs,rs)])
  a,b,p,q=self.interval(points,self.policies);assert np.allclose(a,b) and np.allclose(p,q)
  G=np.maximum(0,1-p/a[:,None]);val,prior,w=self.g.lp(G);ix=w>1e-10;assert np.any(ix);return val,self.policies[ix],w[ix]/w[ix].sum()
 def verify(self,pols,w,tol=.001,max_leaves=512):
  def evaluate(cells):
   cells=np.asarray(cells);ol,ou,pl,pu=self.interval(cells,pols)
   assert np.all(ol<=ou+1e-9) and np.all(pl<=pu+1e-9) and np.all(ou>0)
   ub=np.clip(1-pl@w/ou,0,1)
   c=(cells[:,0]+cells[:,1])/2;r=(cells[:,2]+cells[:,3])/2;point=np.c_[c,c,r,r];a,b,p,q=self.interval(point,pols);assert np.allclose(a,b) and np.allclose(p,q)
   lb=np.maximum(0,1-p@w/a);assert np.all(lb<=ub+1e-9)
   return lb,ub
  root=(.4,.7,0.,.8);lb,ub=evaluate([root]);best=float(lb[0]);queue=[(-float(ub[0]),0,root)];serial=1
  while -queue[0][0]-best>tol and len(queue)<max_leaves:
   children=[]
   for _ in range(min(32,len(queue),max_leaves-len(queue))):
    _,_,(a,b,c,d)=heapq.heappop(queue)
    if (b-a)/.3 >= (d-c)/.8:
     m=(a+b)/2;children.extend([(a,m,c,d),(m,b,c,d)])
    else:
     m=(c+d)/2;children.extend([(a,b,c,m),(a,b,m,d)])
   l,u=evaluate(children);best=max(best,float(l.max()))
   for x,y in zip(children,u):heapq.heappush(queue,(-float(y),serial,x));serial+=1
  return best,-queue[0][0],len(queue)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--n',type=int,default=16);ap.add_argument('--max-leaves',type=int,default=8192);ap.add_argument('--out',type=Path,default=P/'results_expedia/continuous.csv');ap.add_argument('--resume',action='store_true');a=ap.parse_args()
 d=pd.read_csv(P/'results_expedia/cases.csv');d['key']=d[['origin','dest','carrier','flight_date']].astype(str).agg('|'.join,axis=1);d['hash']=d.key.map(lambda s:hashlib.sha256(('continuous-cert-v4|'+s).encode()).hexdigest());d=d.sort_values('hash').head(a.n)
 beta=-json.loads((P/'results_full/pilot.json').read_text())['survey']['coefficients']['Cost'];out=pd.read_csv(a.out).to_dict('records') if a.resume and a.out.exists() else []; done={int(x['index']) for x in out}
 for i,r in d.iterrows():
  if i in done: continue
  t=time.perf_counter();cert=Cert(json.loads(r.grid),r.anchor,beta);v,p,w=cert.fit(5);lo,hi,n=cert.verify(p,w,max_leaves=a.max_leaves)
  # Audit independently on a fine mesh and check exact corner oracle values.
  cs=np.linspace(.4,.7,21);rs=np.linspace(0,.8,21);pts=[(c,c,r,r) for c,r in itertools.product(cs,rs)];z,_,e,_=cert.interval(pts,p);mesh=float(np.maximum(0,1-e@w/z).max());assert mesh<=hi+1e-9 and v<=hi+1e-9
  c0=np.array([(c,c,r,r) for c,r in [(c,r) for c in [.4,.7] for r in [0.,.4,.8]]]);z,_,e,_=cert.interval(c0,cert.policies);assert np.allclose(z,cert.g.Z);assert np.allclose(1-e/z[:,None],cert.g.base,atol=1e-9)
  # Finite-scenario minimax optimum provides a lower bound for continuous minimax optimum; this restricted-library fit is NOT that lower bound.
  out.append(dict(index=i,key=r.key,grid_fit=v,mesh_441=mesh,witness_lower=max(lo,mesh),certified_upper=hi,certificate_width=hi-max(lo,mesh),leaves=n,active_policies=len(w),seconds=time.perf_counter()-t));print(len(out),out[-1]['certificate_width'],n,flush=True)
  pd.DataFrame(out).to_csv(a.out,index=False)
 print(pd.DataFrame(out).select_dtypes('number').mean().to_string())
if __name__=='__main__':main()
