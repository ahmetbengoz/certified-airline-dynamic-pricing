"""Out-of-grid stress tests and central nominal benchmark.
Fit policy only on six original models; evaluate additional fixed scenarios without retraining.
The finite six-model certificate does not extend to off-grid scenarios.
"""
import itertools,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import linprog
from scipy.special import softmax
from expedia_experiment import MODELS,W
P=Path(__file__).parent

def run(grid,anchor,beta,ci):
 train=[(c,r,beta) for c,r in MODELS]; interior=list(itertools.product([.4,.475,.55,.625,.7],[0.,.2,.4,.6,.8],[beta])); expanded=list(itertools.product([.2,.3,.4,.55,.7,.8,.9],[-.4,0.,.4,.8],[beta])); sensitivity=list(itertools.product([.4,.55,.7],[0.,.4,.8],ci));models=list(dict.fromkeys(train+interior+expanded+sensitivity));M=len(models);mid=models.index((.55,.4,beta));idxsets={n:[models.index(x) for x in z] for n,z in [('train',train),('interior',interior),('expanded',expanded),('beta_ci',sensitivity)]};S=list(itertools.product(range(3),repeat=2));idx={s:i for i,s in enumerate(S)};initial=idx[(2,2)];A=len(grid)**2;p=np.array(list(itertools.product(grid,repeat=2)));K=np.zeros((M,len(S),A,3));R=np.zeros((M,len(S),A));ns=[]
 for i,s in enumerate(S):
  active=np.array(s)>0;pp=p*active;ns.append([i]+[idx[tuple(q-(j==k) for j,q in enumerate(s))] if s[k] else i for k in range(2)])
  if not active.any():K[:,i,:,0]=1;continue
  ref=pp.sum(-1,keepdims=True)/active.sum()
  for m,(c,r,b) in enumerate(models):
   u=np.log(c/(2*(1-c)))-b*(pp-anchor)/100-r*b*np.abs(pp-ref)/100;u=np.where(active,u,-np.inf);v=.8*softmax(np.c_[np.zeros(A),u],axis=-1)[:,1:];K[m,i,:,1:]=v;K[m,i,:,0]=1-v.sum(-1);R[m,i,:]=(v*pp).sum(-1)
 ns=np.array(ns);N0=len(W);wide=idxsets['expanded'];WK=np.concatenate([np.einsum('wm,miae->wiae',W,K[:6]),K[mid:mid+1],K[wide],K[wide].mean(axis=0,keepdims=True),K[wide].mean(axis=0,keepdims=True)],axis=0);WR=np.concatenate([np.einsum('wm,mia->wia',W,R[:6]),R[mid:mid+1],R[wide],R[wide].mean(axis=0,keepdims=True),R[wide].mean(axis=0,keepdims=True)],axis=0);N=len(WK);O=np.zeros((M,len(S)));V=np.zeros((N,len(S)));E=np.zeros((M,N,len(S)))
 for _ in range(8):
  on=np.empty_like(O);vn=np.empty_like(V);en=np.empty_like(E)
  for i,succ in enumerate(ns):
   on[:,i]=(R[:,i]+np.einsum('mae,me->ma',K[:,i],O[:,succ])).max(-1)
   q=WR[:,i]+np.einsum('wae,we->wa',WK[:,i],V[:,succ]);q[6]=np.min(R[:6,i]+np.einsum('mae,e->ma',K[:6,i],V[6,succ]),axis=0);q[-1]=np.min(R[wide,i]+np.einsum('mae,e->ma',K[wide,i],V[-1,succ]),axis=0);a=q.argmax(-1);vn[:,i]=q.max(-1);en[:,:,i]=R[:,i,a]+np.sum(K[:,i,a,:]*E[:,:,succ],axis=-1)
  O,V,E=on,vn,en
 G=np.maximum(0,(O[:,initial,None]-E[:,:,initial])/O[:,initial,None]);g=G[:6,:N0];n=g.shape[1];r=linprog(np.r_[np.zeros(n),1],A_ub=np.c_[g,-np.ones(6)],b_ub=np.zeros(6),A_eq=[np.r_[np.ones(n),0]],b_eq=[1],bounds=[(0,None)]*(n+1),method='highs');assert r.success; mix=G[:,:N0]@r.x[:-1];ans={}
 h=G[wide,:];n=h.shape[1];r2=linprog(np.r_[np.zeros(n),1],A_ub=np.c_[h,-np.ones(len(wide))],b_ub=np.zeros(len(wide)),A_eq=[np.r_[np.ones(n),0]],b_eq=[1],bounds=[(0,None)]*(n+1),method='highs');assert r2.success;wmix=G@r2.x[:-1];assert wmix[wide].max()<=mix[wide].max()+1e-8
 for name,ids in idxsets.items():
  for key,val in [('nominal_low',G[:,0]),('nominal_mid',G[:,N0]),('rectangular',G[:,6]),('average',G[:,7]),('mixture',mix),('wide_mixture',wmix)]:ans[name+'_'+key]=float(val[ids].max())
 return ans

def main():
 out=P/'results_expedia';d=pd.read_csv(out/'experiment.csv');d['hash']=[hashlib.sha256(('stress20261202|'+'|'.join(row)).encode()).hexdigest() for row in d[['origin','dest','carrier','flight_date']].itertuples(index=False,name=None)];d=d.sort_values('hash').head(128);survey=json.loads((P/'results_full/pilot.json').read_text())['survey'];beta=-survey['coefficients']['Cost'];ci=sorted(-np.array(survey['bootstrap_ci']['Cost']));res=[]
 for i,r in d.iterrows():
  v=run(json.loads(r.grid),r.anchor,beta,ci);assert abs(v['train_mixture']-r.mixture_upper)<1e-8;res.append({'index':int(i),**v})
 result=pd.DataFrame(res);result.to_csv(out/'stress_subset.csv',index=False);print(result.drop(columns='index').mean().to_string())
if __name__=='__main__':main()
