"""History-prefix / common-kernel hybrid lower bound for fixed-model regret.
The posterior is unnormalized probability mass (not q/Z): residuals are normalized.
Each partition contains disjoint model pairs, so their tail bounds can be added.
"""
import itertools,json,time,hashlib,argparse
from pathlib import Path
import numpy as np,pandas as pd
from belief_certificate import Game,P

def matchings(indices):
 if not indices:yield [];return
 a,*rest=indices
 for b in rest:
  for tail in matchings([c for c in rest if c!=b]):yield [(a,b)]+tail
class Hybrid:
 def __init__(self,g):
  self.g=g;M=g.M;I=len(g.states);T=g.T
  self.pairs=np.array(list(itertools.combinations(range(M),2)));pairidx={tuple(x):i for i,x in enumerate(self.pairs)};self.parts=np.array([[pairidx[tuple(sorted(pair))] for pair in p] for p in matchings(list(range(M)))])
  self.L=np.zeros((len(self.pairs)+1,T+1,I));self.D={}
  for t in range(1,T+1):
   for i,(K,R,ns) in enumerate(g.kern):
    D=(g.O[:,t,i,None]-R-np.sum(K*g.O[:,t-1,ns][:,None,:],axis=2))/g.Z[:,None];assert D.min()>-1e-8;D=np.maximum(0,D);self.D[t,i]=D
    kp=K[self.pairs].min(axis=1);dp=D[self.pairs].mean(axis=1)
    self.L[:-1,t,i]=np.min(dp+np.einsum('pae,pe->pa',kp,self.L[:-1,t-1,ns]),axis=1)
    self.L[-1,t,i]=np.min(D.mean(axis=0)+K.min(axis=0)@self.L[-1,t-1,ns])
 def tail(self,t,i,b):
  pp=2*b[:,self.pairs].min(axis=2)*self.L[:-1,t,i]
  return np.maximum(self.g.M*b.min(axis=1)*self.L[-1,t,i],pp[:,self.parts].sum(axis=2).max(axis=1))
 def bound(self,q,depth):
  g=self.g
  def rec(t,i,b,h):
   if t==0:return np.zeros(len(b))
   if h==0:return self.tail(t,i,b)
   K,R,ns=g.kern[i];A=R.shape[1];B=len(b);v=b@self.D[t,i]
   for e,j in enumerate(ns):
    k=K[:,:,e].T
    if np.any(k):v+=rec(t-1,j,(b[:,None,:]*k[None,:,:]).reshape(B*A,g.M),h-1).reshape(B,A)
   return v.min(axis=1)
  return float(rec(g.T,g.initial,q[None,:],min(depth,g.T))[0])

def main():
 p=P/'results_expedia';base=pd.read_csv(p/'experiment.csv');d=pd.read_csv(p/'belief_depth3.csv');records={r['index']:r for r in json.loads((p/'belief_depth3_policies.json').read_text())};beta=-json.loads((P/'results_full/pilot.json').read_text())['survey']['coefficients']['Cost'];out=[]
 for _,r in d.iterrows():
  i=int(r['index']);c=base.iloc[i];g=Game(json.loads(c.grid),c.anchor,beta);h=Hybrid(g);qs=[np.ones(g.M)/g.M]+[np.array(records[i][s]['best_prior']) for s in ['feasible','relaxed']]+[np.eye(g.M)[pair].mean(axis=0) for pair in h.pairs];t=time.perf_counter();lb0=max(h.bound(q,0) for q in qs);# identify strongest priors for prefix using depth-1 screening
  rank=sorted([(h.bound(q,1),j) for j,q in enumerate(qs)],reverse=True);ix=set([0,1,2]+[j for _,j in rank[:3]]);lb1=max(v for v,j in rank);lb2=max(h.bound(qs[j],2) for j in ix);lb3=max(h.bound(qs[j],3) for j in ix);assert lb1>=lb0-1e-8 and lb3>=lb2-1e-8;lb=max(r.combined_lower,lb0,lb1,lb2,lb3);assert lb<=r.combined_upper+1e-7
  out.append(dict(index=i,key=r.key,previous_lower=r.combined_lower,upper=r.combined_upper,partition_lower=lb0,prefix1_lower=lb1,prefix2_lower=lb2,prefix3_lower=lb3,hybrid_lower=lb,hybrid_gap=max(0,r.combined_upper-lb),seconds=time.perf_counter()-t))
  if len(out)%32==0:print(len(out),flush=True)
 d=pd.DataFrame(out);d.to_csv(p/'hybrid_certificate.csv',index=False);print(d.select_dtypes('number').mean(),flush=True)
if __name__=='__main__':main()
