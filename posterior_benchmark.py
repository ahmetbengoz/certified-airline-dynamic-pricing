"""QMDP benchmark (clairvoyant continuation heuristic, replan each period).
Exact evaluation under each fixed hidden model; no Monte Carlo. The heuristic is
not a claim to reproduce a paper-specific algorithm or an exact Bayesian policy.
"""
import json,time
import numpy as np,pandas as pd
from belief_certificate import Game,P

def qmdp(g,q):
 def rec(t,i,b):
  if t==0:return np.zeros_like(b)
  K,R,ns=g.kern[i];Q=R+np.sum(K*g.O[:,t-1,ns][:,None,:],axis=2);a=np.argmax(b@Q,axis=1);r=R[:,a].T.copy();k=K[:,a,:].transpose(1,0,2)
  for e,j in enumerate(ns):
   ke=k[:,:,e];active=np.any(ke>0,axis=1)
   if np.any(active):r[active]+=ke[active]*rec(t-1,j,b[active]*ke[active])
  return r
 v=rec(g.T,g.initial,(q/g.Z)[None,:])[0];r=1-v/g.Z;assert r.min()>-1e-8;return np.maximum(0,r)

def main():
 p=P/'results_expedia';base=pd.read_csv(p/'experiment.csv');d=pd.read_csv(p/'belief_depth3.csv');h=pd.read_csv(p/'hybrid_certificate.csv').set_index('index');records={r['index']:r for r in json.loads((p/'belief_depth3_policies.json').read_text())};beta=-json.loads((P/'results_full/pilot.json').read_text())['survey']['coefficients']['Cost'];out=[];pols=[]
 for _,r in d.iterrows():
  i=int(r['index']);c=base.iloc[i];g=Game(json.loads(c.grid),c.anchor,beta);t=time.perf_counter();s=records[i]['feasible'];G=np.column_stack([np.maximum(0,g.base)]+[g.response(np.array(q),3,False) for q in s['priors']]);assert abs(g.lp(G)[0]-s['upper'])<1e-8
  # Conventional uniform-prior expected-revenue weighting uses q proportional to oracle revenue.
  # Uniform normalized regret and robust dual are additional, clearly distinguished variants.
  qs=[g.Z/g.Z.sum(),np.ones(g.M)/g.M,np.array(s['best_prior'])];cols=[qmdp(g,q) for q in qs];G2=np.column_stack([G,*cols]);ub,q,w=g.lp(G2);bound=min(ub,r.combined_upper);lb=h.loc[i,'hybrid_lower'];assert lb<=bound+1e-7
  out.append(dict(index=i,key=r.key,qmdp_uniform_revenue=cols[0].max(),qmdp_uniform_regret=cols[1].max(),qmdp_dual=cols[2].max(),prefix_upper=r.prefix_upper,combined_upper=bound,hybrid_lower=lb,certified_gap=max(0,bound-lb),seconds=time.perf_counter()-t));pols.append(dict(index=i,qmdp_priors=[q.tolist() for q in qs],weights=w.tolist()))
 d=pd.DataFrame(out);d.to_csv(p/'posterior_benchmark.csv',index=False);(p/'posterior_policies.json').write_text(json.dumps(pols));print(d.select_dtypes('number').mean())
if __name__=='__main__':main()
