"""Exact zero-regret feasibility on model-support states, no common-support assumption.
Finite horizon, observed event determines next physical state. A zero result is
feasibility under the stated numerical tolerance, not a floating-point exact proof.
"""
from functools import lru_cache
import numpy as np
from belief_certificate import Game,P
from hybrid_certificate import Hybrid

def zero_policy(T,initial,M,kernels,residual,tol=1e-10):
 @lru_cache(None)
 def safe(t,i,B):
  if t==0:return True
  K,R,ns=kernels[i];D=residual[t,i];members=[m for m in range(M) if B>>m&1]
  for a in range(K.shape[1]):
   if np.any(D[members,a]>tol):continue
   good=True
   for e,j in enumerate(ns):
    Be=sum(1<<m for m in members if K[m,a,e]>0)
    if Be and not safe(t-1,j,Be):good=False;break
   if good:return True
  return False
 return safe(T,initial,(1<<M)-1)

def tests():
 # 3-model two-stage counterexample: no common event across all 3 at root,
 # but event 0 leaves models 0 and 1 indistinguishable and requiring opposite actions.
 K0=np.array([[[1.,0.]],[[1.,0.]],[[0.,1.]]]);K1=np.ones((3,2,1));K2=np.ones((3,1,1));kern=[(K0,None,[1,2]),(K1,None,[2]),(K2,None,[2])];D={(2,0):np.zeros((3,1)),(1,1):np.array([[0.,1.],[1.,0.],[0.,0.]]),(1,2):np.zeros((3,1))}
 assert not zero_policy(2,0,3,kern,D);assert np.all(K0.min(axis=0)==0)
 D[1,1][1]=[0.,1.];assert zero_policy(2,0,3,kern,D)
 # Match the common-support shortcut against the general exact recurrence.
 import pandas as pd,json
 d=pd.read_csv(P/'results_expedia/experiment.csv');s=pd.read_csv(P/'results_expedia/belief_depth3.csv');beta=-json.loads((P/'results_full/pilot.json').read_text())['survey']['coefficients']['Cost'];n=0
 for i in s['index']:
  r=d.iloc[int(i)];g=Game(json.loads(r.grid),r.anchor,beta);h=Hybrid(g);assert zero_policy(g.T,g.initial,g.M,g.kern,h.D)==bool(r.common_optimal_policy);n+=1
 print('general support tests passed:',n,'quote contexts + counterexample')
if __name__=='__main__':tests()
