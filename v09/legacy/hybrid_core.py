"""History-prefix / common-kernel hybrid lower bound for fixed-model regret.
The posterior is unnormalized probability mass (not q/Z): residuals are normalized.
Each partition contains disjoint model pairs, so their tail bounds can be added.
"""
import itertools,json,time,hashlib,argparse
from pathlib import Path
import numpy as np,pandas as pd
from game_core import Game,P

def matchings(indices):
 if len(indices)<=1:yield [];return
 if len(indices)%2:
  for unpaired in indices:
   yield from matchings([j for j in indices if j!=unpaired])
  return
 a,*rest=indices
 for b in rest:
  for tail in matchings([c for c in rest if c!=b]):yield [(a,b)]+tail
class Hybrid:
 def __init__(self,g):
  self.g=g;M=g.M;I=len(g.states);T=g.T
  self.pairs=np.array(list(itertools.combinations(range(M),2)),dtype=int).reshape(-1,2);pairidx={tuple(x):i for i,x in enumerate(self.pairs)};self.parts=np.array([[pairidx[tuple(sorted(pair))] for pair in p] for p in matchings(list(range(M)))],dtype=int)
  self.L=np.zeros((len(self.pairs)+1,T+1,I));self.D={}
  for t in range(1,T+1):
   for i,(K,R,ns) in enumerate(g.kern):
    D=(g.O[:,t,i,None]-R-np.sum(K*g.O[:,t-1,ns][:,None,:],axis=2))/g.Z[:,None];assert D.min()>-1e-8;D=np.maximum(0,D);self.D[t,i]=D
    kp=K[self.pairs].min(axis=1);dp=D[self.pairs].mean(axis=1)
    self.L[:-1,t,i]=np.min(dp+np.einsum('pae,pe->pa',kp,self.L[:-1,t-1,ns]),axis=1)
    self.L[-1,t,i]=np.min(D.mean(axis=0)+K.min(axis=0)@self.L[-1,t-1,ns])
 def tail(self,t,i,b):
  if self.g.M==1:return np.zeros(len(b))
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

