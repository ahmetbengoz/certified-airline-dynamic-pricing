"""Finite fixed-model game: exact prefix best responses and delayed revelation.
No observed bookings; all returns are conditional on scenario kernels.
"""
import itertools,json,time,hashlib,argparse
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import softmax
from scipy.optimize import linprog
P=Path(__file__).parent
MODELS=list(itertools.product([.2,.7],[0.,.4,.8]))
class Game:
 def __init__(self,grid,anchor,beta,cap=(2,2),T=8,arrival=.8,models=None,offset=(0.,0.),flight_grids=None):
  models=MODELS if models is None else list(models);self.T=T;self.M=M=len(models);offset=np.asarray(offset,float);flight_grids=[grid,grid] if flight_grids is None else flight_grids;self.states=S=list(itertools.product(*(range(c+1) for c in cap)));idx={s:i for i,s in enumerate(S)};self.initial=idx[cap];self.kern=[]
  self.models=models;self.arrivals=np.broadcast_to(np.asarray(arrival,float),(M,)).copy()
  assert np.all((self.arrivals>0)&(self.arrivals<=1))
  for s in S:
   active=np.array(s)>0;p=np.array(list(itertools.product(*[flight_grids[j] if q else [0.] for j,q in enumerate(s)])));n=[idx[s]]+[idx[tuple(q-(j==k) for j,q in enumerate(s))] if s[k] else idx[s] for k in range(2)];K=np.zeros((M,len(p),3));R=np.zeros((M,len(p)))
   for m,(c,r) in enumerate(models):
    if active.any():
     u=np.log(c/((1-c)*np.exp(offset).sum()))+offset[active]-beta*(p[:,active]-anchor)/100-r*beta*np.abs(p[:,active]-p[:,active].mean(axis=1,keepdims=True))/100
     v=self.arrivals[m]*softmax(np.c_[np.zeros(len(p)),u],axis=1)[:,1:];K[m,:,1:][:,active]=v;R[m]=(v*p[:,active]).sum(axis=1)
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
  M,N=G.shape;r=linprog(np.r_[np.zeros(N),1],A_ub=np.c_[G,-np.ones(M)],b_ub=np.zeros(M),A_eq=[np.r_[np.ones(N),0]],b_eq=[1],bounds=(0,None),method='highs',options={'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10});assert r.success
  q=np.maximum(0,-r.ineqlin.marginals);q=q/q.sum() if q.sum()>0 else np.ones(M)/M
  w=np.maximum(0,r.x[:-1]);w=w/w.sum()
  return float(np.max(G@w)),q,w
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
