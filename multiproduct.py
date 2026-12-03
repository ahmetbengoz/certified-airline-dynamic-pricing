"""Batched exact DP and restricted minimax game, matching phase-1 design.
No observed bookings: results are model-conditional stress experiments.
"""
import argparse,itertools,json,time
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import linprog
from scipy.special import softmax
from pilot import dp_case
M=6; MODELS=list(itertools.product([.4,.7],[0.,.4,.8])); W=np.r_[np.eye(M),np.ones((2,M))/M,np.array([w*np.eye(M)[m]+(1-w)*np.eye(M)[n] for m,n in itertools.combinations(range(M),2) for w in [.25,.5,.75]])]; N=len(W)
def batch(grids,anchor,beta,cap=(2,2),T=8,arrival=.8):
 B,D=grids.shape; J=len(cap); S=list(itertools.product(*(range(x+1) for x in cap))); I=len(S);idx={s:i for i,s in enumerate(S)};initial=idx[cap];A=D**J
 K=np.zeros((B,M,I,A,J+1));R=np.zeros((B,M,I,A));nexts=[]
 p=grids[:,np.array(list(itertools.product(range(D),repeat=J)))];
 for i,s in enumerate(S):
  active=np.array(s)>0; pp=p*active; ns=[i]+[idx[tuple(q-(j==k) for j,q in enumerate(s))] if s[k] else i for k in range(J)];nexts.append(ns)
  if not active.any():K[:,:,i,:,0]=1;continue
  ref=pp.sum(-1,keepdims=True)/active.sum()
  for m,(conv,r) in enumerate(MODELS):
   u=np.log(conv/(J*(1-conv)))-beta*(pp-anchor[:,None,None])/100-r*beta*(np.abs(pp-ref)*active).sum(-1,keepdims=True)/(100*active.sum())
   u=np.where(active,u,-np.inf);v=arrival*softmax(np.concatenate([np.zeros((B,A,1)),u],axis=-1),axis=-1)[...,1:];K[:,m,i,:,1:]=v;K[:,m,i,:,0]=1-v.sum(-1);R[:,m,i,:]=(v*pp).sum(-1)
 nexts=np.array(nexts);WK=np.einsum('wm,bmiae->bwiae',W,K);WR=np.einsum('wm,bmia->bwia',W,R)
 V=np.zeros((B,N,I)); E=np.zeros((B,M,N,I)); LB=np.zeros((B,I));safe=np.ones((B,I),bool)
 for t in range(1,T+1):
  vnew=np.empty_like(V); enew=np.empty_like(E)
  for i,ns in enumerate(nexts):
   q=WR[:,:,i]+np.einsum('bwae,bwe->bwa',WK[:,:,i],V[:,:,ns]);q[:,M]=np.min(R[:,:,i]+np.einsum('bmae,be->bma',K[:,:,i],V[:,M,ns]),axis=1)
   a=q.argmax(-1);vnew[:,:,i]=q.max(-1)
   # every model evaluates every candidate at its own chosen action
   kk=K[:,:,i][:,:,None,:,:];rr=R[:,:,i][:,:,None,:];ai=a[:,None,:,None,None]
   ka=np.take_along_axis(kk,ai,axis=3).squeeze(3);ra=np.take_along_axis(rr,ai[...,0],axis=3).squeeze(3)
   enew[:,:,:,i]=ra+np.sum(ka*E[:,:,:,ns],axis=-1)
   # Save oracle gaps / minimal kernel for later normalization by final oracle.
  V,E=vnew,enew
  if t==1: Os=[np.zeros((B,M,I))]
  Os.append(V[:,:M].copy())
 O=V[:,:M,initial];revenues=E[:,:,:,initial];assert np.max(revenues-O[:,:,None])<1e-7;assert np.allclose(np.diagonal(revenues[:,:,:M],axis1=1,axis2=2),O)
 G=np.maximum(0,(O[:,:,None]-revenues)/O[:,:,None]); LB=np.zeros((B,I));safe=np.ones((B,I),bool)
 pairs=np.array(list(itertools.combinations(range(M),2))); PL=np.zeros((B,len(pairs),I))
 for t in range(1,T+1):
  lnew=np.empty_like(LB);snew=np.empty_like(safe);pnew=np.empty_like(PL)
  for i,ns in enumerate(nexts):
   Q=R[:,:,i]+np.einsum('bmae,bme->bma',K[:,:,i],Os[t-1][:,:,ns]);Dg=(Os[t][:,:,i,None]-Q)/O[:,:,None];assert Dg.min()>-1e-8;Dg=np.maximum(0,Dg);km=K[:,:,i].min(axis=1);assert np.array_equal(km>0,K[:,:,i].max(axis=1)>0)
   lnew[:,i]=np.min(Dg.mean(axis=1)+np.einsum('bae,be->ba',km,LB[:,ns]),axis=1);snew[:,i]=np.any((Dg.max(axis=1)<1e-10)&np.all((km==0)|safe[:,None,ns],axis=-1),axis=1)
   # Restrict adversary to a pair; less subprobability mass is lost. Each pair is a valid global lower bound.
   pk=K[:,:,i][:,pairs,:,:].min(axis=2);pg=Dg[:,pairs,:].mean(axis=2);pnew[:,:,i]=np.min(pg+np.einsum('bpae,bpe->bpa',pk,PL[:,:,ns]),axis=-1)
  LB,safe,PL=lnew,snew,pnew
 out=[]
 for b in range(B):
  g=G[b];unique=np.unique(g.round(12),axis=1,return_index=True)[1];h=g[:,unique];n=len(unique)
  lp=linprog(np.r_[np.zeros(n),1],A_ub=np.c_[h,-np.ones(M)],b_ub=np.zeros(M),A_eq=[np.r_[np.ones(n),0]],b_eq=[1],bounds=[(0,None)]*(n+1),method='highs');assert lp.success
  ub=lp.fun;lb=LB[b,initial];pairlb=PL[b,:,initial].max();enhanced=max(lb,pairlb);assert enhanced<=ub+1e-8;assert (lb<1e-10)==safe[b,initial] or lb<1e-8
  out.append(dict(nominal_worst_regret=g[:,0].max(),rectangular_worst_regret=g[:,M].max(),average_kernel_worst_regret=g[:,M+1].max(),best_library_deterministic=g.max(axis=0).min(),mixture_upper=ub,envelope_lower=lb,common_optimal_policy=bool(safe[b,initial]),certificate_gap=ub-lb,pair_lower=pairlb,enhanced_lower=enhanced,enhanced_gap=ub-enhanced))
 return out

