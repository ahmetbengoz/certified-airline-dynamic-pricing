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
 B,D=grids.shape; S=list(itertools.product(*(range(x+1) for x in cap))); I=len(S);idx={s:i for i,s in enumerate(S)};initial=idx[cap];A=D**2
 K=np.zeros((B,M,I,A,3));R=np.zeros((B,M,I,A));Km=np.zeros((B,I,A,3));Rm=np.zeros((B,I,A));nexts=[]
 p=grids[:,np.array(list(itertools.product(range(D),repeat=2)))];
 for i,s in enumerate(S):
  active=np.array(s)>0; pp=p*active; ns=[i]+[idx[tuple(q-(j==k) for j,q in enumerate(s))] if s[k] else i for k in range(2)];nexts.append(ns)
  if not active.any():K[:,:,i,:,0]=1;Km[:,i,:,0]=1;continue
  ref=pp.sum(-1,keepdims=True)/active.sum()
  for m,(conv,r) in enumerate(MODELS):
   u=np.log(conv/(2*(1-conv)))-beta*(pp-anchor[:,None,None])/100-r*beta*np.abs(pp-ref)/100
   u=np.where(active,u,-np.inf);v=arrival*softmax(np.concatenate([np.zeros((B,A,1)),u],axis=-1),axis=-1)[...,1:];K[:,m,i,:,1:]=v;K[:,m,i,:,0]=1-v.sum(-1);R[:,m,i,:]=(v*pp).sum(-1)
  u=np.log(.55/(2*(1-.55)))-beta*(pp-anchor[:,None,None])/100-.4*beta*np.abs(pp-ref)/100;u=np.where(active,u,-np.inf);v=arrival*softmax(np.concatenate([np.zeros((B,A,1)),u],axis=-1),axis=-1)[...,1:];Km[:,i,:,1:]=v;Km[:,i,:,0]=1-v.sum(-1);Rm[:,i,:]=(v*pp).sum(-1)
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
 pairs=np.array(list(itertools.combinations(range(M),2))); PL=np.zeros((B,len(pairs),I));Vm=np.zeros((B,I));Em=np.zeros((B,M,I));Ur=np.zeros((B,I));Er=np.zeros((B,M,I))
 for t in range(1,T+1):
  lnew=np.empty_like(LB);snew=np.empty_like(safe);pnew=np.empty_like(PL);vmn=np.empty_like(Vm);emn=np.empty_like(Em);urn=np.empty_like(Ur);ern=np.empty_like(Er)
  for i,ns in enumerate(nexts):
   Q=R[:,:,i]+np.einsum('bmae,bme->bma',K[:,:,i],Os[t-1][:,:,ns]);Dg=(Os[t][:,:,i,None]-Q)/O[:,:,None];assert Dg.min()>-1e-8;Dg=np.maximum(0,Dg);km=K[:,:,i].min(axis=1);assert np.array_equal(km>0,K[:,:,i].max(axis=1)>0)
   lnew[:,i]=np.min(Dg.mean(axis=1)+np.einsum('bae,be->ba',km,LB[:,ns]),axis=1);snew[:,i]=np.any((Dg.max(axis=1)<1e-10)&np.all((km==0)|safe[:,None,ns],axis=-1),axis=1)
   # Restrict adversary to a pair; less subprobability mass is lost. Each pair is a valid global lower bound.
   pk=K[:,:,i][:,pairs,:,:].min(axis=2);pg=Dg[:,pairs,:].mean(axis=2);pnew[:,:,i]=np.min(pg+np.einsum('bpae,bpe->bpa',pk,PL[:,:,ns]),axis=-1)
   # Central nominal model (.55,.4), evaluated against the six original models.
   qm=Rm[:,i]+np.einsum('bae,be->ba',Km[:,i],Vm[:,ns]);am=qm.argmax(-1);vmn[:,i]=qm.max(-1);emk=K[np.arange(B),:,i,am,:];emr=R[np.arange(B),:,i,am];emn[:,:,i]=emr+np.sum(emk*Em[:,:,ns],axis=-1)
   # Rectangular regret-residual benchmark: nature may change model at each action.
   qr=np.max(Dg+np.einsum('bmae,be->bma',K[:,:,i],Ur[:,ns]),axis=1);ar=qr.argmin(-1);urn[:,i]=qr.min(-1);erk=K[np.arange(B),:,i,ar,:];erd=Dg[np.arange(B),:,ar];ern[:,:,i]=erd+np.sum(erk*Er[:,:,ns],axis=-1)
  LB,safe,PL=lnew,snew,pnew;Vm,Em,Ur,Er=vmn,emn,urn,ern
 assert np.all(Er[:,:,initial]<=Ur[:,initial,None]+1e-8)
 gmid=np.maximum(0,(O-Em[:,:,initial])/O);gres=Er[:,:,initial]
 out=[]
 for b in range(B):
  g=G[b];unique=np.unique(g.round(12),axis=1,return_index=True)[1];h=g[:,unique];n=len(unique)
  lp=linprog(np.r_[np.zeros(n),1],A_ub=np.c_[h,-np.ones(M)],b_ub=np.zeros(M),A_eq=[np.r_[np.ones(n),0]],b_eq=[1],bounds=[(0,None)]*(n+1),method='highs');assert lp.success
  ub=lp.fun;lb=LB[b,initial];pairlb=PL[b,:,initial].max();enhanced=max(lb,pairlb);assert enhanced<=ub+1e-8;assert (lb<1e-10)==safe[b,initial] or lb<1e-8
  aug=np.column_stack([g,gmid[b],gres[b]]);na=aug.shape[1];r2=linprog(np.r_[np.zeros(na),1],A_ub=np.c_[aug,-np.ones(M)],b_ub=np.zeros(M),A_eq=[np.r_[np.ones(na),0]],b_eq=[1],bounds=[(0,None)]*(na+1),method='highs');assert r2.success and r2.fun<=ub+1e-8 and enhanced<=r2.fun+1e-8
  out.append(dict(central_nominal=gmid[b].max(),rectangular_residual=gres[b].max(),augmented_mixture_upper=r2.fun,augmented_gap=r2.fun-enhanced,nominal_worst_regret=g[:,0].max(),rectangular_worst_regret=g[:,M].max(),average_kernel_worst_regret=g[:,M+1].max(),best_library_deterministic=g.max(axis=0).min(),mixture_upper=ub,envelope_lower=lb,common_optimal_policy=bool(safe[b,initial]),certificate_gap=ub-lb,pair_lower=pairlb,enhanced_lower=enhanced,enhanced_gap=ub-enhanced))
 return out

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--limit',type=int);a=p.parse_args();d=pd.read_csv(a.out/'cases.csv'); beta=-json.loads((Path(__file__).parent/'results_full/pilot.json').read_text())['survey']['coefficients']['Cost'];d['D']=d.grid.map(lambda s:len(json.loads(s)));d=d.iloc[:a.limit] if a.limit else d
 result=[]
 for D,gg in d.groupby('D'):
  grids=np.array([json.loads(x) for x in gg.grid]);anchors=gg.anchor.to_numpy();ix=gg.index.to_numpy()
  # Independently compare batch code against original implementation on first two cases per grid size.
  r=batch(grids[:2],anchors[:2],beta)
  for j,rr in enumerate(r):
   orig=dp_case(grids[j],anchors[j],beta)
   for k,v in rr.items():
    if k in ['certificate_gap','pair_lower','enhanced_lower','enhanced_gap','central_nominal','rectangular_residual','augmented_mixture_upper','augmented_gap']:continue
    assert abs(float(v)-float(orig[k]))<1e-8,(k,v,orig[k])
  for j in range(0,len(gg),96):
   rr=batch(grids[j:j+96],anchors[j:j+96],beta);result.extend([{'index':int(i),**r} for i,r in zip(ix[j:j+96],rr)])
   if j%960==0:print('grid',D,'done',j+len(rr),'of',len(gg),flush=True)
 out=d.join(pd.DataFrame(result).set_index('index'));out.to_csv(a.out/'experiment.csv',index=False);print(out.select_dtypes('number').iloc[:,-7:].mean(),flush=True)
if __name__=='__main__':main()
