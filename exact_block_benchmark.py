"""One/two-step robust options with complete best-response search, not library options.
Finite-horizon rectangular switching of the model between blocks only; the true
fixed-model cross-evaluation uses exactly the same randomized option decisions.
This is a finite-horizon relative-regret adaptation of n-step option planning.
"""
import argparse,json,time
from pathlib import Path
import numpy as np,pandas as pd
from belief_certificate import Game,P
from hybrid_certificate import Hybrid

def exact_blocks(g,length,tol=1e-9,max_iter=80):
 h=Hybrid(g);M=g.M;I=len(g.states);T=g.T
 U=np.zeros(I);E=np.zeros((M,I));worst_dual_gap=0.;calls=0
 # T divisible by 1,2 in the reported experiment
 assert T%length==0
 for end in range(length,T+1,length):
  Unew=np.zeros(I);Enew=np.zeros((M,I))
  def response(t,i,b):
   B=len(b)
   if t==end-length:
    return np.full((B,M),U[i]),np.broadcast_to(E[:,i],(B,M))
   K,_,ns=g.kern[i];D=h.D[t,i];A=D.shape[1];C=np.broadcast_to(D.T,(B,A,M)).copy();F=C.copy()
   for e,j in enumerate(ns):
    k=K[:,:,e].T
    if not np.any(k):continue
    v,w=response(t-1,j,(b[:,None,:]*k[None,:,:]).reshape(B*A,M));C+=k[None,:,:]*v.reshape(B,A,M);F+=k[None,:,:]*w.reshape(B,A,M)
   a=np.argmin(np.einsum('bm,bam->ba',b,C),axis=1);return C[np.arange(B),a],F[np.arange(B),a]
  for i in range(I):
   if length==1:
    K,_,ns=g.kern[i];C=h.D[end,i]+K@U[ns];F=h.D[end,i]+np.sum(K*E[:,ns][:,None,:],axis=2);v,q,w=g.lp(C);Unew[i]=v;Enew[:,i]=F@w;continue
   cs=[];fs=[]
   for q in list(np.eye(M))+[np.ones(M)/M]:
    c,f=response(end,i,q[None,:]);cs.append(c[0]);fs.append(f[0]);calls+=1
   for it in range(max_iter):
    C=np.stack(cs,axis=1);F=np.stack(fs,axis=1);v,q,w=g.lp(C);c,f=response(end,i,q[None,:]);calls+=1;gap=max(0.,v-float(q@c[0]));
    if gap<=tol:break
    cs.append(c[0]);fs.append(f[0])
   else:raise RuntimeError(('uncertified block LP',end,i,gap))
   Unew[i]=v;Enew[:,i]=F@w;worst_dual_gap=max(worst_dual_gap,gap)
  U,E=Unew,Enew;assert np.max(E-U[None,:])<2e-7
 return float(E[:,g.initial].max()),float(U[g.initial]),worst_dual_gap,calls

def main():
 p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=128);p.add_argument('--resume',action='store_true');a=p.parse_args();d=P/'results_expedia';base=pd.read_csv(d/'experiment.csv');s=pd.read_csv(d/'belief_depth3.csv').head(a.n);ref=pd.read_csv(d/'block_benchmark.csv').set_index('index');beta=-json.loads((P/'results_full/pilot.json').read_text())['survey']['coefficients']['Cost'];outpath=d/'exact_block_benchmark.csv';out=pd.read_csv(outpath).to_dict('records') if a.resume and outpath.exists() else [];done={int(x['index']) for x in out}
 for _,r in s.iterrows():
  i=int(r['index']);
  if i in done:continue
  c=base.iloc[i];g=Game(json.loads(c.grid),c.anchor,beta);z={};start=time.perf_counter()
  for b in [1,2]:
   z[f'exact_block{b}_fixed'],z[f'exact_block{b}_switching'],z[f'exact_block{b}_dual_gap'],z[f'exact_block{b}_response_calls']=exact_blocks(g,b)
   # Enlarging the option set cannot worsen the optimized switching bound.
   assert z[f'exact_block{b}_switching']<=ref.loc[i,f'block{b}_switching']+1e-7
  assert z['exact_block2_switching']<=z['exact_block1_switching']+1e-7
  assert z['exact_block2_fixed']<=z['exact_block2_switching']+1e-7
  out.append(dict(index=i,key=r.key,seconds=time.perf_counter()-start,**z));pd.DataFrame(out).to_csv(outpath,index=False)
  if len(out)%16==0:print(len(out),flush=True)
 print(pd.DataFrame(out).select_dtypes('number').mean().to_string())
if __name__=='__main__':main()
