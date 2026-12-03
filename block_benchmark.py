"""Block-rectangular, library-option regret benchmark, inspired by option planning.
Nature may switch model between blocks, not within a block. Nature selects model
before the private option draw at each boundary. Not a reproduction of Rigter et al.
"""
import json,time
import numpy as np,pandas as pd
from belief_certificate import Game,P
from hybrid_certificate import Hybrid

def block(g,b):
 H=Hybrid(g);pol=np.stack(g.policies);M=g.M;N=len(pol);I=len(g.states);T=g.T;U=np.zeros(I);E=np.zeros((M,I));
 # start from terminal, permit a shorter first block if T not divisible by b
 for end in list(range(b,T,b))+[T]:
  start=end-b if end%b==0 else end-end%b
  V=np.broadcast_to(U[None,None,:],(M,N,I)).copy();W=np.broadcast_to(E[:,None,:],(M,N,I)).copy()
  for t in range(start+1,end+1):
   vn=np.empty_like(V);wn=np.empty_like(W)
   for i,(K,R,ns) in enumerate(g.kern):
    a=pol[:,t,i];k=K[:,a,:];d=H.D[t,i][:,a];vn[:,:,i]=d+np.sum(k*V[:,:,ns],axis=2);wn[:,:,i]=d+np.sum(k*W[:,:,ns],axis=2)
   V,W=vn,wn
  for i in range(I):
   u,_,w=g.lp(V[:,:,i]);U[i]=u;E[:,i]=W[:,:,i]@w
  assert np.all(E<=U[None,:]+2e-7),(end,b,(E-U[None,:]).max())
 return E[:,g.initial].max(),U[g.initial]

def main():
 p=P/'results_expedia';base=pd.read_csv(p/'experiment.csv');d=pd.read_csv(p/'belief_depth3.csv');beta=-json.loads((P/'results_full/pilot.json').read_text())['survey']['coefficients']['Cost'];out=[]
 for _,r in d.iterrows():
  i=int(r['index']);c=base.iloc[i];g=Game(json.loads(c.grid),c.anchor,beta);z={}
  for b in [1,2,4,8]:z[f'block{b}_fixed'],z[f'block{b}_switching']=block(g,b)
  assert abs(z['block8_fixed']-r.baseline_upper)<1e-7
  out.append(dict(index=i,key=r.key,**z))
  if len(out)%32==0:print(len(out),flush=True)
 d=pd.DataFrame(out);d.to_csv(p/'block_benchmark.csv',index=False);print(d.mean(numeric_only=True))
if __name__=='__main__':main()
