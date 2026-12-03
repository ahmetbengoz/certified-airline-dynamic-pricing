"""Independent exhaustive two-period adaptive policy benchmark.
Enumerate every deterministic history policy, then solve its complete mixed minimax game.
"""
import itertools,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import linprog
from expedia_experiment import batch,MODELS
P=Path(__file__).parent

def exhaustive(grid,anchor,beta):
 def acts(s):return list(itertools.product(*[grid if q else [0.] for q in s]))
 def prob(s,p):
  p=np.array(p);active=np.array(s)>0
  if not active.any():return np.tile([1.,0.,0.],(6,1))
  ref=p[active].mean();out=[]
  for conv,r in MODELS:
   u=np.exp(np.log(conv/(2*(1-conv)))-beta*(p[active]-anchor)/100-r*beta*np.abs(p[active]-ref)/100);v=np.zeros(2);v[active]=.8*u/(1+u.sum());out.append([1-v.sum(),*v])
  return np.array(out)
 s=(1,1);successors=[s,(0,1),(1,0)];cont=[np.array([prob(x,a)[:,1:]@a for a in acts(x)]).T for x in successors];E=[]
 for a in acts(s):
  k=prob(s,a);reward=k[:,1:]@a
  for l in itertools.product(*(range(v.shape[1]) for v in cont)):
   E.append(reward+sum(k[:,j]*cont[j][:,l[j]] for j in range(3)))
 E=np.array(E).T;O=E.max(axis=1);G=(O[:,None]-E)/O[:,None];n=G.shape[1];r=linprog(np.r_[np.zeros(n),1],A_ub=np.c_[G,-np.ones(6)],b_ub=np.zeros(6),A_eq=[np.r_[np.ones(n),0]],b_eq=[1],bounds=[(0,None)]*(n+1),method='highs');assert r.success
 return float(r.fun),n

def main():
 p=P/'results_expedia';d=pd.read_csv(p/'cases.csv');d['hash']=[hashlib.sha256(('exact20261202|'+'|'.join(row)).encode()).hexdigest() for row in d[['origin','dest','carrier','flight_date']].itertuples(index=False,name=None)];d=d.sort_values('hash').head(24);beta=-json.loads((P/'results_full/pilot.json').read_text())['survey']['coefficients']['Cost'];out=[]
 for i,r in d.iterrows():
  grid=json.loads(r.grid);v,n=exhaustive(grid,r.anchor,beta);z=batch(np.array([grid]),np.array([r.anchor]),beta,cap=(1,1),T=2)[0];assert z['enhanced_lower']<=v+1e-8 and v<=z['mixture_upper']+1e-8,(v,z);out.append({'index':int(i),'complete_history_policies':n,'exact_minimax':v,**z})
 d=pd.DataFrame(out);d.to_csv(p/'exact_tiny.csv',index=False);print(d[['exact_minimax','enhanced_lower','mixture_upper']].mean(),len(d))
if __name__=='__main__':main()
