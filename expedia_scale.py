"""Deterministic capacity sensitivity; not actual observed aircraft inventory."""
import hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
from multiproduct import batch
P=Path(__file__).parent;out=P/'results_expedia';d=pd.read_csv(out/'cases.csv');d['hash']=[hashlib.sha256(('scale20261202|'+'|'.join(row)).encode()).hexdigest() for row in d[['origin','dest','carrier','flight_date']].itertuples(index=False,name=None)];d=d.sort_values('hash');beta=-json.loads((P/'results_full/pilot.json').read_text())['survey']['coefficients']['Cost'];results=[]
for cap,T,n in [(2,8,96),(5,20,96),(10,40,24)]:
 sub=d.head(n);print('starting',cap,T,n,flush=True)
 for D,g in sub.groupby(sub.grid.map(lambda s:len(json.loads(s)))):
  grids=np.array([json.loads(x) for x in g.grid]);a=g.anchor.to_numpy();ix=g.index.to_numpy();step=8 if cap<=5 else 3
  for j in range(0,len(g),step):
   rows=batch(grids[j:j+step],a[j:j+step],beta,cap=(cap,cap),T=T);results.extend([{'index':int(i),'capacity_each':cap,'horizon':T,**r} for i,r in zip(ix[j:j+step],rows)])
 pd.DataFrame(results).to_csv(out/'scale.csv',index=False)
 print('completed',cap,flush=True)
