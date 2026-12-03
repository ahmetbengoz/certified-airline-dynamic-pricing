"""Observation-adaptive policy test on a prespecified deterministic hash subset."""
import hashlib,json
from pathlib import Path
import pandas as pd,numpy as np
from pilot import dp_case
P=Path(__file__).parent;out=P/'results_expedia';d=pd.read_csv(out/'experiment.csv');d['hash']=[hashlib.sha256(('adaptive20261202|'+'|'.join(row)).encode()).hexdigest() for row in d[['origin','dest','carrier','flight_date']].itertuples(index=False,name=None)];d=d.sort_values('hash').head(128);beta=-json.loads((P/'results_full/pilot.json').read_text())['survey']['coefficients']['Cost'];results=[]
for i,r in d.iterrows():
 z=dp_case(json.loads(r.grid),r.anchor,beta,adaptive=True);assert abs(z['mixture_upper']-r.mixture_upper)<1e-8;assert abs(z['envelope_lower']-r.envelope_lower)<1e-8
 results.append({'index':int(i),**{k:z[k] for k in ['nominal_worst_regret','mixture_upper','adaptive_upper','adaptive_lower','envelope_lower','common_optimal_policy','adaptive_columns_added']}})
 if len(results)%16==0:print(len(results),flush=True);pd.DataFrame(results).to_csv(out/'adaptive_subset.csv',index=False)
