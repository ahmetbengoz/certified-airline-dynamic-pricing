"""Dual-guided adaptive policy enrichment on existing quote-derived contexts."""
from pathlib import Path
import pandas as pd,json,argparse
from pilot import dp_case
P=Path(__file__).parent
p=argparse.ArgumentParser();p.add_argument('--start',type=int,default=0);p.add_argument('--stop',type=int,default=244);a=p.parse_args()
r=json.loads((P/'results_full/pilot.json').read_text());beta=-r['survey']['coefficients']['Cost'];out=[]
for i,c in enumerate(r['cases'][a.start:a.stop],a.start):
 if i%20==0:print(i,flush=True)
 z=dp_case(c['grid'],c['anchor'],beta,adaptive=True)
 assert abs(c['mixture_upper']-z['mixture_upper'])<1e-8
 out.append({'case_index':i,**{k:c[k] for k in ['source','market','carrier','date']},**{k:z[k] for k in ['mixture_upper','adaptive_upper','adaptive_lower','adaptive_certificate_gap','adaptive_columns_added']}})
d=pd.DataFrame(out);d.to_csv(P/f'results_full/adaptive_{a.start}_{a.stop}.csv',index=False);print(d[['mixture_upper','adaptive_upper','adaptive_lower','adaptive_certificate_gap','adaptive_columns_added']].mean())
