"""Linear-time-in-horizon common-kernel certificate for irreducible model regret."""
from pathlib import Path
import pandas as pd,json
from pilot import dp_case
P=Path(__file__).parent
r=json.loads((P/'results_full/pilot.json').read_text());beta=-r['survey']['coefficients']['Cost'];out=[]
for i,c in enumerate(r['cases']):
 z=dp_case(c['grid'],c['anchor'],beta,cert_only=True)
 assert z['envelope_lower']<=c['mixture_upper']+1e-8
 out.append({'case_index':i,**z})
d=pd.DataFrame(out);d.to_csv(P/'results_full/envelope_certificate.csv',index=False);print(d.agg({'envelope_lower':['mean','min','max'],'common_optimal_policy':['sum']}));print('positive envelope',int((d.envelope_lower>1e-10).sum()))
