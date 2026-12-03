"""Deterministic mechanism ablations on all 244 real quote-derived contexts."""
from pathlib import Path
import pandas as pd, json, numpy as np
from pilot import dp_case
P=Path(__file__).parent
r=json.loads((P/'results_full/pilot.json').read_text()); beta=-r['survey']['coefficients']['Cost'];cases=r['cases'];records=[]
experiments={'asymmetry_only_conv40':[(.4,0),(.4,.4),(.4,.8)],'asymmetry_only_conv70':[(.7,0),(.7,.4),(.7,.8)],'conversion_only':[(.4,0),(.7,0)]}
for label,models in experiments.items():
 print(label,flush=True)
 for i,c in enumerate(cases):
  z=dp_case(c['grid'],c['anchor'],beta,models=models)
  records.append({**{k:c[k] for k in ['source','market','carrier','date']},'experiment':label,**{k:z[k] for k in ['nominal_worst_regret','rectangular_worst_regret','average_kernel_worst_regret','best_library_deterministic','mixture_upper','two_step_lower','certificate_gap']}})
 pd.DataFrame(records).to_csv(P/'results_full/ablation.csv',index=False)
d=pd.DataFrame(records);print(d.groupby('experiment')[['nominal_worst_regret','mixture_upper','two_step_lower','certificate_gap']].agg(['mean','max']).to_string())
