"""Independent replay from the supplied source files and deterministic held-out case rows.
Full historical/adaptive reproduction is a separate, longer run; this is a targeted audit.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
from pilot import survey,quotes
from expedia_experiment import batch
from expedia_cases import run
from belief_certificate import Game
P=Path(__file__).parent
p=argparse.ArgumentParser();p.add_argument('--survey',type=Path,required=True);p.add_argument('--prices',type=Path,required=True);p.add_argument('--export',type=Path,required=True);p.add_argument('--n',type=int,default=128);a=p.parse_args()
ref=json.loads((P/'private_evidence/pilot.json').read_text());s=survey(a.survey);q,cases=quotes(a.prices)
for k in ['coefficients','bootstrap_ci']:
 for key,v in s[k].items():assert np.allclose(v,ref['survey'][k][key],atol=1e-8,rtol=0),(k,key)
for k in ['respondents','sets','alternatives','test_sets','test_logloss','test_accuracy']:assert np.allclose(s[k],ref['survey'][k],atol=1e-8,rtol=0),k
assert len(cases)==ref['eligible_quote_cases'];assert q==ref['quotes']
out=P/'results_expedia';run(a.export,out);d=pd.read_csv(out/'cases.csv');saved=pd.read_csv(P/'private_evidence/results_expedia/cases.csv');pd.testing.assert_frame_equal(d,saved)
e=pd.read_csv(P/'private_evidence/results_expedia/experiment.csv');d['idx']=d.index;d['hash']=d[['origin','dest','carrier','flight_date']].astype(str).agg('|'.join,axis=1).map(lambda k:hashlib.sha256(('audit-v4|'+k).encode()).hexdigest());d=d.sort_values('hash').head(a.n);d['D']=d.grid.map(lambda s:len(json.loads(s)));beta=-s['coefficients']['Cost'];maxerr=0;count=0
for _,g in d.groupby('D'):
 for st in range(0,len(g),32):
  gg=g.iloc[st:st+32];r=batch(np.array([json.loads(x) for x in gg.grid]),gg.anchor.to_numpy(),beta)
  for i,rec in zip(gg.idx,r):
   for k,v in rec.items():
    z=e.loc[i,k];err=abs(float(v)-float(z));maxerr=max(err,maxerr);assert err<=1e-8,(i,k,v,z)
   count+=1
report={'survey_reestimated':True,'historical_quotes_reparsed':True,'historical_case_count':len(cases),'expedia_cases_exact_match':len(saved),'modern_optimization_contexts_replayed':count,'maximum_absolute_error':maxerr,'input_sha256':{x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in [a.survey,a.prices,a.export]}}
(P/'aggregate_results/replay_audit_v04.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
