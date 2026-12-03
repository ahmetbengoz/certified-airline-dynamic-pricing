"""Checkpointed full main-experiment replay, fresh cases and survey calibration.
Works in private audit package; compare all 6,183 outputs to stored evidence.
"""
import argparse,json,hashlib
from pathlib import Path
import pandas as pd,numpy as np
from expedia_experiment import batch
P=Path(__file__).parent
p=argparse.ArgumentParser();p.add_argument('--batch-size',type=int,default=96);p.add_argument('--max-batches',type=int,default=10000);a=p.parse_args()
R=P/'results_expedia';d=pd.read_csv(R/'cases.csv');ref=pd.read_csv(P/'private_evidence/results_expedia/experiment.csv');assert len(d)==len(ref)==6183;pd.testing.assert_frame_equal(d,ref[d.columns]);beta=-json.loads((P/'results_full/pilot.json').read_text())['survey']['coefficients']['Cost'];d['D']=d.grid.map(lambda s:len(json.loads(s)));cp=R/'main_replay_checkpoint.csv';cols=['index','max_error'];done=pd.read_csv(cp) if cp.exists() else pd.DataFrame(columns=cols);assert not done['index'].duplicated().any();done_idx=set(done['index']);n=0
for _,gg in d.groupby('D'):
 gg=gg.loc[~gg.index.isin(done_idx)];
 for start in range(0,len(gg),a.batch_size):
  if n>=a.max_batches:break
  g=gg.iloc[start:start+a.batch_size];v=batch(np.array([json.loads(x) for x in g.grid]),g.anchor.to_numpy(),beta);rec=[]
  for i,r in zip(g.index,v):
   err=max(abs(float(value)-float(ref.loc[i,key])) for key,value in r.items());assert err<=1e-8,(i,err);rec.append((i,err))
  done=pd.concat([done,pd.DataFrame(rec,columns=cols)],ignore_index=True);done.to_csv(cp,index=False);n+=1;print(len(done),'/',len(ref),'max error',done.max_error.max(),flush=True)
 if n>=a.max_batches:break
if len(done)==len(ref):
 assert set(done['index'])==set(ref.index);report={'contexts':len(done),'maximum_absolute_error':float(done.max_error.max()),'matches_saved_main_experiment':True};(P/'aggregate_results/full_modern_replay_v04.json').write_text(json.dumps(report,indent=2));print('SUCCESS',report)
