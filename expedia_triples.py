"""Three-flight extension using a common menu-dispersion term.
Common shift preserves conditional shares for every active menu size.
"""
import itertools,hashlib,json,zipfile,argparse
from pathlib import Path
import numpy as np,pandas as pd
from multiproduct import batch
from expedia_experiment import batch as pair_batch
P=Path(__file__).parent;G=['origin','dest','carrier','flight_date']
def main():
 p=argparse.ArgumentParser();p.add_argument('--input',required=True,type=Path);a=p.parse_args();out=P/'results_expedia';beta=-json.loads((P/'results_full/pilot.json').read_text())['survey']['coefficients']['Cost'];
 with zipfile.ZipFile(a.input) as z:c=pd.read_csv(z.open('selected_contexts.csv'));d=pd.read_csv(z.open('selected_quote_panel.csv'))
 c['hash']=[hashlib.sha256(('triple20261202|'+'|'.join(r)).encode()).hexdigest() for r in c[G].itertuples(index=False,name=None)];c=c.sort_values('hash').head(512);d=d.merge(c[G+['hash']],on=G,validate='many_to_one');rows=[];skips=0
 for key,g in d.groupby(G,sort=True):
  flights=[(k,dict(zip(gg.search_date,gg.min_fare))) for k,gg in g.groupby(['depart','arrive']) if len(gg)>=7];best=None;best_n=0
  for trip in itertools.combinations(flights,3):
   if len({k[0] for k,v in trip})<3:continue
   common=sorted(set.intersection(*(set(v) for k,v in trip)))
   if len(common)>best_n:best=trip,common;best_n=len(common)
  if best_n<7:skips+=1;continue
  trip,common=best;prices=np.array([v[x] for k,v in trip for x in common]);grid=np.unique(np.quantile(prices,[.1,.5,.9],method='nearest'))
  if len(grid)<3:skips+=1;continue
  rows.append(dict(zip(G,key))|dict(hash=g['hash'].iloc[0],grid=json.dumps(grid.tolist()),anchor=float(np.median(prices)),matched_days=best_n,schedule_keys=json.dumps([[int(x) for x in k] for k,v in trip])))
 c=pd.DataFrame(rows).sort_values('hash').head(128);grids=np.array([json.loads(x) for x in c.grid]);anchor=c.anchor.to_numpy();r=batch(grids[:2],anchor[:2],beta);s=pair_batch(grids[:2],anchor[:2],beta)
 for x,y in zip(r,s):
  for k in x:assert abs(float(x[k])-float(y[k]))<1e-8,(k,x[k],y[k])
 results=[]
 for i in range(0,len(c),12):results.extend(batch(grids[i:i+12],anchor[i:i+12],beta,cap=(2,2,2),T=12))
 result=pd.concat([c.reset_index(drop=True),pd.DataFrame(results)],axis=1);result.to_csv(out/'triple_experiment.csv',index=False);print('triple',len(result),'eligible in 512',len(rows),'skips',skips);print(result[['nominal_worst_regret','mixture_upper','enhanced_lower','enhanced_gap','common_optimal_policy']].mean())
if __name__=='__main__':main()
