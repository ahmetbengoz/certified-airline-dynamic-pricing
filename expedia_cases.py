"""Independent checks of exported quote panel and deterministic pair selection."""
import argparse,hashlib,itertools,json,zipfile
from pathlib import Path
import numpy as np,pandas as pd
G=['origin','dest','carrier','flight_date']; K=G+['depart','arrive','search_date']
def run(path,out):
 out.mkdir(exist_ok=True,parents=True)
 with zipfile.ZipFile(path) as z:
  assert z.testzip() is None
  audit=json.loads(z.read('audit.json')); e=pd.read_csv(z.open('eligible_contexts.csv')); c=pd.read_csv(z.open('selected_contexts.csv')); d=pd.read_csv(z.open('selected_quote_panel.csv')); raw=pd.read_csv(z.open('raw_route_counts.csv')); sums=pd.read_csv(z.open('market_lead_summary.csv'))
 assert len(e)==audit['eligible_contexts'] and len(c)==audit['selected_contexts']; assert not e.duplicated(G).any() and not c.duplicated(G).any() and not d.duplicated(K).any()
 assert raw.raw_rows.sum()==audit['counts']['raw_rows'] and sums.daily_keys.sum()==audit['counts']['daily_quote_keys'] and sums.raw_quotes.sum()==audit['counts']['eligible_raw_rows']
 e['month']=e.flight_date.str[:7];e['hash']=[hashlib.sha256(('20261202|'+'|'.join(r)).encode()).hexdigest() for r in e[G].itertuples(index=False,name=None)]
 want=e.sort_values('hash').groupby(G[:3]+['month']).head(audit['per_stratum']);assert set(want[G].itertuples(index=False,name=None))==set(c[G].itertuples(index=False,name=None))
 assert (d.min_fare>0).all() and (d.max_fare>=d.min_fare).all() and (d.n_quotes>=1).all() and (d.arrive>d.depart).all()
 lead=(pd.to_datetime(d.flight_date)-pd.to_datetime(d.search_date)).dt.days; assert lead.between(0,365).all()
 observed=d.groupby(G+['search_date']).depart.nunique().ge(2).groupby(level=list(range(4))).sum().rename('actual').reset_index();v=c.merge(observed,on=G,validate='one_to_one');assert len(v)==len(c) and (v.actual==v.common_search_days).all()
 cases=[];skips={'no_pair_7_common_days':0,'fewer_than_3_grid_levels':0}
 for key,g in d.groupby(G,sort=True):
  flights=[(k,dict(zip(gg.search_date,gg.min_fare))) for k,gg in g.groupby(['depart','arrive']) if len(gg)>=7]
  best=None; best_n=0
  for (k1,a),(k2,b) in itertools.combinations(flights,2):
   if k1[0]==k2[0]:continue
   common=sorted(a.keys()&b.keys());n=len(common)
   if n>best_n:best=(k1,k2,a,b,common);best_n=n
  if best_n<7:skips['no_pair_7_common_days']+=1;continue
  k1,k2,a,b,common=best; prices=np.array([a[x] for x in common]+[b[x] for x in common]);grid=np.unique(np.quantile(prices,[.1,.35,.65,.9],method='nearest'))
  if len(grid)<3:skips['fewer_than_3_grid_levels']+=1;continue
  cases.append(dict(zip(G,key))|dict(depart1=k1[0],arrive1=k1[1],depart2=k2[0],arrive2=k2[1],matched_days=best_n,anchor=float(np.median(prices)),grid=json.dumps(grid.tolist()),price_min=float(prices.min()),price_max=float(prices.max())))
 cc=pd.DataFrame(cases);cc.to_csv(out/'cases.csv',index=False)
 s={'archive_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'upstream_audit':audit,'panel_rows':len(d),'panel_raw_quotes':int(d.n_quotes.sum()),'selected_routes':int(c.groupby(G[:2]).ngroups),'selected_carriers':int(c.carrier.nunique()),'selected_months':sorted(c.flight_date.str[:7].unique()),'pair_cases':len(cc),'pair_routes':int(cc.groupby(G[:2]).ngroups),'pair_carriers':int(cc.carrier.nunique()),'skips':skips,'matched_days':cc.matched_days.describe().to_dict(),'grid_sizes':cc.grid.map(lambda x:len(json.loads(x))).value_counts().to_dict(),'panel_lead_range':[int(lead.min()),int(lead.max())],'fare_quantiles':d.min_fare.quantile([0,.25,.5,.75,1]).to_dict()};(out/'audit_verified.json').write_text(json.dumps(s,indent=2));print({k:v for k,v in s.items() if k!='upstream_audit'},flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.input,a.out)
