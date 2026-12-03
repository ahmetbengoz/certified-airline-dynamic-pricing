"""Matched 2022 pair experiments: observed flight-specific price grids and demand stress.
Utility offsets, arrivals, conversion rates are assumptions, not measured bookings.
"""
import argparse,json,zipfile,time,itertools
from pathlib import Path
import pandas as pd,numpy as np
from belief_certificate import Game,P,MODELS
from hybrid_certificate import Hybrid
from posterior_benchmark import qmdp

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--input',required=True,type=Path);a=ap.parse_args();p=P/'results_expedia';base=pd.read_csv(p/'experiment.csv');d=pd.read_csv(p/'belief_depth3.csv');keys=['origin','dest','carrier','flight_date'];d=d.head(32);selected=base.iloc[d['index'].astype(int)].copy();selected['index']=d['index'].to_numpy();
 with zipfile.ZipFile(a.input) as z:panel=pd.read_csv(z.open('selected_quote_panel.csv'),usecols=keys+['depart','arrive','search_date','min_fare'])
 panel=panel.merge(selected[keys+['index']],on=keys,validate='many_to_one');gs={int(i):g for i,g in panel.groupby('index')};beta=-json.loads((P/'results_full/pilot.json').read_text())['survey']['coefficients']['Cost'];out=[]
 for _,r in selected.iterrows():
  i=int(r['index']);g=gs[i];f1=g[(g.depart==r.depart1)&(g.arrive==r.arrive1)].set_index('search_date').min_fare;f2=g[(g.depart==r.depart2)&(g.arrive==r.arrive2)].set_index('search_date').min_fare;common=sorted(set(f1.index)&set(f2.index));assert len(common)==r.matched_days
  grids=[np.unique(np.quantile(f.loc[common],[.1,.35,.65,.9],method='nearest')).tolist() for f in [f1,f2]];pool=json.loads(r.grid)
  regimes=[('pooled_original',{},None),('flight_specific',{},grids),('flight_specific_offset',{'offset':(-.3,.3)},grids),('low_conversion',{'models':list(itertools.product([.1,.3],[0.,.4,.8]))},grids),('low_arrival',{'arrival':.4},grids)]
  for name,kw,fg in regimes:
   t=time.perf_counter();game=Game(pool,r.anchor,beta,flight_grids=fg,**kw);g0=np.maximum(0,game.base);z=game.solve(2,False);h=Hybrid(game);prior=np.array(z['best_prior']);qs=[np.ones(game.M)/game.M,prior]+[np.eye(game.M)[pair].mean(axis=0) for pair in h.pairs];lb=max(h.bound(q,1) for q in qs);assert lb<=z['upper']+1e-7
   out.append(dict(index=i,regime=name,levels1=len(pool) if fg is None else len(fg[0]),levels2=len(pool) if fg is None else len(fg[1]),nominal=g0[:,0].max(),average_kernel=g0[:,7].max(),fixed_mixture=game.lp(g0)[0],prefix_upper=z['upper'],lower=lb,gap=max(0,z['upper']-lb),seconds=time.perf_counter()-t))
  if len(out)%40==0:print(len(out),flush=True)
 d=pd.DataFrame(out);d.to_csv(p/'market_sensitivity.csv',index=False);print(d.groupby('regime')[['nominal','average_kernel','fixed_mixture','prefix_upper','lower','gap']].mean())
if __name__=='__main__':main()
