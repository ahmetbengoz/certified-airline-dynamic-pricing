"""Profile focal design comparisons after reproducing the v09 experiments."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

def profile(run):
    key=['source','context']
    selected=pd.read_csv(run/'expanded/selected.csv').query('cap == 2 and T == 8 and shopper_cost == 1')
    frontier=pd.read_csv(run/'expanded/frontier.csv').query('cap == 2 and T == 8 and shopper_cost == 1 and shopper == 10')
    grids=pd.read_csv(run/'controlled/study_cases.csv').rename(columns={'key':'context'})
    d=selected.merge(frontier[key+['lower']].rename(columns={'lower':'classification_lower'}),on=key,validate='one_to_one').merge(grids,on=key,validate='one_to_one')
    assert len(d)==284 and d.id_shopper.eq(10).all()
    prices=d.grid.map(json.loads)
    d['levels']=prices.map(len)
    d['span']=prices.map(lambda g:max(g)-min(g))/d.anchor
    d['upper_gain_pp']=100*(d.id_upper-d.upper)
    d['class_interval_pp']=100*(d.id_upper-d.classification_lower)
    d['margin_pp']=100*(d.classification_lower-d.upper)
    assert np.allclose(d.margin_pp,d.upper_gain_pp-d.class_interval_pp)
    assert np.allclose(d.margin_pp.clip(lower=0),100*d.cert_vs_blind)
    d['strict']=d.margin_pp>0.00001
    d['feasible_gain']=d.upper_gain_pp>0.00001
    out=[]
    for source,frame in [('Pooled',d),*d.groupby('source')]:
        for strict,g in frame.groupby('strict'):
            row=dict(source=source,strict=bool(strict),grids=len(g),improved_upper=int(g.feasible_gain.sum()),same_design=int((g.shopper==g.id_shopper).sum()))
            for n in ['anchor','span','levels','shopper','upper_gain_pp','class_interval_pp','margin_pp']:
                row[n+'_median']=float(g[n].median())
            for n in sorted(d.levels.unique()):row[f'grids_with_{n}_prices']=int(g.levels.eq(n).sum())
            out.append(row)
    summary=pd.DataFrame(out)
    assert d.strict.sum()==253
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();profile(args.run).to_csv(args.out,index=False)
