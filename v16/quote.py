"""Screen an incremental change fee for a single modeled two-departure episode."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
TOL=1e-5

def screen(data,fee=0.,premium=0.,free_retuning=False):
    if not np.isfinite([fee,premium]).all() or fee<0:
        raise ValueError('Specify a finite, nonnegative fee and a finite signed per-record premium.')
    cases=['grid','archive','seats','horizon']
    keep=data.loc[data.labels==12,cases+['feasible','ceiling']].rename(
        columns={'feasible':'keep_lower','ceiling':'keep_upper'})
    g=data[data.labels!=12].copy().merge(keep,on=cases,validate='many_to_one')
    if g.empty or not g.groupby(cases).labels.nunique().eq(24).all():
        raise ValueError('Each case requires all 24 changed allocations and its 12/12 comparator.')
    extra=(g.labels-12)*premium
    g['low']=g.feasible-extra
    g['high']=g.ceiling-extra
    g['simple']=g.oracle_ceiling-extra
    # Retuning optimizes the robust gain against the same frozen policy.
    if free_retuning:
        g['low']-=g.keep_upper
        g['high']-=np.maximum(g.keep_lower,0.)
        g['simple']-=np.maximum(g.keep_lower,0.)
    grouped=g.groupby(cases)
    best=g.loc[grouped.low.idxmax(),cases+['labels','low']].rename(columns={'labels':'candidate_labels'})
    out=best.merge(grouped[['high','simple']].max().reset_index(),on=cases)
    assert np.all(out.low<=out.high+TOL)
    out['fee']=fee
    out['label_premium']=premium
    out['free_retuning']=free_retuning
    out['decision']=np.select([out.low>fee+TOL,out.high<fee-TOL],
                              ['covers','excluded'],default='unresolved')
    return out.sort_values(cases)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=HERE/'main.csv.gz')
    p.add_argument('--fee',type=float,required=True,help='Incremental fixed charge per episode (USD)')
    p.add_argument('--label-premium',type=float,default=0.,help='Label price minus traffic record price (USD)')
    p.add_argument('--free-retuning',action='store_true',help='Allow the retained split to optimize its robust gain')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    screen(pd.read_csv(a.input),a.fee,a.label_premium,a.free_retuning).to_csv(a.out,index=False)
