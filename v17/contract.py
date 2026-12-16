"""Price a change in measurement relative to keeping or improving the current split."""
from pathlib import Path
from argparse import ArgumentParser
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
TOL=.00001

def quote(bounds,fee=0.,margin=1.,premium=0.,retune_cost=0.,frozen=False):
    if not np.isfinite([fee,margin,premium,retune_cost]).all() or min(fee,retune_cost)<0 or not 0<margin<=1:
        raise ValueError('Specify finite costs, nonnegative fixed charges and a proportional margin in (0,1].')
    g=bounds.sort_values(['grid','labels']).copy()
    if g.duplicated(['grid','labels']).any() or not g.groupby('grid').labels.apply(lambda x: set(x)==set(range(25))).all():
        raise ValueError('Each grid must contain exactly the 25 splits.')
    keep=g[g.labels==12].set_index('grid')
    g=g[g.labels!=12].copy()
    for c in ('low','high'):
        g[c]=margin*g[c]-(g.labels-12)*premium
    by=g.groupby('grid')
    out=g.loc[by.low.idxmax(),['grid','archive','labels','low']].set_index('grid')
    out['high']=by.high.max()
    out['retain_low']=0. if frozen else (margin*keep.low-retune_cost).clip(lower=0)
    out['retain_high']=0. if frozen else (margin*keep.high-retune_cost).clip(lower=0)
    out['fee_lower']=out.low-out.retain_high
    out['fee_upper']=out.high-out.retain_low
    assert (out.fee_lower<=out.fee_upper+TOL).all()
    out['decision']=np.select([out.fee_lower>fee+TOL,out.fee_upper<fee-TOL],['covered','excluded'],default='open')
    return out.reset_index()

if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=HERE/'bounds.csv.gz')
    p.add_argument('--fee',type=float,required=True)
    p.add_argument('--margin',type=float,default=1.)
    p.add_argument('--premium',type=float,default=0.)
    p.add_argument('--retune-cost',type=float,default=0.)
    p.add_argument('--frozen',action='store_true')
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    quote(pd.read_csv(a.input),a.fee,a.margin,a.premium,a.retune_cost,a.frozen).to_csv(a.out,index=False)
