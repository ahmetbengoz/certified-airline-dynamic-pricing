"""Forecast comparison with matched access to a choice of historical windows."""
from pathlib import Path
import pandas as pd
import numpy as np
import argparse

def compare(scores):
    rows=[]
    for mode,g in scores.groupby('mode'):
        for fold,week in g.groupby('fold'):
            past=g[g.test_end<week.audit_start.iloc[0]]
            if past.fold.nunique()<8:
                continue
            assert past.fold.max()==fold-2
            keys=['history','labels','weight']
            ranking=past.groupby(keys,as_index=False).mae.mean().sort_values(['mae','labels','history','weight'])
            keep=ranking[ranking.labels<0].iloc[0]
            buy=ranking[ranking.labels>=0].iloc[0]
            recent=past[past.fold>=past.fold.max()-3].groupby(keys).mae.mean()
            def key(i):return tuple(i[k] for k in keys)
            opt=buy if buy.mae<keep.mae else keep
            guarded=buy if buy.mae<keep.mae and recent.loc[key(buy)]<recent.loc[key(keep)] else keep
            targets=week.set_index(keys)
            for name,ix in [('free',key(keep)),('paid',key(buy)),('optional',key(opt)),('guarded',key(guarded)),('fixed28',('28',-1,0.)),('fixedall',('all',-1,0.))]:
                item=targets.loc[ix]
                rows.append(dict(mode=mode,fold=fold,rule=name,history=ix[0],labels=ix[1],weight=ix[2],mae=item.mae,
                    paid=int(ix[1]>=0),menus=item.menus,bookings=item.bookings,target=item.target))
    return pd.DataFrame(rows)

def summarize(rows):
    rng=np.random.default_rng(451)
    ix=((rng.integers(16,size=(5000,6))[:,:,None]+np.arange(3))%16).reshape(5000,-1)[:,:16]
    out=[]
    for mode,g in rows.groupby('mode'):
        free=g[g.rule=='free'].sort_values('fold').mae.to_numpy()
        for rule,h in g.groupby('rule'):
            h=h.sort_values('fold')
            saving=free-h.mae.to_numpy()
            low,high=np.quantile(saving[ix].mean(1),[.025,.975])
            out.append(dict(mode=mode,rule=rule,mae=h.mae.mean(),saving=saving.mean(),purchases=h.paid.sum(),weeks=len(h),block_low=low,block_high=high))
    return pd.DataFrame(out)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scores',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    rows=compare(pd.read_csv(a.scores))
    rows.to_csv(a.out/'hotel_decisions.csv',index=False)
    summarize(rows).to_csv(a.out/'hotel_summary.csv',index=False)
