"""Chronological optional acquisition and forecast updating on recorded hotel bookings."""
from pathlib import Path
import argparse
import duckdb
import numpy as np
import pandas as pd

DRAWS=256
SLOTS=7*96

def score_weeks(path):
    frame=duckdb.connect().execute('SELECT * FROM read_parquet(?) ORDER BY event_time,srch_id',[str(path)]).df()
    assert frame.srch_id.is_unique
    origin=frame.event_time.min().normalize()
    frame['quarter']=((frame.event_time-origin).dt.total_seconds()//900).astype(int)
    frame['day']=frame.quarter//96
    frame['gross']=np.where(frame.booked.eq(0),0.,frame.booked_amount)
    rows=[]
    for mode,group in frame.groupby('randomized'):
        data=group.dropna(subset=['gross'])
        assert data.gross.min()>=0 and np.isin(data.booked,[0,1]).all()
        for fold,start in enumerate(range(56,int(frame.day.max())+2-13,7),1):
            audit=data[data.day.between(start,start+6)]
            test=data[data.day.between(start+7,start+13)]
            target=test.gross.sum()
            rng=np.random.default_rng(7013+fold-1)
            slots=np.stack([rng.choice(SLOTS,96,replace=False) for _ in range(DRAWS)])
            positions=np.stack([rng.choice(len(audit),96,replace=False) for _ in range(DRAWS)])
            cnt=np.bincount(audit.quarter-96*start,minlength=SLOTS)
            for history,first in [('all',0)]+[(str(k),start-k) for k in (7,14,28,56)]:
                hist=data[data.day.between(first,start-1)]
                edges=np.quantile(hist.menu_price,[.25,.5,.75])
                band=np.searchsorted(edges,audit.menu_price,side='right')
                bh=np.searchsorted(edges,hist.menu_price,side='right')
                count=np.bincount(bh,minlength=4)
                sales=np.bincount(bh,hist.booked,minlength=4)
                rate=sales/count
                value=np.bincount(bh,hist.gross,minlength=4)/sales
                shares=count/count.sum()
                intensity=len(hist)/((start-first)*96)
                baseline=7*hist.gross.sum()/(start-first)
                def record(n,w,pred):
                    rows.append(dict(mode='random' if mode else 'platform',fold=fold,
                      audit_start=(origin+pd.Timedelta(days=start)).date(),
                      test_end=(origin+pd.Timedelta(days=start+13)).date(),history=history,
                      labels=n,weight=w,target=target,menus=len(test),bookings=int(test.booked.sum()),
                      mae=np.abs(pred-target).mean(),mean_forecast=np.mean(pred)))
                record(-1,0.,baseline)
                for n in (0,12,24):
                    m=24-n
                    sample=positions[:,:n]
                    mask=band[sample,None]==np.arange(4)[None,None,:]
                    revised=(12*rate+(mask*audit.booked.to_numpy()[sample,None]).sum(axis=1))/(12+mask.sum(axis=1))
                    traffic=(12*intensity+cnt[slots[:,:m]].sum(axis=1))/(12+m)
                    raw=SLOTS*traffic*(revised*shares*value).sum(axis=1)
                    for w in (.25,.5,1.):
                        record(n,w,baseline+w*(raw-baseline))
    return pd.DataFrame(rows)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--menus',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    scores=score_weeks(a.menus)
    scores.to_csv(a.out,index=False,float_format='%.13g')
