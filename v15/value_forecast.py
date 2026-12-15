"""Forecast the observed next-week gross booking total after a fixed-budget logging audit."""
import argparse
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

SEED=7013
REPETITIONS=256
BUDGETS=(12,24,48,96)
STRENGTHS=(4,12,36)


def run(path,out):
    data=duckdb.connect().execute('SELECT * FROM read_parquet(?) ORDER BY event_time,srch_id',[str(path)]).df()
    y=data.booked.to_numpy()
    amount=data.booked_amount.to_numpy()
    assert data.srch_id.is_unique and np.isin(y,[0,1]).all()
    assert np.isfinite(amount[y==1]).all() and (amount[y==1]>=0).all()
    data['gross']=np.where(y==1,amount,0.)
    origin=data.event_time.min().normalize()
    data['quarter']=((data.event_time-origin).dt.total_seconds()//900).astype(int)
    data['day']=data.quarter//96
    results=[]
    for fold,start in enumerate(range(56,int(data.day.max())+2-13,7)):
        audit=data[data.day.between(start,start+6)]
        test=data[data.day.between(start+7,start+13)]
        target=test.gross.sum()
        assert test.day.max()==start+13
        rng=np.random.default_rng(SEED+fold)
        slots=np.stack([rng.choice(672,max(BUDGETS),replace=False) for _ in range(REPETITIONS)])
        labels=np.stack([rng.choice(len(audit),max(BUDGETS),replace=False) for _ in range(REPETITIONS)])
        cnt=np.bincount(audit.quarter-96*start,minlength=672)
        for history_name,first in [('expanding',0),('28days',start-28)]:
            hist=data[data.day.between(first,start-1)]
            edges=np.quantile(hist.menu_price,[.25,.5,.75])
            h=np.searchsorted(edges,hist.menu_price,side='right')
            band=np.searchsorted(edges,audit.menu_price,side='right')
            count=np.bincount(h,minlength=4)
            booked=np.bincount(h,hist.booked,minlength=4)
            shares=count/count.sum()
            q=booked/count
            values=np.bincount(h,hist.gross,minlength=4)/booked
            intensity=len(hist)/((start-first)*96)
            def record(k,B,n,forecast):
                errors=np.asarray(forecast)-target
                results.append(dict(fold=fold+1,date=(origin+pd.Timedelta(days=start+7)).date(),
                    history=history_name,prior=k,budget=B,labels=n,target=target,
                    test_bookings=int(test.booked.sum()),test_menus=len(test),
                    mean_forecast=np.mean(forecast),mae=np.abs(errors).mean(),
                    mse=np.square(errors).mean()))
            baseline=672*intensity*np.sum(shares*q*values)
            assert np.isclose(baseline,7*hist.gross.sum()/(start-first))
            record(0,0,-1,baseline)
            for B in BUDGETS:
                for n in (0,B//2,B):
                    m=B-n
                    sample=labels[:,:n]
                    mask=band[sample,None]==np.arange(4)[None,None,:]
                    by_band=mask.sum(axis=1)
                    successes=(mask*audit.booked.to_numpy()[sample,None]).sum(axis=1)
                    traffic=cnt[slots[:,:m]].sum(axis=1)
                    for k in STRENGTHS:
                        qfit=(k*q+successes)/(k+by_band)
                        lfit=(k*intensity+traffic)/(k+m)
                        record(k,B,n,672*lfit*(qfit*shares*values).sum(axis=1))
    pd.DataFrame(results).to_csv(out,index=False,float_format='%.12g')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--menus',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    run(a.menus,a.out)
