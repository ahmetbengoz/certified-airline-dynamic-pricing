"""Chronological, fixed-menu inventory replay on labelled one-room, one-night searches.

One artificial booking allowance is spent per accepted logged booking. Changing
the gate has no effect on future archived queries in this accounting experiment.
The replay does not validate customer responses to new prices or physical stock.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import duckdb
from scipy.special import expit
from scipy.optimize import brentq

def delta_fit(x,y,precision):
    return brentq(lambda d: expit(x+d).sum()-y.sum()+precision*d,-30,30) if precision else (
        -20 if not y.sum() else 20 if y.sum()==len(y) else brentq(lambda d:expit(x+d).mean()-y.mean(),-40,40))
def replay(charges,outcomes,price,quota,threshold):
    groups=len(charges);stock=np.full(groups,quota);revenue=np.zeros(groups);accepted=np.zeros(groups)
    for j in range(charges.shape[1]):
        t=charges.shape[1]-j
        gate=(stock>0)&(price[:,j]>=threshold[t,stock])
        sale=gate & outcomes[:,j]
        revenue+=sale*charges[:,j];accepted+=sale;stock-=sale
    assert np.all(stock>=0)
    return revenue,accepted
def policy(values,probs,T,Q):
    v=np.zeros((T+1,Q+1));cut=np.zeros_like(v)
    # Under the empirical iid covariate law, a reservation earns its predicted
    # conditional posted price. Today's sale consumes one quota unit.
    for t in range(1,T+1):
        for s in range(1,Q+1):
            cut[t,s]=v[t-1,s]-v[t-1,s-1]
            v[t,s]=v[t-1,s]+np.mean(probs*np.maximum(values-cut[t,s],0))
    return cut
def run(data,emp,out):
    out.mkdir(parents=True,exist_ok=True)
    m=json.loads((emp/'model.json').read_text())
    c=duckdb.connect();c.execute("SET threads=2");c.execute("SET memory_limit='600MB'")
    c.read_parquet(str(data/'source/hotel_rows.parquet')).create_view('r')
    c.read_parquet(str(emp/'session_predictions.parquet')).create_view('pred')
    expr=['ln(price_usd)','prop_starrating','coalesce(prop_review_score,0)','prop_brand_bool',
          'coalesce(prop_location_score1,0)','coalesce(prop_location_score2,0)',
          'CASE WHEN prop_location_score2 IS NULL THEN 1 ELSE 0 END','coalesce(prop_log_historical_price,0)','promotion_flag','position/40.0']
    utility='+'.join(f'({b:.17g})*(({e})-({v:.17g}))/({s:.17g})' for b,v,s,e in zip(m['choice_coefficients'],m['feature_means'],m['feature_sd'],expr))
    frame=c.execute('''WITH rows AS (SELECT r.srch_id,price_usd,booking_bool,('''+utility+''') AS u
     FROM r JOIN pred USING(srch_id) WHERE srch_length_of_stay=1 AND srch_room_count=1),
     scores AS (SELECT srch_id,sum(exp(u)*price_usd)/sum(exp(u)) AS score,
     sum(price_usd*booking_bool) AS charge FROM rows GROUP BY srch_id)
     SELECT p.*,s.score,s.charge FROM pred p JOIN scores s USING(srch_id) ORDER BY date_time,srch_id''').df()
    tr=frame[frame.split=='train'];cal=frame[frame.split=='calibration'];te=frame[frame.split=='test'].copy();T=16
    testgroups=[];days=[]
    for day,grp in te.groupby(te.date_time.dt.date):
        n=(len(grp)//T)*T
        if n: testgroups.append(grp.iloc[:n]);days += [str(day)]*(n//T)
    t=pd.concat(testgroups);score=t.score.to_numpy().reshape(-1,T);charge=t.charge.to_numpy().reshape(-1,T)
    outcomes=t.bookings.to_numpy(dtype=bool).reshape(-1,T);dates=np.asarray(days)
    val=tr.score.to_numpy();xp=tr.historical_logit.to_numpy();xc=cal.historical_logit.to_numpy();yc=cal.bookings.to_numpy()
    idx=np.arange(len(cal));rng=np.random.default_rng(128105)
    daily=[];reveals=[];half=[]
    for Q in [1,2,4]:
        def apply(p):
            rev,sales=replay(charge,outcomes,score,Q,policy(val,p,T,Q));return rev,sales
        reference,_=apply(expit(xp))
        oracle=np.sort(charge,axis=1)[:,-Q:].sum(axis=1)
        for method,p in [('accept_all',None),('constant',np.full(len(xp),tr.bookings.mean())),
            ('historical',expit(xp)),('all_calibration',expit(xp+delta_fit(xc,yc,4.)))]:
            if p is None:rev,sales=replay(charge,outcomes,score,Q,np.zeros((T+1,Q+1)))
            else:rev,sales=apply(p)
            assert np.all(rev<=oracle+1e-8)
            for day in np.unique(dates):
                use=dates==day
                daily.append(dict(quota=Q,method=method,day=day,episodes=use.sum(),revenue=rev[use].sum(),sales=sales[use].sum(),
                    oracle=oracle[use].sum(),delta_vs_historical=(rev[use]-reference[use]).sum()))
        # Nested real calibration samples; shrink intercept by fixed precision 4.
        orders=np.random.default_rng(128105).random((100,len(cal))).argsort(axis=1)
        for rep,order in enumerate(orders):
            for n in [16,64,128,512]:
                pick=order[:n];d=delta_fit(xc[pick],yc[pick],4.);rev,_=apply(expit(xp+d))
                reveals.append(dict(quota=Q,rep=rep,n=n,delta=d,revenue=rev.mean(),change=(rev-reference).mean()))
    pd.DataFrame(daily).to_csv(out/'replay_days.csv',index=False)
    pd.DataFrame(reveals).to_csv(out/'replay_reveal.csv',index=False)
    # Independently summarize paired days and frozen held-out predictive scores.
    rr=pd.DataFrame(daily);summ=[]
    for (Q,method),rows in rr.groupby(['quota','method']):
        nb=rows.episodes.to_numpy();ds=rows.delta_vs_historical.to_numpy()
        draws=rng.integers(0,len(nb),(3000,len(nb)));diff=ds[draws].sum(1)/nb[draws].sum(1)
        summ.append(dict(quota=Q,method=method,episodes=nb.sum(),mean_credit=rows.revenue.sum()/nb.sum(),
            mean_oracle=rows.oracle.sum()/nb.sum(),difference=ds.sum()/nb.sum(),lo=np.quantile(diff,.025),hi=np.quantile(diff,.975)))
    pd.DataFrame(summ).to_csv(out/'replay_summary.csv',index=False)
    (out/'replay_meta.json').write_text(json.dumps(dict(train=len(tr),calibration=len(cal),test=len(te),used=len(t),
        days=len(np.unique(dates)),episodes=len(score),T=T,seed=128105,assumption='fixed archival price, choice and future sequence; artificial booking quota'),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ['data','emp','out']:p.add_argument('--'+arg,type=Path,required=True)
    a=p.parse_args();run(a.data,a.emp,a.out)
