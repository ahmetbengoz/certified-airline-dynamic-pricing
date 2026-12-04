"""Chronological descriptive choice/incidence models of released search sessions.

No causal price coefficient or population conversion estimate is claimed.
Outcome filters are applied to entire query groups. Booking/click/position-derived
outcomes never enter the incidence features. Position is an observed choice covariate.
"""
import argparse, json, time
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import minimize, brentq
from scipy.special import expit, logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score

def metrics(y,p):
    p=np.clip(p,1e-12,1-1e-12)
    bins=np.minimum(9,(p*10).astype(int))
    ece=sum(abs(y[bins==b].mean()-p[bins==b].mean())*(bins==b).mean()
            for b in range(10) if np.any(bins==b))
    return dict(evaluation_sessions=len(y),booking_fraction=float(y.mean()),predicted_fraction=float(p.mean()),
                nll=float(log_loss(y,p,labels=[0,1])),brier=float(brier_score_loss(y,p)),
                auc=float(roc_auc_score(y,p)),ece=float(ece))

def offset_fit(offset,y):
    if y.sum()==0:return -20.
    if y.sum()==len(y):return 20.
    return float(brentq(lambda d:expit(offset+d).sum()-y.sum(),-40,40))

def run(data,out,random_only=False):
    start=time.perf_counter();out.mkdir(parents=True,exist_ok=True)
    con=duckdb.connect();con.execute("SET threads=2");con.execute("SET memory_limit='600MB'")
    con.read_parquet(str(data/'searches.parquet')).create_view('q')
    con.read_parquet(str(data/'source/hotel_rows.parquet')).create_view('r')
    # Primary range is prespecified. Every displayed item is retained or its
    # complete impression is excluded; no removed purchase becomes no-purchase.
    q=con.execute('''SELECT *, CASE WHEN date_time<'2013-04-29 19:07:37' THEN 'train'
         WHEN date_time<'2013-06-01 09:23:50' THEN 'calibration' ELSE 'test' END AS split
         FROM q WHERE NOT invalid_price AND NOT inconsistent_context
           AND alternatives=unique_properties AND bookings IN (0,1)
           AND min_price>=10 AND max_price<=1000 AND nights BETWEEN 1 AND 14
         ORDER BY srch_id''').df()
    quality_eligible=len(q)
    if random_only:q=q[q.random_bool==1].reset_index(drop=True)
    con.register('selected',q[['srch_id','split','bookings']])
    choice_ids=con.execute('''SELECT srch_id FROM selected WHERE split='train' AND bookings=1
       ORDER BY sha256(cast(srch_id AS VARCHAR)||'choice-v8') LIMIT 60000''').df()
    con.register('choice_ids',choice_ids)
    keep=['srch_id','prop_id','price_usd','prop_starrating','prop_review_score','prop_brand_bool',
          'prop_location_score1','prop_location_score2','prop_log_historical_price','promotion_flag',
          'position','booking_bool']
    df=con.execute('SELECT '+','.join('r.'+c for c in keep)+''' FROM r JOIN choice_ids USING(srch_id)
                      ORDER BY srch_id,prop_id''').df()
    ids,starts,ix=np.unique(df.srch_id.to_numpy(),return_index=True,return_inverse=True)
    lengths=np.diff(np.r_[starts,len(df)])
    y=q.bookings.to_numpy(dtype=int)
    train=q.split.eq('train').to_numpy(); cal=q.split.eq('calibration').to_numpy();test=q.split.eq('test').to_numpy()
    raw={
      'log_price':np.log(df.price_usd.to_numpy()),
      'stars':df.prop_starrating.to_numpy(),
      'review':df.prop_review_score.fillna(0).to_numpy(),
      'brand':df.prop_brand_bool.to_numpy(),
      'location1':df.prop_location_score1.fillna(0).to_numpy(),
      'location2':df.prop_location_score2.fillna(0).to_numpy(),
      'location2_missing':df.prop_location_score2.isna().to_numpy(dtype=float),
      'historical_log_price':df.prop_log_historical_price.fillna(0).to_numpy(),
      'promotion':df.promotion_flag.to_numpy(),
      'position':df.position.to_numpy()/40.,
    }
    X=np.column_stack(list(raw.values())).astype(np.float64)
    means=X.mean(axis=0);sd=X.std(axis=0);sd[sd<1e-8]=1
    X=(X-means)/sd
    Xb=X;yb=df.booking_bool.to_numpy()
    ib=ix; unique,st=np.unique(ib,return_index=True)
    lens=np.diff(np.r_[st,len(ib)]);ib2=np.repeat(np.arange(len(st)),lens)
    ridge=1e-4
    def fun(b):
        u=Xb@b;mx=np.maximum.reduceat(u,st);ex=np.exp(u-mx[ib2]);den=np.add.reduceat(ex,st)
        prob=ex/den[ib2]
        val=(np.log(den).sum()+mx.sum()-yb@u)/len(st)+.5*ridge*(b@b)
        grad=Xb.T@(prob-yb)/len(st)+ridge*b
        return val,grad
    fit=minimize(fun,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',
                 options={'maxiter':200,'ftol':1e-10,'gtol':1e-7})
    assert fit.success,fit.message
    choice_row_count=len(df); del X,Xb,df,raw
    exprs=['ln(price_usd)','prop_starrating','coalesce(prop_review_score,0)','prop_brand_bool',
           'coalesce(prop_location_score1,0)','coalesce(prop_location_score2,0)',
           'CASE WHEN prop_location_score2 IS NULL THEN 1 ELSE 0 END',
           'coalesce(prop_log_historical_price,0)','promotion_flag','position/40.0']
    utility='+'.join(f'({b:.17g})*(({e})-({m:.17g}))/({s:.17g})' for b,m,s,e in zip(fit.x,means,sd,exprs))
    con.execute('CREATE VIEW utilities AS SELECT r.srch_id,price_usd,booking_bool,prop_id,'+utility+''' AS u
                 FROM r JOIN selected USING(srch_id)''')
    summaries=con.execute('''WITH a AS (SELECT *,max(u) OVER(PARTITION BY srch_id) AS mx FROM utilities)
      SELECT srch_id,max(mx)+ln(sum(exp(u-mx))) AS iv,
        avg(ln(price_usd)) AS mean_log_price,sum(CASE WHEN booking_bool=1 THEN u ELSE 0 END) AS chosen_u
      FROM a GROUP BY srch_id ORDER BY srch_id''').df()
    assert np.array_equal(summaries.srch_id.to_numpy(),q.srch_id.to_numpy())
    iv=summaries.iv.to_numpy();lengths=q.alternatives.to_numpy()
    # Covariates contain pre-outcome context and displayed-menu summaries only.
    ctx=pd.DataFrame({
        'inclusive':iv,'log_alternatives':np.log(lengths),
        'log_nights':np.log(q.nights),'log_booking_window':np.log1p(q.booking_window),
        'log_rooms':np.log(q.rooms),'random_ranking':q.random_bool.to_numpy(),
        'mean_log_price':summaries.mean_log_price.to_numpy(),
        'price_range':np.log(q.max_price.to_numpy()/q.min_price.to_numpy()),
    })
    sites=pd.get_dummies(q.site_id.astype(str),prefix='site',dtype=float)
    # Train-derived top-site dictionary, with all other sites in the reference.
    top=q.loc[train,'site_id'].value_counts().head(8).index.astype(str)
    sites=sites.reindex(columns=['site_'+s for s in top],fill_value=0)
    ctx=pd.concat([ctx,sites],axis=1)
    cm=ctx.loc[train].mean().to_numpy();cs=ctx.loc[train].std().to_numpy();cs[cs<1e-8]=1
    C=(ctx.to_numpy()-cm)/cs
    model=LogisticRegression(C=1.,max_iter=500,tol=1e-8,solver='lbfgs')
    model.fit(C[train],y[train]);offset=model.decision_function(C)
    dcal=offset_fit(offset[cal],y[cal]);p=expit(offset)
    result=[]
    basep=float(y[train].mean())
    for name,mask in [('train',train),('calibration',cal),('test',test),('test_random',test & q.random_bool.eq(1).to_numpy())]:
        for method,pred in [('constant',np.full(mask.sum(),basep)),
                            ('historical',p[mask]),('calibrated',expit(offset[mask]+dcal))]:
            result.append(dict(split=name,method=method,**metrics(y[mask],pred)))
    for split,mask in [('train',train),('calibration',cal),('test',test)]:
        rows=(y==1) & mask
        print('choice',split,'n',int(rows.sum()),'nll',float((iv[rows]-summaries.chosen_u.to_numpy()[rows]).mean()),flush=True)
    pred=q[['srch_id','date_time','site_id','destination','random_bool','bookings','split','alternatives','min_price','max_price']].copy()
    pred['historical_logit']=offset;pred['calibrated_logit']=offset+dcal;pred['inclusive_value']=iv
    con.register('prediction_export',pred)
    con.execute("COPY prediction_export TO ? (FORMAT PARQUET,COMPRESSION ZSTD)",
                [str(out/'session_predictions.parquet')])
    # Hide and progressively reveal real calibration labels, with nested fixed
    # random orders. Each target prediction is evaluated on untouched later dates.
    rng=np.random.default_rng(20261203);calidx=np.flatnonzero(cal);ti=np.flatnonzero(test)
    reveals=[]
    for rep in range(100):
        order=rng.permutation(calidx)
        for n in [16,64,128,512,2048]:
            idx=order[:n];d=offset_fit(offset[idx],y[idx]);z=metrics(y[ti],expit(offset[ti]+d))
            reveals.append(dict(rep=rep,n=n,delta=d,**z))
    pd.DataFrame(reveals).to_csv(out/'label_reveal.csv',index=False)
    pd.DataFrame(result).to_csv(out/'predictive_metrics.csv',index=False)
    # Destination effects estimated from calibration observations are descriptive
    # inputs for later scenario construction, never held-out truth claims.
    regions=[]
    for dest,part in pred.groupby('destination'):
        ac=part[part.split=='calibration'];at=part[part.split=='train'];ae=part[part.split=='test']
        if min(len(at),len(ac),len(ae))<100:continue
        delta=offset_fit(ac.historical_logit.to_numpy(),ac.bookings.to_numpy())
        regions.append(dict(destination=int(dest),train=len(at),calibration=len(ac),test=len(ae),
                            calibration_delta=delta,calibration_booking_fraction=ac.bookings.mean(),
                            test_booking_fraction=ae.bookings.mean()))
    pd.DataFrame(regions).to_csv(out/'destination_calibration.csv',index=False)
    modeldata=dict(feature_names=['log_price','stars','review','brand','location1','location2',
        'location2_missing','historical_log_price','promotion','position'],choice_coefficients=fit.x.tolist(),
        choice_raw_coefficients=(fit.x/sd).tolist(),feature_means=means.tolist(),feature_sd=sd.tolist(),
        incidence_feature_names=list(ctx),incidence_coefficients=model.coef_[0].tolist(),
        incidence_intercept=float(model.intercept_[0]),incidence_means=cm.tolist(),incidence_sd=cs.tolist(),
        calibration_delta=dcal,choice_ridge=ridge,choice_optimization=dict(success=bool(fit.success),iterations=int(fit.nit),loss=float(fit.fun)),
        queries=len(q),rows=int(q.alternatives.sum()),choice_fit_queries=len(choice_ids),choice_fit_rows=choice_row_count,
        choice_query_selection='first at most 60000 purchased historical impressions under SHA256(srch_id||choice-v8)',
        random_ranking_only=random_only,quality_eligible_queries=quality_eligible,
        counts={s:int(q.split.eq(s).sum()) for s in ['train','calibration','test']},
        quality_excluded_queries=int(con.execute('SELECT count(*) FROM q').fetchone()[0])-quality_eligible,
        selection_rule='whole query; 10<=all displayed prices<=1000; 1<=nights<=14; valid context and one-or-zero booking',
        causal_price_interpretation=False,population_conversion_interpretation=False,
        seconds=time.perf_counter()-start)
    (out/'model.json').write_text(json.dumps(modeldata,indent=2))
    print(json.dumps(modeldata,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--random-only',action='store_true')
    a=p.parse_args();run(a.data,a.out,a.random_only)
