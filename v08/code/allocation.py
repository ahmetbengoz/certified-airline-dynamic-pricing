"""Enumerate affordable shopper/traffic designs and certify their pricing risks."""
from pathlib import Path
import argparse, itertools, json, time, hashlib
import pandas as pd
import numpy as np
from scipy.special import expit,logit
from audit_design import full_likelihood,solve_signals,compressed_game
from game_core import Game
from hybrid_core import Hybrid

def run(cases, data, out):
    out.mkdir(parents=True,exist_ok=True)
    a=pd.read_csv(cases).query("source=='ATM2026'").copy()
    a['hash']=a.key.map(lambda s:hashlib.sha256(('allocation-v8|'+s).encode()).hexdigest())
    a=a.sort_values('hash').head(12)
    logs=[];selected=[];stress=[];scale=[];outside=[]
    model_list=list(itertools.product([.2,.7],[.4,.8]))
    probs=np.array(model_list)
    budget=24
    qrelease=float(pd.read_csv(data/'predictive_metrics.csv').query("split=='calibration' and method=='historical'").booking_fraction.iloc[0])
    for idx,case in enumerate(a.itertuples()):
        grid=json.loads(case.grid);anchor=case.anchor;beta=150/anchor
        for cap,T in [(1,8),(2,8),(4,8),(2,16)]:
            g=Game(grid,anchor,beta,cap=(cap,cap),T=T,models=[(p,.4) for p,l in model_list],arrival=probs[:,1])
            h=Hybrid(g)
            # Duplicate policy columns are harmless. Keep any upper-bound plan executable.
            base=solve_signals(g.base,np.ones((4,1))); base_lo=max(h.bound(q,1) for q in base['priors'])
            for cost in [1,2]:
                rows=[]
                for ni in range(budget//cost+1):
                    nt=budget-ni*cost
                    F=full_likelihood(probs,[ni,nt]);s=solve_signals(g.base,F)
                    lb=max(float(h.tail(T,g.initial,(F*q[:,None]).T).sum()) for q in s['priors'])
                    lb=max(lb,F.min(axis=0).sum()*base_lo)
                    assert lb<=s['upper']+1e-8
                    rows.append(dict(context=idx,cap=cap,T=T,shopper_cost=cost,shopper=ni,traffic=nt,
                        upper=s['upper'],lower=lb,class_error=1-F.max(axis=0).sum()/g.M,
                        restricted_gap=s['restricted_gap'],baseline_upper=base['upper'],baseline_lower=base_lo))
                logs+=rows
                pick=min(rows,key=lambda x:(x['upper'],x['shopper']))
                blind=min(rows,key=lambda x:(x['class_error'],x['shopper']))
                bal=rows[budget//(2*cost)]
                selected.append(dict(**pick,design_opt_lower=min(x['lower'] for x in rows),
                    id_shopper=blind['shopper'],id_upper=blind['upper'],equal_spend_upper=bal['upper'],
                    uniform_mean_upper=np.mean([r['upper'] for r in rows]),
                    # Uniform lottery over feasible designs has worst risk <= this average.
                    cert_vs_blind=max(0.,blind['lower']-pick['upper']),
                    cert_vs_balanced=max(0.,bal['lower']-pick['upper'])))
                if cost==1 and cap==2 and T==8:
                    alternate=list(itertools.product([.08,.45,.90],[.25,.60,1.]))
                    gx=Game(grid,anchor,beta,cap=(cap,cap),T=T,models=[(p,.4) for p,l in alternate],
                            arrival=[l for p,l in alternate])
                    def evaluate(policy):
                        old=np.zeros((gx.M,len(gx.states)))
                        for t in range(1,T+1):
                            v=np.zeros_like(old)
                            for i,(K,R,ns) in enumerate(gx.kern):
                                j=policy[t,i]
                                v[:,i]=R[:,j]+np.sum(K[:,j,:]*old[:,ns],axis=1)
                            old=v
                        return 1-old[:,gx.initial]/gx.Z
                    GG=np.maximum(0,np.stack([evaluate(pol) for pol in g.policies],axis=1))
                    for strategy,rr in [('pricing',pick),('identification',blind),('equal_spend',bal)]:
                        trials=[rr['shopper'],rr['traffic']]
                        sol=solve_signals(g.base,full_likelihood(probs,trials))
                        FF=full_likelihood(alternate,trials)
                        risk=sum(w*(FF*GG[:,j]).sum(axis=1) for w,j in zip(sol['weights'],sol['actions']))
                        outside.append(dict(context=idx,method=strategy,fitted=rr['upper'],outside_worst=float(risk.max())))
            if idx<2 and cap==2 and T==8:
                # A computational benchmark of independent count channels:
                # anchor shopper, traffic, and a distinct designed shopper menu.
                from scipy.special import logsumexp
                pgrid=np.array([min(grid),max(grid)])
                shift=logsumexp(-beta*(pgrid-anchor)/100)-np.log(2)-.4*beta*(pgrid.max()-pgrid.min())/200
                pc=np.c_[probs,expit(logit(probs[:,0])+shift)]
                for n in [12,128,512]:
                    ns=[n]*3
                    for bins in [16,64,256]:
                        z=compressed_game(g,pc,ns,h,target=bins)
                        if n==12:
                            exact=solve_signals(g.base,full_likelihood(pc,ns))['upper']
                            assert z['full_restricted_lower']<=exact+1e-8 and exact<=z['upper']+1e-8
                        else:exact=None
                        scale.append(dict(context=idx,n_per_channel=n,target=bins,exact_library=exact,**z))
        # Fixed released probability. All selected-record observations have EXACTLY
        # the same distribution for the three conversion/completion models.
        odds=np.array([1.,2.,4.]);cc=expit(logit(qrelease)-np.log(odds))
        for eta in [1.5,3.]:
            g=Game(grid,anchor,eta*100/anchor,cap=(2,2),T=16,models=[(p,.4) for p in cc],arrival=.8)
            h=Hybrid(g)
            for name,p in [('archival',np.full(3,qrelease)),('representative',cc)]:
                F=full_likelihood(p[:,None],[128]);s=solve_signals(g.base,F)
                lb=max(h.tail(g.T,g.initial,(F*q[:,None]).T).sum() for q in s['priors'])
                if name=='archival':lb=max(lb,max(h.bound(q,1) for q in s['priors']))
                assert lb<=s['upper']+1e-8
                stress.append(dict(context=idx,eta=eta,design=name,lower=lb,upper=s['upper'],
                    released_rate=qrelease,anchor_p_1=cc[0],anchor_p_2=cc[1],anchor_p_4=cc[2]))
        print('completed context',idx+1,flush=True)
    for name,r in [('allocation_grid',logs),('allocation_selected',selected),('selection_stress',stress),('signal_scale',scale),('outside_family',outside)]:
        pd.DataFrame(r).to_csv(out/(name+'.csv'),index=False)
    (out/'settings.json').write_text(json.dumps(dict(context_keys=a.key.tolist(),seed='allocation-v8',budget=budget,
       models=model_list,selection_odds=[1,2,4],selection_experiment='Illustrative scaling of the empirical hotel calibration fraction. No airline parameter estimates.'),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ['cases','data','out']:p.add_argument('--'+arg,type=Path,required=True)
    a=p.parse_args();run(a.cases,a.data,a.out)
