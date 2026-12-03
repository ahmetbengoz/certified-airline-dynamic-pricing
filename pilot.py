"""Phase-1 feasibility: conditional logit, quote panels, exact policy cross-evaluation.
This is NOT a causal estimate of booking behavior or an airline field experiment.
"""
from pathlib import Path
import argparse, json, zipfile, hashlib, itertools
import numpy as np,pandas as pd
from scipy.optimize import minimize,linprog
from scipy.special import expit,logsumexp
from read_legacy import read_xls
P=Path(__file__).parent

def fit(X,y):
 def f(b):
  z=X@b;return np.logaddexp(0,z).sum()-y@z, X.T@(expit(z)-y)
 r=minimize(f,np.zeros(X.shape[1]),jac=True,method='BFGS',options={'gtol':1e-6}); assert np.linalg.norm(r.jac)<1e-3,r.message
 return r.x

def survey(path):
 d=pd.read_csv(path);d['nonstop']=(d['L/N']=='non-stop').astype(int);d['smf']=(d.Airport=='SMF').astype(int);d['pref_match']=(d.preferred_airport.map({'Sacramento (SMF)':'SMF','San Francisco (SFO)':'SFO'})==d.Airport).astype(int)
 d=d.sort_values(['rowIndex','QID','Cost','Code']);g=d.groupby(['rowIndex','QID']);assert (g.size()==2).all() and (g.Choice.sum()==1).all()
 a=d.iloc[::2];b=d.iloc[1::2];cols=['Cost','Carbon','nonstop','smf','pref_match'];X=(a[cols].to_numpy()-b[cols].to_numpy())/np.array([100,1000,1,1,1]);y=a.Choice.to_numpy();ids=a.rowIndex.to_numpy();coef=fit(X,y)
 rng=np.random.default_rng(20261202);unique=np.unique(ids);boot=[]
 for _ in range(300):
  s=rng.choice(unique,len(unique),replace=True);ix=np.concatenate([np.flatnonzero(ids==i) for i in s]);boot.append(fit(X[ix],y[ix]))
 test_ids=rng.choice(unique,round(len(unique)*.2),replace=False);test=np.isin(ids,test_ids);bt=fit(X[~test],y[~test]);prob=expit(X[test]@bt);loss=np.mean(np.logaddexp(0,X[test]@bt)-y[test]*(X[test]@bt));
 return dict(respondents=len(unique),sets=len(y),alternatives=len(d),coefficients=dict(zip(cols,coef.tolist())),bootstrap_ci=dict(zip(cols,np.quantile(boot,[.025,.975],axis=0).T.tolist())),test_sets=int(test.sum()),test_logloss=float(loss),test_accuracy=float(np.mean((prob>=.5)==y[test])),survey_price_quantiles=d.Cost.quantile([0,.25,.5,.75,1]).tolist())

def quotes(path):
 z=zipfile.ZipFile(path);out={};frames={}
 for f in z.namelist():
  d=read_xls(z.read(f));out[f]={'rows':len(d),'markets':d.iloc[:,0].nunique(),'columns':list(d)}
  if 'Price' in d:
   assert ((d.DepartureDate-d.CaptureDate)==d.DFD).all();assert (d.Price>0).all();key=['Market','OperatingAirline','FlightNumber','DepartureDate','CaptureDate'];assert not d.duplicated(key).any();out[f].update(price_quantiles=d.Price.quantile([0,.25,.5,.75,1]).tolist(),dfd_range=[d.DFD.min(),d.DFD.max()],market_counts=d.Market.value_counts().to_dict());frames[f]=d
 cases=[]
 for source,d in frames.items():
  d=d[d.MarketingAirline==d.OperatingAirline] # conservative: exclude codeshares
  for (market,carrier,date),g in d.groupby(['Market','OperatingAirline','DepartureDate']):
   flights=[(f,gg) for f,gg in g.groupby('FlightNumber') if gg.DFD.nunique()>=10]
   if len(flights)<2:continue
   for (f1,a),(f2,b) in itertools.combinations(flights,2):
    common=a.merge(b,on='DFD',suffixes=('_1','_2'))
    if len(common)<10:continue
    prices=common[['Price_1','Price_2']].to_numpy().ravel();grid=np.unique(np.quantile(prices,[.1,.35,.65,.9],method='nearest'))
    if len(grid)<3:continue
    cases.append(dict(source=source,market=market,carrier=carrier,date=int(date),flight1=int(f1),flight2=int(f2),matched_days=len(common),anchor=float(np.median(prices)),grid=grid.tolist()));break
 return out,cases

def dp_case(grid,anchor,beta,capacities=(2,2),T=8,models=None,arrival=.8,adaptive=False,cert_only=False):
 # fixed model across horizon, no learning; offer-set midpoint; singleton reference = price.
 # alpha in utility chosen to yield 40/70% initial conversion when both prices equal anchor.
 # k/beta is asymmetry fraction with slope ratio (1+r)/(1-r).
 models=list(itertools.product([.4,.7],[0.,.4,.8])) if models is None else list(models);S=list(itertools.product(*(range(c+1) for c in capacities))); idx={s:i for i,s in enumerate(S)};initial=idx[capacities];M=len(models)
 actions=[];kern=[]
 for i,s in enumerate(S):
  aa=list(itertools.product(*[grid if q else [0.] for q in s]));actions.append(aa);K=np.zeros((M,len(aa),3));rewards=np.zeros((M,len(aa)));nexts=[i]+[idx[tuple(q-(j==k) for j,q in enumerate(s))] if s[k] else i for k in range(2)]
  for m,(conv,r) in enumerate(models):
   intercept=np.log(conv/(2*(1-conv)))
   for h,p in enumerate(aa):
    p=np.asarray(p);active=np.array(s)>0
    if not active.any(): K[m,h,0]=1;continue
    ref=np.mean(p[active]);u=intercept-beta*(p[active]-anchor)/100-r*beta*np.abs(p[active]-ref)/100
    v=np.exp(u-logsumexp(np.r_[0,u]));K[m,h,1:][active]=arrival*v;K[m,h,0]=1-K[m,h,1:].sum();rewards[m,h]=K[m,h,1:]@p
  assert np.allclose(K.sum(2),1);kern.append((K,rewards,nexts))
 def optimize(weights,rect=False):
  V=np.zeros((T+1,len(S)));policy=np.zeros((T+1,len(S)),int)
  for t in range(1,T+1):
   for i,(K,R,n) in enumerate(kern):
    v=R+K@V[t-1,n];q=np.min(v,axis=0) if rect else weights@v;policy[t,i]=np.argmax(q);V[t,i]=q[policy[t,i]]
  return policy,V
 def evaluate(policy, full=False):
  V=np.zeros((M,T+1,len(S)))
  for t in range(1,T+1):
   for i,(K,R,n) in enumerate(kern):
    a=policy[t,i];V[:,t,i]=R[:,a]+np.sum(K[:,a]*V[:,t-1,n],axis=1)
  return V if full else V[:,T,initial]
 policies=[];oracle=[];first_q=[];oracle_tables=[]
 for m in range(M):
  w=np.eye(M)[m];pol,V=optimize(w);policies.append(pol);oracle_tables.append(V);oracle.append(V[T,initial]);K,R,n=kern[initial];first_q.append(R[m]+K[m]@V[T-1,n])
 # Performance-difference / common-kernel certificate. The componentwise
 # minimum of outcome probabilities gives a subprobability kernel dominated
 # by every model. For strictly positive scenario weights, a zero certificate
 # is equivalent (up to numerical tolerance) to a common optimal policy if
 # all models share outcome support. Positive value certifies irreducible regret.
 O=np.asarray(oracle_tables);oracle=np.array(oracle)
 def envelope(q):
  L=np.zeros((T+1,len(S)));safe=np.ones((T+1,len(S)),bool)
  for t in range(1,T+1):
   for i,(K,R,n) in enumerate(kern):
    Q=R+np.einsum('mae,me->ma',K,O[:,t-1,n]);gap=(O[:,t,i,None]-Q)/oracle[:,None]
    assert gap.min()>-1e-8
    gap=np.maximum(0,gap);kmin=K.min(axis=0)
    # Common-support condition holds for this logit/Bernoulli instance.
    assert np.array_equal(K.min(axis=0)>0,K.max(axis=0)>0)
    L[t,i]=np.min(q@gap+kmin@L[t-1,n]);good=(gap.max(axis=0)<1e-10)&np.all((kmin==0)|safe[t-1,n],axis=1);safe[t,i]=good.any()
  return float(L[T,initial]),bool(safe[T,initial])
 en_lb,common_opt=envelope(np.ones(M)/M)
 if cert_only:return {'envelope_lower':en_lb,'common_optimal_policy':common_opt}
 # oracle policies, rectangular pessimistic, and average kernel policies over a grid of mixtures
 policies.append(optimize(np.ones(M)/M,True)[0]);policies.append(optimize(np.ones(M)/M)[0]);
 for m,n in itertools.combinations(range(M),2):
  for w in [.25,.5,.75]:
   weights=w*np.eye(M)[m]+(1-w)*np.eye(M)[n];policies.append(optimize(weights)[0])
 oracle=np.array(oracle);E=np.array([evaluate(p) for p in policies]).T;assert np.all(E<=oracle[:,None]+1e-8);assert np.allclose(np.diag(E[:,:M]),oracle)
 def mix_lp(G):
  n=G.shape[1];r=linprog(np.r_[np.zeros(n),1],A_ub=np.c_[G,-np.ones(M)],b_ub=np.zeros(M),A_eq=[np.r_[np.ones(n),0]],b_eq=[1],bounds=[(0,None)]*n+[(0,None)],method='highs');assert r.success;return r.x[:-1],r.fun,-r.ineqlin.marginals
 gaps=(oracle[:,None]-E)/oracle[:,None];w,upper,dual=mix_lp(gaps);first_gap=(oracle[:,None]-np.array(first_q))/oracle[:,None];_,lower,qfirst=mix_lp(first_gap);assert lower<=upper+1e-9
 # Information relaxation: seller learns true fixed model after d decisions. A valid
 # lower bound on full adaptive minimax regret follows for ANY prior q on scenarios.
 # Unnormalized belief b=q/V*, propagated with observation likelihoods. Oracle
 # continuation is an optimistic weighted revenue; 1-minus that revenue is a regret LB.
 O=np.asarray(oracle_tables)
 def reveal2(q):
  if T<2:return float(1-np.max(q@((np.array(first_q))/oracle[:,None])))
  b=q/oracle;K,R,n=kern[initial];val=b@R
  for e,j in enumerate(n):
   K2,R2,n2=kern[j];Q2=R2+np.einsum('mae,me->ma',K2,O[:,T-2,n2]);post=(b[:,None]*K[:,:,e]).T
   val+=np.max(post@Q2,axis=1)
  return 1-float(val.max())
 lower2=max(lower,*(reveal2(q) for q in [dual,qfirst,np.ones(M)/M] if np.isclose(q.sum(),1.)))
 assert lower2<=upper+1e-8,(lower2,upper)
 lower2=max(0.,lower2)

 extra={}
 if adaptive and T>=2:
  # Dual-guided, feasible policy enrichment. Two decisions may adapt to observed
  # sale/no-sale outcomes; subsequent continuation selects a fixed library policy.
  library=np.stack([evaluate(p,True) for p in policies],axis=1) # model, policy, t, state
  def rollout1(t,i,b):
   K,R,n=kern[i];out=R.copy()
   for e,j in enumerate(n):
    cont=library[:,:,t-1,j];post=(b[:,None]*K[:,:,e]).T
    choose=np.argmax(post@cont,axis=1);out+=K[:,:,e]*cont[:,choose]
   return out[:,np.argmax(b@out)]
  def rollout2(b):
   K,R,n=kern[initial];out=R.copy()
   for a in range(K.shape[1]):
    for e,j in enumerate(n):
     post=b*K[:,a,e]
     if post.sum()>0:out[:,a]+=K[:,a,e]*rollout1(T-1,j,post)
   return out[:,np.argmax(b@out)]
  G=gaps.copy();adaptive_upper=upper;adaptive_lower=lower2;added=0
  for _ in range(12):
   w2,ub,q=mix_lp(G)
   if ub<1e-10 or not np.isclose(q.sum(),1):break
   adaptive_lower=max(adaptive_lower,reveal2(q))
   v=rollout2(q/oracle);assert np.all(v<=oracle+1e-8)
   col=np.maximum(0,(oracle-v)/oracle)
   # Reduced cost against LP dual; stop if no useful candidate within this rollout family.
   if q@col>=ub-1e-8:break
   G=np.column_stack([G,col]);added+=1
  _,adaptive_upper,q=mix_lp(G)
  if np.isclose(q.sum(),1):adaptive_lower=max(adaptive_lower,reveal2(q))
  assert adaptive_lower<=adaptive_upper+1e-8 and adaptive_upper<=upper+1e-8
  extra={'adaptive_upper':float(adaptive_upper),'adaptive_lower':float(adaptive_lower),'adaptive_certificate_gap':float(max(0,adaptive_upper-adaptive_lower)),'adaptive_columns_added':added}
 return {**extra,'oracle':oracle.tolist(),'nominal_worst_regret':float(gaps[:,0].max()),'rectangular_worst_regret':float(gaps[:,M].max()),'average_kernel_worst_regret':float(gaps[:,M+1].max()),'best_library_deterministic':float(gaps.max(0).min()),'mixture_upper':float(upper),'first_action_lower':float(lower),'two_step_lower':float(lower2),'envelope_lower':en_lb,'common_optimal_policy':common_opt,'certificate_gap':float(upper-lower2),'mixture_nonzero':int((w>1e-8).sum()),'oracle_actions':[actions[initial][p[T,initial]] for p in policies[:M]],'scenario_models':models}

def main():
 p=argparse.ArgumentParser();p.add_argument('--survey',type=Path,required=True);p.add_argument('--prices',type=Path,required=True);p.add_argument('--out',type=Path,default=P/'results');p.add_argument('--start',type=int,default=0);p.add_argument('--stop',type=int,default=None);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
 s=survey(a.survey);q,cases=quotes(a.prices);print('survey',s,flush=True);print('quote cases',len(cases),flush=True);assert cases
 # All qualifying source/market/carrier/departure contexts; one pair per context.
 selected=pd.DataFrame(cases).sort_values(['source','market','date','carrier','flight1','flight2']).to_dict('records')[a.start:a.stop];res=[]
 for i,c in enumerate(selected):
  if i%20==0:print('case',i,flush=True)
  r=dp_case(c['grid'],c['anchor'],-s['coefficients']['Cost']);res.append(c|r)
 summary={k:float(np.mean([r[k] for r in res])) for k in ['nominal_worst_regret','rectangular_worst_regret','average_kernel_worst_regret','best_library_deterministic','mixture_upper','first_action_lower','two_step_lower','certificate_gap']}
 result={'input_sha256':{str(x.name):hashlib.sha256(x.read_bytes()).hexdigest() for x in [a.survey,a.prices]},'survey':s,'quotes':q,'eligible_quote_cases':len(cases),'selected_cases':len(res),'pilot_mean':summary,'cases':res};(a.out/'pilot.json').write_text(json.dumps(result,indent=2));pd.DataFrame(res).to_csv(a.out/'pilot_cases.csv',index=False);print(summary)
if __name__=='__main__':main()
