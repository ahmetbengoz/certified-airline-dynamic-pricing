"""Finite pre-selling experiments and globally valid regret lower bounds.

Audit observations are simulated model experiments, NOT real passenger logs.
Likelihoods are integrated analytically; there is no Monte Carlo approximation
in the reported minimax games. The observed audit precedes the selling horizon.
"""
import itertools
import numpy as np
from scipy.special import expit, logsumexp
from scipy.stats import binom
from game_core import Game, MODELS
from hybrid_core import Hybrid

def likelihoods(models, n, design, grid, anchor, beta):
    """P_m(Y=y) for sufficient binomial counts from known shopper exposures.

    equal: all n exposures at (anchor,anchor). split: half at equal fares,
    half at (min(grid),max(grid)). conditional: model-invariant forced choices.
    """
    if n==0 or design=='conditional':
        return np.ones((len(models),1))
    assert design in ('equal','split') and n>=0
    ne=n if design=='equal' else n//2
    ns=n-ne
    p=np.asarray([min(grid),max(grid)],float)
    z=logsumexp(-beta*(p-anchor)/100)-np.log(2)
    spread=beta*(p.max()-p.min())/200
    rows=[]
    for c,r in models:
        ps=expit(np.log(c/(1-c))+z-r*spread)
        rows.append(np.outer(binom.pmf(np.arange(ne+1),ne,c),
                             binom.pmf(np.arange(ns+1),ns,ps)).ravel())
    F=np.array(rows)
    assert np.all(F>=0) and np.allclose(F.sum(axis=1),1,atol=1e-12)
    return F

def experiment_game(g,F,hybrid=None,tol=1e-9,max_iterations=256,return_plan=False):
    """Column generation over complete signal-contingent library plans.

    Every column is an implementable plan y -> one fixed Markov library policy.
    The returned dual lower value is only for that restricted plan class.
    `global_lower` instead uses the common-kernel/partition construction.
    """
    G=np.maximum(0,g.base)
    columns=G.copy()  # plans that ignore every audit outcome
    priors=[np.ones(g.M)/g.M]
    restricted_lower=0.
    plans=[]
    for iteration in range(max_iterations):
        ub,q,w=g.lp(columns)
        weighted=(q[:,None]*F).T@G
        chosen=np.argmin(weighted,axis=1)
        response=(F*G[:,chosen]).sum(axis=1)
        dual=float(q@response)
        restricted_lower=max(restricted_lower,dual)
        priors.append(q.copy())
        if ub-dual<=tol: break
        columns=np.column_stack([columns,response])
        plans.append(chosen)
    ub,q,w=g.lp(columns)
    chosen=np.argmin((q[:,None]*F).T@G,axis=1)
    restricted_lower=max(restricted_lower,float(q@(F*G[:,chosen]).sum(axis=1)))
    h=Hybrid(g) if hybrid is None else hybrid
    global_lb=max(float(h.tail(g.T,g.initial,(q0[:,None]*F).T).sum()) for q0 in priors)
    assert global_lb<=restricted_lower+1e-7<=ub+2e-7
    result=dict(upper=float(ub),global_lower=global_lb,
                restricted_dual_lower=float(restricted_lower),
                restricted_gap=float(max(0,ub-restricted_lower)),
                likelihood_overlap=float(F.min(axis=0).sum()),
                outcomes=F.shape[1],iterations=iteration+1,
                active_plans=int((w>1e-9).sum()))
    if return_plan:
        plans0=[np.full(F.shape[1],j,dtype=int) for j in range(G.shape[1])]+plans
        active=np.flatnonzero(w>0)
        result['plan_weights']=w[active]/w[active].sum()
        result['plan_actions']=np.stack([plans0[j] for j in active])
        result['dual_priors']=np.stack(priors)
    return result

def confidence_models(models,successes,trials,alpha=.05):
    """Simultaneous exact binomial-test screening for a FINITE model family.

    This function is a reusable input adapter, not empirical calibration in this
    study. With independent fixed-design Bernoulli audit exposures and a true
    listed model, union-bound coverage is at least 1-alpha. An empty set raises
    a specification diagnostic; it must never be silently replaced by a model.
    """
    from scipy.stats import binomtest
    successes=np.asarray(successes);trials=np.asarray(trials)
    probs=np.asarray(models,float)
    assert probs.shape[1]==len(successes)==len(trials)
    keep=[]
    for j,row in enumerate(probs):
        if all(binomtest(int(s),int(n),float(p)).pvalue>alpha/len(trials)
               for s,n,p in zip(successes,trials,row)):
            keep.append(j)
    if not keep:
        raise ValueError('No candidate model is compatible with the audit; inspect specification.')
    return keep
