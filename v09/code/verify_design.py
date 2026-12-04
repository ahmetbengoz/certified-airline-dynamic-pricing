"""Independent enumeration, probability and cost checks for new audit bounds."""
import argparse,itertools,json,sys
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from scipy.special import expit,logit
from scipy.stats import binom
from game_core import Game
from hybrid_core import Hybrid
from audit_design import CountBoxes,full_likelihood,solve_signals,compressed_game,selected_probability

def direct(G,F,cost):
    M,L=G.shape;Y=F.shape[1]
    A=sparse.hstack([sparse.csr_matrix((F[:,:,None]*G[:,None,:]).reshape(M,Y*L)),-np.ones((M,1))],format='csr')
    eq=sparse.hstack([sparse.kron(sparse.eye(Y),np.ones((1,L))),sparse.csr_matrix((Y,1))],format='csr')
    z=linprog(np.r_[np.zeros(Y*L),1],A_ub=A,b_ub=-cost,A_eq=eq,b_eq=np.ones(Y),bounds=(0,None),method='highs')
    assert z.success,z.message
    return float(z.fun)

def run(out):
    results=[];rng=np.random.default_rng(1282026)
    for seed in range(3):
        g=Game([80.,160.,320.],160.,.009375,cap=(1,1),T=2)
        h=Hybrid(g)
        probs=rng.uniform(.1,.9,(g.M,3));n=[2,3,2]
        F=full_likelihood(probs,n);cost=np.full(g.M,.27)/g.Z
        exact=direct(g.base,F,cost);sol=solve_signals(g.base,F,cost)
        assert abs(exact-sol['upper'])<2e-8
        previous=np.inf;fixedq=np.ones(g.M)/g.M;previous_lo=0.
        for target in [1,4,16,36]:
            boxes=CountBoxes(probs,n);coarse,W=boxes.refine(target)
            assert np.all(W<=coarse+1e-12)
            # Verify each minorant against every individual count tuple.
            tuples=list(itertools.product(*(range(v+1) for v in n)))
            for b,(lo,hi) in enumerate(boxes.boxes):
                ix=[j for j,y in enumerate(tuples) if np.all(np.asarray(y)>=lo) and np.all(np.asarray(y)<=hi)]
                href=F[:,ix].mean(axis=0)
                ratio=F[:,ix]/href
                assert np.all(W[:,b,None]<=coarse[:,b].mean()*ratio+2e-12)
            z=compressed_game(g,probs,n,h,target=target,cash_cost=.27)
            lower=float(np.min((W*fixedq[:,None]).T@g.base,axis=1).sum()+fixedq@cost)
            assert previous_lo<=lower+1e-9
            previous_lo=lower
            assert z['upper']<=previous+1e-8;previous=z['upper']
            assert z['global_lower']<=exact+1e-8
            assert z['full_restricted_lower']<=exact+1e-8<=z['upper']+2e-8
            if target==36:assert abs(z['upper']-exact)<2e-8 and z['aggregation_gap']<2e-8
            results.append(dict(seed=seed,target=target,exact_library=exact,**z))
    # Nondegenerate regret matrices exercise the gaps even when an inventory
    # example happens to admit a common policy under all tested models.
    synthetic=[]
    for seed in range(3):
        rng=np.random.default_rng(128114+seed)
        G=rng.uniform(.15,1,(4,4));np.fill_diagonal(G,0)
        probabilities=rng.uniform(.12,.88,(4,3));n=[2,3,2]
        full=full_likelihood(probabilities,n);opt=direct(G,full,np.zeros(4))
        for target in [1,4,16,36]:
            boxes=CountBoxes(probabilities,n);F,W=boxes.refine(target)
            result=solve_signals(G,F)
            lower=max(np.min((W*q[:,None]).T@G,axis=1).sum() for q in result['priors'])
            upper=result['upper']
            assert lower<=opt+3e-8 and opt<=upper+3e-8
            if target==36:assert upper-lower<3e-8
            synthetic.append(dict(seed=seed,target=target,lower=float(lower),upper=upper,exact=opt))
    p=np.linspace(.01,.99,20)
    for r in [1.,2.,4.,8.,20.]:
        q=selected_probability(p,r);back=expit(logit(q)-np.log(r))
        assert np.allclose(p,back,atol=1e-14)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(dict(checks=results,synthetic=synthetic,selection_inverse_max_error=float(abs(p-back).max()),
        direct_lp_max_error=max(abs(r['upper']-r['exact_library']) for r in results if r['target']==36)),indent=2))
    print('Verified',len(results),'aggregation games, direct LPs, minorants and selection inverses',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.out)
