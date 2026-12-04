"""Independent exact enumeration and direct signal-plan LP verification."""
import itertools,json,argparse
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy import sparse
from scipy.special import softmax,expit
from game_core import Game,MODELS
from hybrid_core import Hybrid
from incidence_audit import likelihoods,experiment_game
from support_zero import zero_policy,counterexample_test
from audit_sensitivity import bernoulli_experiment,diagnostics

def exhaustive(grid,anchor,beta):
    def acts(s):return list(itertools.product(*[grid if q else [0.] for q in s]))
    def prob(s,p):
        active=np.array(s)>0;p=np.asarray(p,float)
        if not active.any():return np.tile([1.,0.,0.],(len(MODELS),1))
        result=[]
        for conv,r in MODELS:
            u=np.exp(np.log(conv/(2*(1-conv)))-beta*(p[active]-anchor)/100
                     -r*beta*np.abs(p[active]-p[active].mean())/100)
            pr=np.zeros(2);pr[active]=.8*u/(1+u.sum())
            result.append([1-pr.sum(),*pr])
        return np.array(result)
    states=[(1,1),(0,1),(1,0)]
    continuation=[np.array([prob(x,a)[:,1:]@a for a in acts(x)]).T for x in states]
    values=[]
    for action in acts((1,1)):
        k=prob((1,1),action);reward=k[:,1:]@action
        for leaves in itertools.product(*(range(v.shape[1]) for v in continuation)):
            values.append(reward+sum(k[:,e]*continuation[e][:,leaves[e]] for e in range(3)))
    values=np.array(values).T;oracle=values.max(axis=1)
    return np.maximum(0,1-values/oracle[:,None])

def direct_signal_lp(G,F):
    M,L=G.shape;Y=F.shape[1]
    A=sparse.csr_matrix((F[:,:,None]*G[:,None,:]).reshape(M,Y*L))
    A=sparse.hstack([A,-np.ones((M,1))],format='csr')
    eq=sparse.hstack([sparse.kron(sparse.eye(Y),np.ones((1,L))),
                       sparse.csr_matrix((Y,1))],format='csr')
    r=linprog(np.r_[np.zeros(Y*L),1],A_ub=A,b_ub=np.zeros(M),
              A_eq=eq,b_eq=np.ones(Y),bounds=(0,None),method='highs')
    assert r.success,r.message
    return float(r.fun)

def verify(output=None):
    counterexample_test()
    report=[]
    for grid in [[80.,160.,320.],[140.,180.,240.],[50.,200.,500.]]:
        anchor=float(np.median(grid));beta=150/anchor
        G=exhaustive(grid,anchor,beta)
        exact,q,_=Game.lp(G)
        g=Game(grid,anchor,beta,cap=(1,1),T=2)
        sol=g.solve(2,False,iterations=256,tol=1e-10)
        assert abs(sol['upper']-exact)<1e-8
        h=Hybrid(g)
        assert zero_policy(g.T,g.initial,g.M,g.kern,h.D)==bool(exact<1e-10)
        lb=[h.bound(q,d) for d in range(3)]
        bayes=float((q@G).min())
        assert lb[0]<=lb[1]+1e-9<=lb[2]+2e-9
        assert abs(lb[2]-bayes)<1e-9
        assert lb[2]<=exact+1e-9
        F=likelihoods(MODELS,2,'split',grid,anchor,beta)
        direct=direct_signal_lp(G,F)
        g.base=G
        calculated=experiment_game(g,F,h,max_iterations=256,return_plan=True)
        plan_risks=np.stack([(F*G[:,plan]).sum(axis=1) for plan in calculated['plan_actions']],axis=1)
        assert abs(float((plan_risks@calculated['plan_weights']).max())-calculated['upper'])<1e-8
        assert abs(direct-calculated['upper'])<1e-8
        assert calculated['global_lower']<=direct+1e-9
        tau=F.min(axis=0).sum()
        assert tau*exact<=direct+1e-9
        ignored=experiment_game(g,np.ones((6,1)),h)
        assert abs(ignored['upper']-exact)<1e-8
        perfect=experiment_game(g,np.eye(6),h)
        assert perfect['upper']<1e-8
        # A forced-choice likelihood is invariant to both unknown dimensions.
        p=np.array([grid[0],grid[-1]])
        expected=softmax(-beta*p/100)
        for c,r in MODELS:
            u=np.log(c/(2*(1-c)))-beta*(p-anchor)/100-r*beta*np.abs(p-p.mean())/100
            assert np.allclose(softmax(u),expected)
        report.append(dict(grid=grid,history_policies=G.shape[1],exact=exact,
                           signal_exact=direct,signal_bound=calculated['global_lower'],
                           enumeration_difference=abs(sol['upper']-exact),
                           signal_lp_difference=abs(calculated['upper']-direct)))
    # Independent class-policy construction checks the finite-error upper bound.
    information_checks=[]
    G=exhaustive([80.,160.,320.],160.,150/160)
    G_original=G.copy()
    for example,(probabilities,trials) in enumerate([
        (np.array([[c] for c,r in MODELS]),[4]),
        (np.array([[c,expit(-.5-r)] for c,r in MODELS]),[2,2]),
        (np.array([[.425+.05*(j//3),.45+.01*(j%3)] for j in range(6)]),[4,4])]):
        G=np.array([[0,.4,.7],[.3,0,.8],[.5,.4,0],
                    [0,.8,.9],[.6,0,.2],[.9,.4,0]]) if example==0 else G_original
        F=bernoulli_experiment(probabilities,trials)
        d,C=diagnostics(probabilities,trials)
        policies=[];class_values=[]
        for k in range(C.shape[1]):
            u,q,w=Game.lp(G[C[:,k]>0]);class_values.append(u);policies.append(w)
        representatives=[np.flatnonzero(C[:,k])[0] for k in range(C.shape[1])]
        chosen=np.argmax(F[representatives],axis=0)
        risks=np.zeros(len(G))
        for m in range(len(G)):
            for y,k in enumerate(chosen):risks[m]+=F[m,y]*(G[m]@policies[k])
        floor=max(class_values)
        upper=floor+(1-floor)*d['affinity_error_bound']
        exact_signal=direct_signal_lp(G,F)
        assert floor<=exact_signal+1e-8
        assert exact_signal<=risks.max()+1e-8<=upper+2e-8
        # Closed-form affinity must match summation over sufficient counts.
        affinity=np.sqrt(F[:,None,:]*F[None,:,:]).sum(axis=2)
        closed=np.ones((len(G),len(G)))
        for k,n in enumerate(trials):
            p=probabilities[:,k]
            closed*=(np.sqrt(p[:,None]*p)+np.sqrt((1-p[:,None])*(1-p)))**n
        assert np.allclose(affinity,closed,atol=1e-12)
        information_checks.append(dict(classes=C.shape[1],trials=trials,
            class_floor=floor,exact_audit=exact_signal,constructed_policy=float(risks.max()),
            affinity_upper=upper,affinity_difference=float(np.max(abs(closed-affinity)))))
    scalar=Game([80.,160.,320.],160.,150/160)
    vector=Game([80.,160.,320.],160.,150/160,arrival=np.full(6,.8))
    assert all(np.array_equal(a[0],b[0]) and np.array_equal(a[1],b[1])
               for a,b in zip(scalar.kern,vector.kern))
    variable=Game([80.,160.,320.],160.,150/160,models=[(.45,.4)]*2,arrival=[.4,.8])
    for K,R,ns in variable.kern:
        assert np.allclose(K[1,:,1:],2*K[0,:,1:])
        assert np.allclose(R[1],2*R[0])
    p=output or Path(__file__).resolve().parents[1]/'results'/'math_verification.json'
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
    (p.parent/'information_verification.json').write_text(json.dumps(dict(
        class_policy_checks=information_checks,arrival_vector_scalar_match=True,
        arrival_event_probability_check=True),indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path);a=ap.parse_args();verify(a.out)
