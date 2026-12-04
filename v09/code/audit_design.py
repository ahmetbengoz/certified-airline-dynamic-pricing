"""Finite audit allocation and likelihood-envelope aggregation.

Every reported upper bound is attained by a signal-contingent policy mixture.
Minorant lower bounds remain valid for the UNAGGREGATED experiment. A lower
bound for the aggregated experiment alone would not have that property.
"""
import itertools, time
import numpy as np
from scipy.special import expit,logit,logsumexp
from scipy.stats import binom
from scipy.optimize import linprog

def risk_lp(G):
    M,L=G.shape
    sol=linprog(np.r_[np.zeros(L),1.],A_ub=np.c_[G,-np.ones(M)],b_ub=np.zeros(M),
        A_eq=[np.r_[np.ones(L),0.]],b_eq=[1.],bounds=[(0,None)]*L+[(None,None)],method='highs',
        options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    assert sol.success,sol.message
    w=np.maximum(0,sol.x[:-1]);w/=w.sum()
    q=np.maximum(0,-sol.ineqlin.marginals);q/=q.sum()
    return float((G@w).max()),q,w

def solve_signals(G,F,cost=None,tol=1e-8,maxiter=256):
    """Solve finite signal-dependent library game by column generation."""
    G=np.asarray(G);F=np.asarray(F);M,L=G.shape;Y=F.shape[1]
    assert np.allclose(F.sum(axis=1),1.,atol=1e-10)
    cost=np.zeros(M) if cost is None else np.asarray(cost)
    columns=G+cost[:,None];plans=[];priors=[np.ones(M)/M];lower=0.
    for it in range(maxiter):
        ub,q,w=risk_lp(columns);priors.append(q.copy())
        actions=np.argmin((F*q[:,None]).T@G,axis=1)
        col=(F*G[:,actions]).sum(axis=1)+cost
        lower=max(lower,float(q@col))
        if ub-float(q@col)<=tol:break
        plans.append(actions);columns=np.c_[columns,col]
    ub,q,w=risk_lp(columns);priors.append(q.copy())
    actions=np.argmin((F*q[:,None]).T@G,axis=1)
    lower=max(lower,float(q@((F*G[:,actions]).sum(axis=1)+cost)))
    assert lower<=ub+1e-7
    # Keep a reusable complete contingent plan, not just its worst-case scalar.
    allplans=[np.full(Y,j,dtype=int) for j in range(L)]+plans
    active=np.flatnonzero(w>1e-12);weights=w[active];weights/=weights.sum()
    selected=np.stack([allplans[j] for j in active])
    verify=np.sum([ww*(F*G[:,aa]).sum(axis=1) for ww,aa in zip(weights,selected)],axis=0)+cost
    assert abs(float(verify.max())-ub)<1e-7
    return dict(upper=ub,restricted_lower=lower,restricted_gap=max(0.,ub-lower),
                iterations=it+1,priors=np.array(priors),weights=weights,actions=selected,
                row_risk=verify)

def full_likelihood(probs,trials):
    probs=np.asarray(probs);trials=np.asarray(trials,int);rows=[]
    for row in probs:
        f=np.ones(1)
        for p,n in zip(row,trials):f=np.multiply.outer(f,binom.pmf(np.arange(n+1),n,p)).ravel()
        rows.append(f)
    F=np.array(rows);assert np.allclose(F.sum(axis=1),1,atol=1e-10)
    return F

def selected_probability(p,odds):
    """q=P(book|included), odds=P(include|book)/P(include|no book)."""
    return expit(logit(p)+np.log(odds))

class CountBoxes:
    """Independent binomial counts, without enumerating their Cartesian product.

    h(y) is the uniform mixture of model likelihoods. For each rectangle B,
    W[m,B]=P_h(B)*inf_{y in B} f_m(y)/h(y) is bounded below using affine
    log-likelihood-ratio extrema. Thus W<=F_B componentwise and the weighted
    full-signal risk is minorized before policy minimization.
    """
    def __init__(self,probs,trials):
        self.p=np.asarray(probs,float);self.n=np.asarray(trials,int)
        assert self.p.ndim==2 and self.p.shape[1]==len(self.n)
        assert np.all((self.p>0)&(self.p<1)) and np.all(self.n>=0)
        self.M,self.D=self.p.shape
        self.cdf=[]
        for d,n in enumerate(self.n):
            k=np.arange(n+1)
            self.cdf.append(binom.cdf(k[None,:],n,self.p[:,d,None]))
        self.slopes=logit(self.p)[None,:,:]-logit(self.p)[:,None,:]
        self.constants=np.sum(self.n*(np.log1p(-self.p)[None,:,:]-np.log1p(-self.p)[:,None,:]),axis=2)
        self.boxes=[(np.zeros(self.D,dtype=int),self.n.copy())]
        self.cache={}

    def component_mass(self,d,lo,hi):
        n=self.n[d];p=self.p[:,d]
        # Survival differences avoid cancellation in the upper tail.
        below=np.zeros(self.M) if lo==0 else self.cdf[d][:,lo-1]
        upper=self.cdf[d][:,hi]
        a=upper-below
        use=below>.5
        if use.any(): a[use]=binom.sf(lo-1,n,p[use])-binom.sf(hi,n,p[use])
        return np.maximum(0,a)

    def one(self,box):
        lo,hi=box;key=(tuple(lo),tuple(hi))
        if key in self.cache:return self.cache[key]
        mass=np.ones(self.M)
        for d in range(self.D):mass*=self.component_mass(d,int(lo[d]),int(hi[d]))
        maximum=self.constants+np.sum(np.where(self.slopes>=0,self.slopes*hi,self.slopes*lo),axis=2)
        logratio=np.log(self.M)-logsumexp(maximum,axis=1)
        minor=mass.mean()*np.exp(logratio)
        assert np.all(minor<=mass+1e-11)
        self.cache[key]=(mass,np.minimum(minor,mass))
        return self.cache[key]

    def arrays(self):
        z=[self.one(b) for b in self.boxes]
        return np.stack([r[0] for r in z],axis=1),np.stack([r[1] for r in z],axis=1)

    def refine(self,target):
        while len(self.boxes)<target:
            values=[]
            for b in self.boxes:
                F,W=self.one(b)
                values.append(float((F-W).sum()) if np.any(b[1]>b[0]) else -1.)
            j=int(np.argmax(values))
            if values[j]<1e-15:break
            lo,hi=self.boxes.pop(j)
            # Split the dimension with greatest possible log-likelihood variation.
            slopes=np.max(np.abs(self.slopes),axis=(0,1))
            d=int(np.argmax((hi-lo)*slopes))
            if hi[d]==lo[d]: d=int(np.argmax(hi-lo))
            # Mixture-conditional median prevents spending boxes on empty tails.
            weights=np.ones(self.M)
            for k in range(self.D):
                if k!=d:weights*=self.component_mass(k,int(lo[k]),int(hi[k]))
            mass_total=float(weights@self.component_mass(d,int(lo[d]),int(hi[d])))
            left,right=int(lo[d]),int(hi[d]-1)
            while left<right:
                mid=(left+right)//2
                if float(weights@self.component_mass(d,int(lo[d]),mid))<mass_total/2:left=mid+1
                else:right=mid
            cut=left;h1=hi.copy();h1[d]=cut;l2=lo.copy();l2[d]=cut+1
            self.boxes.extend([(lo.copy(),h1),(l2,hi.copy())])
        F,W=self.arrays()
        assert np.allclose(F.sum(axis=1),1,atol=1e-10)
        return F,W

def compressed_game(g,probs,trials,hybrid=None,target=128,cash_cost=0.):
    start=time.perf_counter();boxes=CountBoxes(probs,trials);F,W=boxes.refine(target)
    cost=np.full(g.M,cash_cost)/g.Z;sol=solve_signals(g.base,F,cost)
    restricted=max(float(np.min((W*q[:,None]).T@g.base,axis=1).sum()+q@cost) for q in sol['priors'])
    lower=0.
    if hybrid is not None:
        lower=max(float(hybrid.tail(g.T,g.initial,(W*q[:,None]).T).sum()+q@cost) for q in sol['priors'])
    assert lower<=restricted+1e-7<=sol['upper']+2e-7
    return dict(upper=sol['upper'],full_restricted_lower=restricted,
                global_lower=lower,aggregation_gap=max(0.,sol['upper']-restricted),
                bins=F.shape[1],raw_outcomes=int(np.prod(np.asarray(trials,dtype=object)+1)),
                seconds=time.perf_counter()-start,minorant_mass_min=float(W.sum(axis=1).min()))
