"""Reevaluate the deployable plans under held-out demand laws and check the library LP."""
from pathlib import Path
import argparse
from itertools import product
import numpy as np
import pandas as pd
from fees import HERE, MODELS, LIKELIHOODS, game_for, solve_signals
from audit_design import full_likelihood
from verify_design import direct
from quote import screen

OUTSIDE=np.array(list(product([.03,.12,.25],[.25,.60,.95])))
def returns(g,policies):
    """Fixed-policy value for each outside model, evaluated without selecting any new actions."""
    policy=np.stack(policies)
    M,P,I=g.M,len(policy),len(g.states)
    previous=np.zeros((M,P,I))
    for t in range(1,g.T+1):
        next_values=np.zeros_like(previous)
        for i,(kernel,rewards,succ) in enumerate(g.kern):
            actions=policy[:,t,i]
            v=rewards[:,actions].copy()
            for e,j in enumerate(succ):
                v+=kernel[:,actions,e]*previous[:,:,j]
            next_values[:,:,i]=v
        previous=next_values
    return previous[:,:,g.initial]

def cash(matrix,signal,sol):
    return sum(w*(signal*matrix[:,actions]).sum(axis=1) for w,actions in zip(sol['weights'],sol['actions']))

def run(cases,out):
    inputs=pd.read_csv(cases).sort_values(['source','key'])
    choices=screen(pd.read_csv(HERE/'main.csv.gz'))
    records=[]
    for (_,row),c in zip(inputs.iterrows(),choices.itertuples()):
        n=int(c.candidate_labels)
        g=game_for(row,MODELS,8,2)
        losses=g.Z[:,None]*g.base/row.anchor
        keep=solve_signals(losses,LIKELIHOODS[12])
        i=keep['row_risk'];cost=i.max()-i
        change=solve_signals(losses,LIKELIHOODS[n],cost=cost)
        direct_error=np.nan
        if c.grid in [1,143]:
            direct_error=row.anchor*abs(direct(losses,LIKELIHOODS[n],cost)-change['upper'])
            assert direct_error<1e-4
        value=returns(g,g.policies)
        train=cash(value,LIKELIHOODS[n],change)-cash(value,LIKELIHOODS[12],keep)
        assert abs(train.min()-c.low)<1e-4
        other=game_for(row,OUTSIDE,8,2)
        v=returns(other,g.policies)
        test=cash(v,full_likelihood(OUTSIDE,[n,24-n]),change)-cash(v,full_likelihood(OUTSIDE,[12,12]),keep)
        records.append(dict(grid=c.grid,archive=c.archive,labels=n,train_min=train.min(),outside_min=test.min(),
            outside_mean=test.mean(),worst_conversion=OUTSIDE[test.argmin(),0],
            worst_arrival=OUTSIDE[test.argmin(),1],direct_error=direct_error))
    pd.DataFrame(records).to_csv(out,index=False,float_format='%.11g')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    run(a.cases,a.out)
