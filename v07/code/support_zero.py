"""Support-aware zero-regret recursion; numerical residual tolerance explicit."""
from functools import lru_cache
import numpy as np

def zero_policy(T,initial,M,kernels,residual,tol=1e-10):
    @lru_cache(None)
    def safe(t,i,mask):
        if t==0:return True
        K,_,ns=kernels[i]
        members=[m for m in range(M) if mask>>m&1]
        for action in range(K.shape[1]):
            if np.any(residual[t,i][members,action]>tol):continue
            valid=True
            for event,j in enumerate(ns):
                compatible=sum(1<<m for m in members if K[m,action,event]>0)
                if compatible and not safe(t-1,j,compatible):
                    valid=False;break
            if valid:return True
        return False
    return safe(T,initial,(1<<M)-1)

def counterexample_test():
    root=np.array([[[1.,0.]],[[1.,0.]],[[0.,1.]]])
    branch=np.ones((3,2,1));terminal=np.ones((3,1,1))
    kernels=[(root,None,[1,2]),(branch,None,[2]),(terminal,None,[2])]
    residual={(2,0):np.zeros((3,1)),(1,1):np.array([[0.,1.],[1.,0.],[0.,0.]]),
              (1,2):np.zeros((3,1))}
    assert not zero_policy(2,0,3,kernels,residual)
    assert np.all(root.min(axis=0)==0)
    residual[1,1][1]=[0.,1.]
    assert zero_policy(2,0,3,kernels,residual)
