"""Pass to a narrower interval of correlations at a proved lower bound."""
from . import connect
from fractions import Fraction as Q
import numpy as np
def sample(P,e,j):
    k=np.searchsorted(P.E,e,side='right')
    assert 1<=k<=len(P.E)
    k=min(k,len(P.E)-1)
    u=(Q(e)-Q(P.E[k-1]))/(Q(P.E[k])-Q(P.E[k-1]))
    assert 0<=u<=1
    def lerp(V):
        return np.array([float((1-u)*Q(x)+u*Q(y)) for x,y in zip(V[k-1,j],V[k,j])])
    return lerp(P.z['X']),lerp(P.z['V'])
def leave(P,end=None):
    if end is None:end=P.h
    assert P.l<=end<=P.h
    L=np.r_[P.E[P.E<end],end]
    A=[]
    for e in L:
        x,d=sample(P,e,-1)
        A.append((x[0]-d[0])*P.y[-1]-3.e-8)
    for i in range(len(A)-1):
        if min(A[i:i+2])>50.:continue
        g,h=1.-L[i:i+2]
        b,a=A[i:i+2]
        assert min(b*g,(a*g+b*h)*.5,a*h)>1./3.+1.e-8,(end,P.y[-1],L[i],b*g,a*h)
    return min(A)
def join(P,Q1):
    assert P.y[-1]==Q1.y[0]
    assert P.l<=Q1.l<Q1.h<=P.h and Q1.extended
    # Parent coverage is verified by the calling routine.
    E=np.union1d(P.E[(P.E>=Q1.l)&(P.E<=Q1.h)],Q1.E)
    Y=P.y[-1]
    assert 1.<=Y<=500.
    runs=[]
    for i in range(len(E)-1):
        b=E[i:i+2]
        def values(Q,j):
            return tuple(np.stack(t) for t in zip(*(sample(Q,e,j) for e in b)))
        a,r=values(P,-1)
        x,d=values(Q1,0)
        k=connect.change(b,Y,a,r+2.e-10,x,d-2.e-10,Q1.T[0],iters=32)
        assert k>=0,('transition',b,Y)
        runs.append(k)
    return max(runs)
