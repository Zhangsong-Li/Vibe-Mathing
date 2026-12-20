"""Propagation of scalar upper bounds on rational T intervals."""
import numpy as np
from math import factorial

n=15
unit=10**9
def decay(x,t):
    # exp(-tx) by the Taylor polynomial at -tx/64 followed by six squares
    y=(-t*x)*(1./64.)
    p=1./factorial(15)
    for j in range(14,-1,-1):
        p=1./factorial(j)+p*y
    for j in range(6):p=p*p
    return p
def upper(lo,hi,steps,left,right,Q,targets):
    assert unit//20<=lo<hi<=217*unit//100 and 1<=steps<=1024
    assert (0<=left).all() and (left<=right).all() and (right<=8).all()
    b,k,g=np.split(Q,[n,2*n],axis=1)
    k=k+np.sign(targets)[:,None]*np.eye(n)[np.abs(targets)-1]
    t=np.arange(steps+1,dtype=np.float64)[:,None,None]
    t=(lo*(steps-t)+hi*t)/(steps*unit)
    # Any r in the interval suffices. Log is used only as a suggestion.
    with np.errstate(divide='ignore',invalid='ignore',over='ignore',under='ignore'):
        r=-np.log(np.maximum(1.e-60,-k/np.where(b>0.,b,1.)))/t
    r=np.clip(r,left,right)
    assert np.isfinite(r).all()
    u=decay(r,t)
    def endpoint(x):
        convex=b*((1.-decay(x,t))/t)
        tangent=b*((1.-u)/t+(x-r)*u)
        return np.where(b>0.,tangent,convex)+k*x
    out=np.max(g.T/t[:,:,0]+np.maximum(endpoint(left),endpoint(right)).sum(2),axis=0)
    a=lo/unit
    z=np.minimum(right*right*right/3.,2./(a*a*a))
    delta=(hi-lo)/(unit*steps)
    err=(np.maximum(-b,0.)*z).sum(1)*(delta*delta/8.)
    return out+err+2.e-9*(1.+abs(Q).sum(1))
def check(data,bounds):
    W=data['W'];targets=data['targets'];leaves=data['leaves'];actions=data['actions']
    assert W.dtype==np.float64 and W.ndim==2 and W.shape[1]==31
    assert np.isfinite(W).all() and np.max(abs(W))<10**6 and W[:,30].min()>=0
    assert targets.dtype==np.int64 and targets.shape==(len(W),)
    assert (targets>=-n).all() and (targets<=n).all()
    assert actions.dtype==leaves.dtype==np.int64
    assert actions.ndim==2 and actions.shape[1]==28 and leaves.shape[1]==4
    assert (actions>=-1).all() and (actions<len(W)).all()
    last=unit//20;cnt=0
    for leaf in leaves:
        lo,hi,steps,k=map(int,leaf)
        assert last==lo<hi and 0<k and cnt+k<=len(actions)
        last=hi
        l,h=bounds.astype(float)
        assert np.array_equal(l,bounds[0]) and np.array_equal(h,bounds[1])
        done=False
        for slots in actions[cnt:cnt+k]:
            ids=slots[slots>=0]
            assert len(ids)
            q=targets[ids]
            v=upper(lo,hi,steps,l,h,W[ids],q)
            for j,r in zip(q,v):
                i=abs(int(j))-1
                if j>0:h[i]=min(h[i],r)
                elif j<0:l[i]=max(l[i],-r)
                elif r<0:done=True
            if done or (h<l).any():
                done=True;break
        assert done,('missing interval',lo,hi)
        cnt+=k
    assert last==217*unit//100 and cnt==len(actions)
    print('Bulk contradiction on',len(leaves),'intervals using',len(W),'supports and',cnt,'steps',flush=True)
    return W
