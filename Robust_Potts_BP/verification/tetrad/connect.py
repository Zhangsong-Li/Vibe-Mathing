"""Join two enclosures by iterated coordinate bounds at a common endpoint."""
from . import rectangle as rc,envelope as ev
import numpy as np
def entry(ell,Y,m,r,bound,x,d,t,iters=16,pr=False):
    # m,r shape (2,22) for U at an endpoint y=Y. x,d for (a,u) and (a,U) there.
    h=x[:,0]
    start=np.maximum(abs(h),abs(h-Y*bound))
    D0=np.column_stack([start,abs(m-(x[:,1:]-ev.tpack(ev.N)[1:])/Y)+r])
    return refine(ell,Y,D0,x,d,t,iters,pr)
def change(ell,Y,a,r,x,d,t,iters=16,pr=False):
    D0=abs(a-x)
    D0[:,1:]/=Y
    return refine(ell,Y,D0+r,x,d,t,iters,pr)
def refine(ell,Y,E,x,d,t,iters,pr):
    required=np.min(d,axis=0)
    R=np.max(E,axis=0)+1.e-11/Y
    centers=np.repeat(x[:,None,:],2,axis=1)
    weights=np.repeat(t[None,:46,:],2,axis=0)
    for j in range(iters+1):
        if pr:print(j,'need',max(R/required),'size',R.max(),'a',R[0])
        if max(R/required)<.9999:return j
        box=np.broadcast_to(R,(2,2,len(R)))
        score,img=rc.secants(ell,[Y,Y],centers,box,weights,returnall=True)
        if img is None:return -1
        k=img.reshape(len(R),2).max(1)
        rr=np.maximum(np.minimum(R,k*R),.10*required)+1.e-11
        if np.min(rr/R)>.99999:return -1
        R=rr
    return -1
