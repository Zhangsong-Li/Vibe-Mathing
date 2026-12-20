"""High precision values for the first cube of scalar controls."""
from . import grid, axis
from fractions import Fraction as Q
from functools import cache
import numpy as np
@cache
def first():
    J,C,b=grid.ex.table(5,0)
    K,ix=np.unique(J,return_inverse=True)
    a=axis.mesh(0)[0]
    n=a[2]+1
    u=[];v=[]
    for k in K:
        r,i=int(k.real),int(k.imag)
        z=axis.make(*a,r,abs(i))
        assert max(t for (p,t) in z)<Q(3,10**21)
        u.append([p[0] for p,t in z])
        v.append([p[1] if i>=0 else -p[1] for p,t in z])
    u=np.array(u,object);v=np.array(v,object)
    # form rounded, fixed-point tensor factors for the first two axes
    p,inv=np.unique(ix[:,:2],axis=0,return_inverse=True)
    f,g=p.T
    alpha=u[f,:,None]*u[g,None,:]-v[f,:,None]*v[g,None,:]
    beta=v[f,:,None]*u[g,None,:]+u[f,:,None]*v[g,None,:]
    w=3*axis.M
    T=np.empty((n*n,n,C.shape[-1]))
    # Integer evaluation with negligible truncation for speed.
    k=104
    A=(alpha>>(2*axis.M-k)).reshape(len(p),-1)
    B=(beta>>(2*axis.M-k)).reshape(len(p),-1)
    H=u>>(axis.M-k);D=v>>(axis.M-k)
    for j,col in enumerate(C[:,0,:].T):
        I=np.flatnonzero(col)
        r=col.real[I].astype(np.int64).astype(object)
        s=col.imag[I].astype(np.int64).astype(object)
        q,h=np.unique(inv[I],return_inverse=True);e=ix[I,2]
        m=np.zeros((len(q),n),object);t=m.copy()
        np.add.at(m,h,r[:,None]*H[e]-s[:,None]*D[e])
        np.add.at(t,h,s[:,None]*H[e]+r[:,None]*D[e])
        R=A[q].T@m-B[q].T@t
        T[:,:,j]=np.ldexp(R.astype(float),-2*k)/b
    return T.reshape(n,n,n,C.shape[-1])
if __name__=='__main__':
    import time
    from .stream import Mesh
    t=time.monotonic()
    B=first()
    print('sec',time.monotonic()-t,B.shape)
    I,V=Mesh(0,False).sparse(1,np.arange(len(B)))
    print(np.max(abs(B[tuple(I.T)]-V[:,0])))
