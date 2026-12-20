"""Contractions of the tensor grid. Arithmetic bounds use ordinary
binary64 products and sums (or fused multiply-add)."""
from .grid import *
from collections import Counter
def front(k,T,px=None):
    val,lo,ic,j=label(k)
    if px is None:px=np.arange(len(val))
    m=np.searchsorted(lo[px],T-lo[px,None]-lo[None,px])
    a,b=np.nonzero(m)
    order=np.argsort(-m[a,b])
    return np.c_[px[a[order]],px[b[order]],m[a[order],b[order]]]
def index(sub,z):
    a,b,m=sub.T
    aa=np.repeat(a,m);bb=np.repeat(b,m)
    first=m.cumsum()-m
    c=z[np.arange(len(aa))-np.repeat(first,m)]
    return np.stack([aa,bb,c],axis=1)
class Mesh:
 def __init__(self,k=0,trusted=True):
    J,C,b=ex.table(5,k)
    self.k=k
    self.m=1 if k==0 else 6
    self.r=46 if k==0 else 92
    self.val,self.lo,self.i,self.j=label(k)
    self.ab,self.bmax,self.layout=None,None,None
    self.prepare(trusted,J,C,b)
 def prepare(self,trusted,J,C,b):
    # C_{a m l} exact complex integer, last two indices = entry, coefficient
    K,ix=np.unique(J,return_inverse=True)
    if isinstance(trusted,np.ndarray):V=trusted
    elif trusted:V=np.stack([coeffs(self.k,t) for t in K],axis=1)
    else:V=np.load('pos4/axis%d.npy'%self.k)
    assert V.shape==(len(self.val),len(K))
    self.Z=V
    pairs,inv=np.unique(ix[:,:2],axis=0,return_inverse=True)
    self.A=V[:,pairs[:,0]];self.B=V[:,pairs[:,1]]
    self.columns=[]
    self.C=C
    self.base=b
    self.E=np.sum(abs(C.real)+abs(C.imag),axis=0)/b
    for i,col in enumerate(C.reshape(len(C),-1).T):
        nz=np.nonzero(col)[0]
        row=inv[nz];last=ix[nz,2]
        p,v=np.unique(row,return_inverse=True)
        # c_{pt} indexed by leading exponent pair and third exponent
        H=np.zeros((len(p),len(K)),np.complex128)
        H[v,last]=col[nz]
        assert len(nz)==np.count_nonzero(H) and len(p)<=96 and len(K)<=132
        # constrain error by doing only nonzero products (even the dense form
        # has at most 132 members in each linear combination)
        T=H@V.T
        # send through real GEMM
        self.columns.append((p,np.ascontiguousarray(np.concatenate([T.real,-T.imag],axis=0)/b)))
 def slice(self,sub,zidx=None):
    x,y,m=sub.T
    span=int(max(m))
    full=(self.A[x]*self.B[y]).T.copy(order='C')
    whole=np.concatenate([full.real,full.imag],axis=0)
    live=full.shape[0]
    kept=m[:,None]>np.arange(span)[None]
    ii=np.nonzero(kept.reshape(-1))[0]
    out=np.empty((self.m*self.r,len(ii)))
    shift=0.
    for j,(p,d) in enumerate(self.columns):
        X=whole[np.r_[p,p+live]].T
        U=d[:,:span] if zidx is None else d[:,zidx[:span]]
        v=X@U
        if len(ii)==v.size:out[j]=v.reshape(-1)
        else:out[j]=v.reshape(-1)[ii]
    return out.reshape(self.m,self.r,len(ii))
 def chunks(self,T,px=None,size=1500,first=0,last=None):
    F=front(self.k,T,px)
    z=np.arange(len(self.val)) if px is None else px
    end=len(F) if last is None else min(last,len(F))
    for i in range(first,end,size):
        sub=F[i:min(i+size,end)]
        V=self.slice(sub,px)
        yield i,index(sub,z),np.ascontiguousarray(V.transpose(2,0,1))
 def sparse(self,T,ids):
    W=list(self.chunks(T,px=ids,size=len(ids)**2))
    return W[0][1],W[0][2]
if __name__=='__main__':
    import sys
    for k in map(int,sys.argv[1:]):
        t0=time.monotonic()
        X=Mesh(k,False)
        print('k',k,'sec%.2f'%(time.monotonic()-t0),flush=True)
        for i,I,M in X.chunks(75,size=512,last=1800):
            print(i,len(I),np.max(abs(M)),M.shape,'sec%.2f'%(time.monotonic()-t0),flush=True)
