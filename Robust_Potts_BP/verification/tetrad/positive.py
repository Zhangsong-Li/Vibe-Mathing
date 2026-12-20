"""Matrix Bernstein and boundary checks for a batch of fields."""
import numpy as np
from functools import cache
from . import scanner,templates,scalar,axis,envelope as ev
from fractions import Fraction as Q
@cache
def radii(h):
    b=[int(v[0]) for v in axis.mesh(1)]
    return np.array([[[scalar.cap(h,(x,y,z)) for z in b] for y in b] for x in b])
def atT(h,T):
    if h==1.:return 1.
    return scalar.dyadic(4*Q(h)/((1-Q(h))*(scalar.upper(T)-4)))
def boundary(W,G,h,T):
    assert 53<=T<=100
    U=W.copy()
    r=atT(h,T)
    P=ev.cut(r)
    for i in G:U[i:i+3]=P@W[i:i+3]
    # exp(-1/16) < 481/512 (Taylor upper bound)
    s=float(Q(481,512)**T)
    D=U[:,46:]
    v=abs(D).sum(1);w=abs(U[:,:46]).sum(1)
    cost=120.*v*s**3+12.*w*s**12
    norm=abs(W).sum(1)
    for i in G:norm[i:i+3]=max(norm[i:i+3])
    err=4.e-13*norm
    return np.minimum(D[:,31]*.25/(1.+3.*s**5),-D[:,30]/1024.)-cost-err
def first_tail(W,G,h):
    for T in range(65,101,2):
        if np.min(boundary(W,G,h,T))>0.:return T
    if np.min(boundary(W,G,h,100))>0.:return 100
    raise ValueError('tail',h,np.min(boundary(W,G,h,100)))
@cache
def weights(small=False):
    if small:
        from .mini import M
    else:M=axis.mesh(1)
    values=[a+(b-a)*Q(j,n) for a,b,n,r in M for j in range(n+1)]
    def v(d):
        return np.array([float(axis.eup(-d*x))*(1.+1.e-13) for x in values])
    return v(1),v(Q(1,16)),v(Q(5,16))
def diagonals(I,small=False):
    b,c,e=weights(small)
    x,y,z=I.T
    u=e[x]*e[y]
    return np.column_stack([np.maximum(b[y]*b[z],e[x]*c[y]*c[z]),np.maximum(b[z],u*c[z]),np.ones(len(z))])
class Fields:
    def __init__(self,h):
        self.h=h
        self.W=[];self.order=[];self.groups=[];self.ident=[]
    def add(self,F,name):
        W,d,g=templates.templates(F)
        assert np.isfinite(W).all() and abs(W).max()<1.e7
        assert np.min(abs(W).sum(1))>1.e-10
        self.groups.extend(g+len(self.W))
        self.order.extend(d)
        self.ident.extend((name,j) for j in range(len(W)))
        self.W.extend(W)
        return W
    def start(self,X):
        self.G=np.asarray(self.groups,dtype=int)
        self.D=np.asarray(self.order,dtype=int)
        self.V=np.stack(self.W)
        keep=np.ones(len(self.V),bool);keep[self.G+1]=False;keep[self.G+2]=False
        self.sel=np.flatnonzero(keep)
        self.K=self.V.T.copy(order='C')
        self.e=np.max(X.E,axis=0)@abs(self.K)
        for i in self.G:self.e[i:i+3]=max(self.e[i:i+3])
        assert self.e.min()>1.e-11
        self.T=first_tail(self.V,self.G,self.h)
        self.radius=radii(self.h)
        self.fails=np.zeros(len(self.K.T),dtype=np.int64)
        self.example=[]
        return self.T
    def check(self,X,I,V,block=5200,miniature=False):
        L=X.lo[I].sum(1)
        table=X.i[I]
        if miniature:
            from .mini import radii
            r=radii(self.h)[tuple(table.T)]
        else:r=self.radius[tuple(table.T)]
        for small in (False,True):
            mask=(L<self.T)&((r<5.e-11) if small else (r>=5.e-11))
            if not mask.any():continue
            ids=np.flatnonzero(mask)
            if small:
                s=self.sel;Q=self.K[:,s].copy(order='C')
                tau=1.1e-9*self.e[s]
            else:
                s=np.arange(len(self.V));Q=self.K
                tau=(8.e-13 if miniature else 2.45e-11)*self.e
            # In the first cube, indices below six on all three axes
            # use exact Taylor data. The Hermite remainder has zero
            # coefficient in each of those positions.
            if not small and not miniature and L[ids].min()==0.:
                jet=(L[ids]==0.) & (X.j[I[ids]]<6).all(axis=1)
                ids=np.r_[ids[jet],ids[~jet]]
                cut=int(jet.sum())
            else:
                cut=0
            for i in (list(range(0,cut,block))+list(range(cut,len(ids),block))):
                ix=ids[i:min(i+block,cut if i<cut else len(ids))]
                a=V[ix]
                z=(a.reshape(-1,92)@Q).reshape(len(ix),6,len(s))
                if not small:z=scanner.clipped(z,r[ix],self.G)
                u=diagonals(I[ix],miniature)
                if L[ix].min()==0:
                    low=np.where(L[ix]==0,X.j[I[ix]].sum(1),10)
                    for m in (2,4):
                        t=np.flatnonzero(low<m);j=s[self.D[s]==m]
                        if len(t) and len(j):
                            assert not small
                            z[t[:,None],:,j[None,:]]=np.array([1.,0.,0.,1.,0.,1.])
                n,f=scanner.signs(z,u,(8.e-13*self.e if i<cut else tau),30)
                self.fails[s]+=n
                if len(f) and len(self.example)<80:
                    self.example.extend((self.ident[s[k%len(s)]],tuple(I[ix[k//len(s)]])) for k in f[:8])
    def close(self):
        if self.fails.sum():
            raise ValueError(self.h,self.fails.sum(),[(self.ident[u],self.fails[u]) for u in np.flatnonzero(self.fails)[:12]],self.example[:3])
        return len(self.W)
