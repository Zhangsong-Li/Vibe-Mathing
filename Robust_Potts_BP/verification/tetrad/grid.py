from . import marks as ex
from . import axis
import numpy as np
from functools import cache
from fractions import Fraction as R
from pathlib import Path
import time
def major(a,b):
    # Each row is a lower exponent vector for an elementary product.
    P=np.asarray([0 if j<=a else 480 for j in range(3)])
    Q=np.asarray([0 if j<=b else 480 for j in range(3)])
    S=30+(480-P)//4; T=30+(480-Q)//4
    return np.asarray([(x+y)//2 for x in [P,S] for y in [Q,T]])
@cache
def limits(k):
    J,C,B=ex.table(5,k)
    K=np.unique(J)
    rho={b:0 for b in K}
    if k:
        for j,ij in enumerate(ex.IJ):
            I=J[np.any(C[:,j,:]!=0,axis=1)]
            lower=major(*ij)
            # Any dominating monomial works. Prefer one that saturates
            # real exponents and leaves slack in the oscillatory terms.
            a=I.real.astype(int)
            assert a.min()>=0
            z=a[:,None,:]-lower[None]
            scores=np.min(np.where(z<0,z,z+480*((I.imag==0)&(a%15==0))[:,None,:]),axis=-1)
            assert np.min(np.max(scores,axis=-1))>=0
            p=lower[np.argmax(scores,axis=-1)]
            for b,r in zip(I.flat,p.flat):rho[b]=max(rho[b],int(r))
    return rho
def label(k):
    A=axis.mesh(k)
    vals=[];lo=[];loc=[];idx=[]
    for j,(a,b,n,s) in enumerate(A):
        vals.extend(np.linspace(a,b,n+1));lo.extend([a]*(n+1))
        loc.extend([j]*(n+1));idx.extend(range(n+1))
    return tuple(map(np.asarray,(vals,lo,loc,idx)))
@cache
def coeffs(k,code):
    r,i=int(code.real),int(code.imag)
    assert code==r+1j*i
    cap=limits(k)[code]
    values=[]
    for z in axis.mesh(k):
        err,mag=axis.generate(k,z,(r,abs(i)),cap)
        assert err<(R(1,10**12) if k else R(1,10**16)),(k,z,r,i,cap,float(err))
        assert mag<R(1001,1000),(k,z,r,i,cap,float(mag))
        c=axis.make(*z,r,abs(i))
        values.extend(complex(a/axis.B,(b if i>=0 else -b)/axis.B) for (a,b),e in c)
    return np.array(values)
def cache_gen(k,prefix='pos4'):
    K=np.unique(ex.table(5,k)[0])
    M=np.stack([coeffs(k,w) for w in K],axis=1)
    file=Path(prefix)/('axis%d.npy'%k)
    np.save(file,M)
    print('mesh',k,M.shape,file,flush=True)
if __name__=='__main__':
    for k in [0,1,2]:cache_gen(k)
