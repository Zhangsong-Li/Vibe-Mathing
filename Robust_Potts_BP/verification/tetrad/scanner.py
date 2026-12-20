from . import marks
import numpy as np
from pathlib import Path
import ctypes
from functools import cache
@cache
def engine():
    filename=Path(__file__).resolve().parent/'determinants.so'
    c=ctypes.CDLL(str(filename))
    n=ctypes.c_size_t
    p=np.ctypeslib.ndpointer(dtype=np.float64,flags=('C_CONTIGUOUS','ALIGNED'))
    h=np.ctypeslib.ndpointer(dtype=np.int64,flags=('C_CONTIGUOUS','ALIGNED'))
    c.signs.argtypes=[n,n,p,p,p,n,h,h]
    c.signs.restype=n
    c.strictdot.argtypes=[n,n,n,p,p,p]
    c.strictdot.restype=ctypes.c_int
    return c
def dot(A,B):
    assert A.shape[-1]==B.shape[0] and B.ndim==2
    V=np.empty((*A.shape[:-1],B.shape[1]))
    g=engine().strictdot(A.size//B.shape[0],B.shape[0],B.shape[1],np.ascontiguousarray(A),np.ascontiguousarray(B),V)
    assert g==0
    return V
def signs(v,y,tol,limit=2000):
    m,_,k=v.shape
    assert v.shape==(m,6,k) and y.shape==(m,3) and tol.shape==(k,)
    hits=np.zeros(k,np.int64);bytes_=np.empty(limit,np.int64)
    n=int(engine().signs(m,k,np.ascontiguousarray(v),np.ascontiguousarray(y),np.ascontiguousarray(tol),limit,bytes_,hits))
    return hits,bytes_[:n]
def scales(w):
    # w = ordered log gaps, not probabilities
    b=np.cumsum(w,axis=1)
    q=b[:,2,None]
    return np.exp(np.maximum(b-q,-q*.0625-.25*b))
def curves(v,r,tol):
    n,sz,k=v.shape
    assert sz==6 and r.shape==(n,) and tol.shape in ((n,k),(k,))
    b=engine();p=np.ctypeslib.ndpointer(dtype=np.float64,flags=('C_CONTIGUOUS','ALIGNED'))
    u=ctypes.c_size_t
    b.curves.argtypes=[u,u,p,p,p,p,u]
    b.curves.restype=ctypes.c_int
    x=np.full(k,1.e200)
    h=b.curves(n,k,np.ascontiguousarray(v),np.ascontiguousarray(r),np.ascontiguousarray(tol),x,k if tol.ndim>1 else 0)
    assert h==0
    return x
def clipped(v,r,starts):
    n,sz,k=v.shape
    assert sz==6 and r.shape==(n,)
    assert np.all(starts>=0) and np.all(starts+2<k)
    b=engine();p=np.ctypeslib.ndpointer(dtype=np.float64,flags=('C_CONTIGUOUS','ALIGNED'))
    u=ctypes.c_size_t
    h=np.ctypeslib.ndpointer(dtype=np.int64,flags=('C_CONTIGUOUS','ALIGNED'))
    b.clipped.argtypes=[u,u,p,p,u,h]
    b.clipped.restype=ctypes.c_int
    v=np.ascontiguousarray(v)
    assert b.clipped(n,k,v,np.ascontiguousarray(r),len(starts),np.ascontiguousarray(starts,dtype=np.int64))==0
    return v
