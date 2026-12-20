"""Common radial comparison and normalization for Mellin coordinates."""
from . import marks as mx
from . import grid
from fractions import Fraction as Q
from math import factorial
import numpy as np
n=23
def allmarks():
    return mx.mode_complex(5)
powers=allmarks()
mu=mx.imag_marks()
N=np.array([2.*(1.-sum(z*z for z in a)) for a in powers])
assert len(mu)+len(N)==n and N[0]==1.
cap=75
def clip(h,p):
    # z in [0,min(1,lambda/(1-lambda)*p/(1-p))]
    if h>=1:return np.ones_like(p)
    return np.minimum(1.,h/(1.-h)*(p/np.maximum(1.-p,1.e-299)))
def radius(lo):
    # lo is (k,3) lower endpoint array. p inverse = E[1+e^q3+...]/4.
    y=np.cumsum(lo[:,::-1],axis=1)
    return np.minimum(1.,4.*(1.+1.e-9)/(1.+np.exp(y).sum(1)))
def blocks(h,lo):
    u=clip(h,radius(lo))
    return np.minimum(256,np.ceil(u*(1.+1.e-9)*256.)).astype(np.int32)
def cut(U):
    # Bernstein restriction to [0,U]
    return np.array([[1.,0.,0.],[1.-U,U,0.],[(1.-U)**2,2.*U*(1.-U),U*U]])
def path(l):
    # entries b,c,w with end values b+(1-l)c and b
    a=1.-l
    pd=np.array([[1.,a,0.],[1.,.5*a,a],[1.,0.,0.]])
    pc=np.array([[0.,l,-2*l],[0.,(1.+l)*.5,l-1.],[0.,1.,2.]])
    return np.stack([pc,pd],axis=1)
def gauges(l,h,u):
    C=cut(u)
    return np.vstack([np.einsum('ij,jab->iab',C,path(p)) for p in (l,h)])
def tpack(v):
    return np.concatenate((v.real,v[...,mu].imag),axis=-1)
def tun(y):
    z=y[...,:len(N)].astype(complex)
    z[...,mu]+=1j*y[...,len(N):]
    return z
def controls(t,l,h,r=1.):
    # t shape (3*n,k)
    k=t.shape[1]
    return (gauges(l,h,r).reshape(12,3)@t.reshape(3,-1)).reshape(6,2*n,k)
def tails(F,T=75):
    # rows are packed weights (F,D)
    assert T>=75
    # e^(-T) <= 2^-108, ratio r=(12 e^(-31T/32))^(32/31)
    # used as r^(b-1/32). For b>=1/4, this is < 2^-22
    # for T>=75. Add slack for l^1 norms and constant terms.
    U,V=F[:,:n],F[:,n:]
    d=V[:,12];a=V[:,18]
    return d-.22*np.maximum(-a,0.)-4.e-5*np.sum(abs(V),1)-1.e-27*np.sum(abs(U),1)
def nomask(lo,ix,I,m):
    return ((lo[I].sum(1)>0)|(ix[I].sum(1)>=m))
