"""Construct field tests from the supplied dual vectors in rational arithmetic."""
from . import exact,marks as mx
from fractions import Fraction as Q
from math import comb
from functools import cache
import numpy as np
terms,ix=mx.terms()
im=mx.imag_terms()
real=len(terms)
n=real+len(im)
def tag(t):
    a,i,j=t
    return (tuple(x for x,y in a),tuple(sorted([a[i][0],a[j][0]])))
tags=[tag(v) for v in terms]
pair=[tags.index(t) for t in tags]
for j in pair:assert all(y==0 for x,y in terms[j][0])
pairs=np.r_[pair,np.array(pair)[im]]
indices=np.r_[ix,ix[im]]
def conv(a,b):
    # weights for a product of Bernstein polynomials
    for i in range(a):
        for j in range(b):
            yield i,j,Q(comb(a-1,i)*comb(b-1,j),comb(a+b-2,i+j))
def mult(V,x):
    a=np.r_[exact.lift(V.real),Q(0)]
    b=np.r_[exact.lift(V.imag),Q(0)]
    h=a[indices]*x
    h[im]+=b[ix[im]]*x[real:]
    h[real:]-=b[ix[im]]*x[im]
    return h
def payment(e,w):
    d=np.r_[exact.lift(e),Q(0)]
    x=np.zeros(n,dtype=object)
    np.add.at(x,pairs,d[indices]*w)
    return x
def path(l):
    g=1-l
    return [(l,-2*l,g,0),((1+l)/2,-g,g/2,g),(1,2,0,0)]
def joined(a,b):return np.concatenate([a,b])
def extract(z,k,corrections):
    assert z.shape==(2*k*n,) and np.max(abs(z))<1.e5
    p,m=np.split(exact.lift(z),2)
    v=[];w=[]
    for a,b,f in zip(p.reshape(k,n),m.reshape(k,n),corrections):
        x=exact.lift(a-b,f)
        v.append(x);w.append(np.maximum(abs(x),a+b))
    return np.array(v),np.array(w)
def bulk(l,h,V,e,A,z,nx,plus):
    assert nx in (1,2) and plus>0.
    f='p' if not l else None
    H,R=extract(z,nx+2,[f]*nx+[None,None])
    X=H[:nx];F=H[nx:]
    d=len(V)
    t=V.shape[1];m=nx+t-1
    K=np.zeros((d,m,n),object)
    U=K.copy();D=K.copy();Z=K.copy()
    for a,b,w in conv(t,nx):
        for i in range(d):
            K[i,a+b]+=w*(mult(V[i,a],X[b])-payment(e[i,a],R[b]))
            D[i,a+b]+=w*Q(A[i,a])*X[b]
            U[i,a+b]+=w*X[b]
            Z[i,a+b]+=w*(F[0]*(1-Q(a,t-1))+F[1]*Q(a,t-1))
    W=np.zeros((d+1,m,3,2*n),object)
    for j,a,w in conv(2,d):
        p=(l,h)[j]
        for i,(r,s,t,u) in enumerate(path(p)):
            C=K[a]-D[a]
            W[a+j,:,i,:n]+=w*(r*C+s*Z[a])
            W[a+j,:,i,n:]+=w*(U[a]+t*C-(1-p)*K[a]+u*Z[a])
    T=[joined(x,plus*x) for x in X]
    rows=list(W.reshape(-1,2*n))
    d0=[0]*len(T);d1=[0]*len(rows)
    if not l:
        for k in range(m):d1[3*k]=2
    return np.stack(T+rows),np.array(d0+d1),np.arange(len(T),len(T)+len(rows),3)
@cache
def npow():return exact.mulop(1)
def critical(l,h,y,V,e,A,z,plus):
    assert 0.<y<=Q(1,10) and plus>0
    H,R=extract(z,3,['x','t','t'])
    x,t,f=H;N=npow();Nx=N@x
    assert x[:real].sum()>0
    M0=joined(x*0,x)
    J=[];T=[];Z=[];X=[]
    I=np.eye(n,dtype=object)
    for a in [l,h]:
        v=t-a*Nx
        T.append(v)
        X.append([x,x+y*v])
        Z.append([R[0],abs(I-y*a*N)@R[0]+y*R[1]])
        J.append([joined(r*Nx+s*f,t+(b-1)*Nx+c*f) for r,s,b,c in path(a)])
    J=np.array(J)
    L=len(V)
    C=np.zeros((L+1,3,n),object);B=C.copy()
    for i,j,a in conv(L,2):
        U=N@T[j]
        for k,b,m in conv(2,2):
            W=U+mult(V[i,k],X[j][b])-payment(e[i,k],Z[j][b])
            C[i+j,k+b]+=a*m*W
            B[i+j,k+b]+=a*m*(W-Q(A[i,k])*X[j][b])
    P=np.zeros((L+2,3,3,2*n),object)
    for i,j,a in conv(2,L+1):
        u=(l,h)[i]
        for k,(r,_,b,_) in enumerate(path(u)):
            P[i+j,:,k,:n]+=a*r*B[j]
            P[i+j,:,k,n:]+=a*(b*B[j]-(1-u)*C[j])
    rows=[M0];order=[4]
    for j in range(2):
        for r in J[j]:
            rows.append(M0+y/4*r);order.append(2)
    for j in range(L+2):
        s=Q(j,L+1)
        W=(1-s)*J[0]+s*J[1]
        for a in range(2,5):
            R1=M0+y*Q(a,4)*W+y*y*Q(a*(a-1),12)*P[j,a-2]
            rows.extend(R1)
            order.extend([2 if not l and not j else 0,0,0])
    for v in X:rows.append(joined(v[1],plus*v[1]));order.append(0)
    return np.array(rows),np.array(order),np.arange(1,len(rows)-2,3)
def templates(f):
    l=Q(float(f['l']));h=Q(float(f['h']));p=Q(float(f['plus']))
    v,e,A=f['V'],f['e'],f['A']
    if int(f['c']):T,d,g=critical(l,h,Q(f['r'][1]),v,e,A,f['z'],p)
    else:T,d,g=bulk(l,h,v,e,A,f['z'],int(f['x']),p)
    return T.astype(float),d,g
