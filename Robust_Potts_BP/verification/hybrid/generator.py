"""Integer/rational generator comparison for the Euclidean plus Fisher field."""
from pathlib import Path
import subprocess
from fractions import Fraction as F
from math import comb
from functools import lru_cache
import numpy as np
from poisson.coefficients import (UNIT,pp,perm,move,rep,moments,vt,lift,scale,Counter,defaultdict)

def times(a,b):
    r=[F(0)]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b):r[i+j]+=x*y
    return r
def add(a,b):
    c=[F(0)]*max(len(a),len(b))
    for i,x in enumerate(a):c[i]+=x
    for i,x in enumerate(b):c[i]+=x
    return c
def power(a,n):
    out=[F(1)]
    for j in range(n):out=times(out,a)
    return out
def simp(a,b,n):
    # Columns of the Bernstein expansion of 1,t,...,t^n on [a,b].
    assert 0<=a<=b<=1
    return [times(power([F(1),a],n-j),power([F(1),b],j)) for j in range(n+1)]
def bern(a,b,n):
    return [[v/F(comb(n,j)) for j,v in enumerate(row)] for row in simp(a,b,n)]
def parts(y):
    L=[y[0]];R=[y[-1]]
    while len(y)>1:
        y=[(a+b)/2 for a,b in zip(y,y[1:])]
        L.append(y[0]);R.append(y[-1])
    return L,R[::-1]
@lru_cache(None)
def cheb(K,T,q):
    p=[F(1)];v=[-F(1),2/T]
    for _ in range(K-4):p,v=v,add(times([-2,4/T],v),[-x for x in p])
    Q=[F(0)]*3+[x/sum(p) for x in p]
    assert len(Q)==K and sum(Q)==1
    w=[1-sum(Q[:j+1]) for j in range(K-1)]
    assert w[:3]==[F(1)]*3
    errors=[]
    for r in range(3):
        f=[F(0)]
        for j in range(r+1):
            B=[comb(i,j)*x for i,x in enumerate(Q) if i>=j]
            f=add(f,times(B,power([1,-1],j)))
        f=times(f,power([T,-1],r))
        n=len(f)-1
        controls=[sum(x*y for x,y in zip(row,f)) for row in bern(F(0),T,n)]
        Y=[controls]
        for _ in range(5):Y=[z for x in Y for z in parts(x)]
        errors.append(max(max(abs(v) for v in x)/(1-F(i+1,len(Y))*T)**(r+1)
                          for i,x in enumerate(Y)))
    cost=q*sum(x*y for x,y in zip(errors,[10,6,2]))
    return w,F(int(cost*10**7)+1,10**7)
def proj(q,k,L,J,fisher):
    assert 5<=q<=8 and 2<=k<=min(L,J) and max(L,J)<=20
    m=k-2 if fisher else k
    idx={a:i for i,a in enumerate(pp(k,q))}
    Z=np.zeros((len(idx),len(pp(m,q)),q,q),dtype=np.int64)
    for j,a in enumerate(pp(m,q)):
        a=a+(0,)*(q-len(a))
        if fisher:
            for i in range(q):
                for l in range(q):
                    u=list(a);u[i]+=1;u[l]+=1
                    g=perm(u)
                    Z[idx[g],j,i,l]=int(-q*q*UNIT*moments(q,g,k)[0][1])
            continue
        X=Counter()
        for l in range(3):
            for y,r in move(a,k-l):
                c=((-1)**l)*comb(2,l)*r
                for i in range(q):
                    z=y[:i]+(y[i]+l,)+y[i+1:]
                    X[perm(z),i,i]+=c
                    if y[i]:
                        d=c*y[i]
                        for h in range(q):
                            e=rep(z,i,h);v=perm(e)
                            X[v,i,h]+=d;X[v,h,i]+=d
                            if y[i]>=2:
                                f=c*comb(y[i],2)
                                for b in range(q):X[perm(rep(e,i,b)),h,b]+=f
        for (g,i,l),w in X.items():
            if w:Z[idx[g],j,i,l]=int(w*q*q*UNIT*moments(q,g,k)[0][1])
    for n in range(k,J):Z=lift(q,n,Z,True)
    Z=Z.transpose(1,0,2,3)
    for n in range(m,L):Z=lift(q,n,Z,False)
    P=q*np.eye(q,dtype=np.int64)-1
    assert scale(Z)<10000*UNIT
    Z=(P@Z@P)//(q*q)
    assert scale(Z)<30*UNIT and np.array_equal(Z,Z.swapaxes(-1,-2))
    return Z

def matrix(W,Z):
    # |weights|_1 <= 1600, in two limbs.
    assert 1<=len(W)<=30 and all(len(v)==len(Z) and sum(abs(a) for a in v)<=1600 for v in W)
    assert len(Z)<=18 and scale(Z)<=45*UNIT
    w=np.array([[int(a*10**10) for a in v] for v in W],dtype=np.int64)
    u=10**4
    A=w//(10**6);B=w%(10**6)
    assert np.abs(A).sum(axis=1).max()<=17000000
    X=Z.reshape(len(Z),-1)
    # 17 million or 18 million times 45 billion is below 10^18.
    r=(A@X)//u+(B@X)//(10**10)
    return r.reshape((len(w),)+Z.shape[1:])

def rhs(q,L,c):
    D=[]
    for p in pp(L,q):
        y=p+(0,)*(q-len(p))
        d=[1+c*F(L+1,L+1-j) for j in y]
        a,b=F(1,q),sum(d)/(q*q)
        D.append([[int(10**8*(a+b-(x+z)*a+(x if i==j else 0)))
                  for j,z in enumerate(d)] for i,x in enumerate(d)])
    return np.array(D,dtype=np.int64)
def scan(D,s,rows,K,J):
    p=Path(__file__).resolve().parent/'check'
    q=D.shape[-1]
    with subprocess.Popen([str(p)],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as a:
        def put(z):a.stdin.write(np.ascontiguousarray(z,dtype=np.int64).tobytes())
        P,W=len(D),len(s)
        put([q,P,W,K,J]);put(D);put(s)
        n=0
        for X,Y,Z in rows:
            assert X.shape==(P,W,q,q) and Y.shape==Z.shape==(P,J,q,q)
            for R in (X,Y,Z):
                assert np.array_equal(R,R.swapaxes(-1,-2))
                put(R)
            n+=1
        assert n==K
        a.stdin.close()
        out=a.stdout.read()
        assert a.wait()==0
    bound,count=map(int,out.split())
    assert count==P*W*K*J and bound<=500*10**6
    return F((bound+9999)//10000+1,100)
class Generator:
 def __init__(self,q,L,J,K,T):
    self.q=q;self.L=L;self.J=J;self.K=K;self.T=T
    self.V=[vt(q,a) for a in pp(J,q)[1:]]
    self.w,self.tail=cheb(K,T,q)
    self.X=np.stack([proj(q,k,L,J,False) for k in range(2,K+1)])
    self.H=np.stack([proj(q,k,L,J,True) for k in range(2,K+1)])
    assert all(-1<=v<=1 and (1+abs(v))/(1-v)<=14 and abs(v-tau)/(1-v)<=F(1,2) for v,tau in self.V)
 def field(self,c):
    self.c=c
    assert 0<=c<=1 and c.denominator<=10000
    self.Z=self.X+(self.H*c.numerator)//c.denominator
    assert scale(self.Z)<=45*UNIT
    self.D=rhs(self.q,self.L,c)
    self.R=self.Z[:,:,0,:,:].copy()
 def bounds(self,T):
    # Matrix norms of R and R' relative to I+cH.
    q=self.q;K=self.K;w=self.w
    assert 0<T<=self.T
    ans=[]
    for j in [0,1]:
        def power(X,k):return F(0) if k<j else X[k-j]*(k if j else 1)
        W=[[x*(power(X,k)-power(X,k+1)/q) for k,x in enumerate(w)]
            for X in bern(F(0),T,K-1-j)]
        A=matrix(W,self.R)
        for s in [1,-1]:
            B=s*A[:,:,None]
            C=np.zeros_like(B[0])
            ans.append(scan(self.D,[0],((v,C,C) for v in B),len(B),1))
    return ans
 def coeff(self,t,T,y,alpha,h,kappa=F(0)):
    # Upper bound of the residual divided by 1-v. t<=parameter<=T, y<=x/t<=1.
    assert 0<=t<T<=self.T<1 and 0<=y<=1 and 0<=alpha<=1 and 0<=kappa<=3 and 0<=h<=1
    q,K,w=self.q,self.K,self.w
    Y=bern(y,F(1),K-1)
    X=bern(t,T,K)
    ss=[int(10**6*(v-tau)/(1-v)) for v,tau in self.V]
    def rows():
        for u in X:
            a=[z*(u[i]-u[i+1]/q) for i,z in enumerate(w)]
            assert sum(abs(z) for z in a)<=65
            A=matrix([a],self.Z)[0]
            R=A[:,0]
            Z=np.empty_like(A[:,1:])
            assert scale(A)<=100*UNIT
            for i,(v,tau) in enumerate(self.V):
                n,d=v.numerator,v.denominator
                assert abs(n)+d<=100000
                Z[:,i]=(A[:,i+1]*d-R*n)//(d-n)
            W=[];V=[]
            for b in Y:
                B=[F(0)]
                for v in b:B.append(B[-1]+v)
                D=[(u[k]-alpha*u[k+1])*B[k]+kappa*u[k+1]*(1-b[k]) for k in range(K)]
                W.append([z*(D[i]-D[i+1]/q) for i,z in enumerate(w)])
                V.append([-h*z*(u[i]*b[i]-u[i+1]*b[i+1]/q) for i,z in enumerate(w)])
            assert all(sum(abs(z) for z in a)<=65 for a in V)
            G=matrix(W,self.R).swapaxes(0,1)
            H=matrix(V,self.R).swapaxes(0,1)
            assert scale(G)<=200*UNIT
            yield Z,G,H
    return scan(self.D,ss,rows(),K+1,K)
