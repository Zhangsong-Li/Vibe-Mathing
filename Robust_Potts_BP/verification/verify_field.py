"""Integer Bernstein test for Appendix H. Python >= 3.10 and NumPy.

Run verify_extension.py to check the covering intervals and this module.
All transforms up to rounded() use arbitrary-precision integers. Afterwards
the code uses bounded int64 arrays with explicit allowances for each floor.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache
from math import comb, factorial, lcm, prod
from itertools import combinations_with_replacement
import numpy as np


@lru_cache(None)
def types(n,q,bound=None):
    # weakly decreasing q-tuples of nonnegative integers summing to n
    if bound is None: bound=n
    if q==1:return [(n,)] if n<=bound else []
    return [(i,)+tail for i in range(min(n,bound),(n+q-1)//q-1,-1)
            for tail in types(n-i,q-1,i)]


@lru_cache(None)
def alltypes(n,q):
    if q==1:return [(n,)]
    return [(i,)+tail for i in range(n+1) for tail in alltypes(n-i,q-1)]


def sortedtype(a):
    return tuple(sorted(a,reverse=True))


def shift(a,i,b):
    return a[:i]+(a[i]+b,)+a[i+1:]


def add(a,b):
    return tuple(x+y for x,y in zip(a,b))


def multi(a):
    return factorial(sum(a))//prod(factorial(i) for i in a)


def powers_to_bernstein(a,l,r):
    # a in ascending order; substitute l + (r-l) t and homogenize in t, 1-t
    n=len(a)-1
    b=[sum(a[k]*comb(k,j)*l**(k-j)*(r-l)**j for k in range(j,n+1))
       for j in range(n+1)]
    c=[sum(F(comb(i,j),comb(n,j))*b[j] for j in range(i+1)) for i in range(n+1)]
    den=lcm(*(x.denominator for x in c))
    return [int(x*den) for x in c]


def nonnegative(c,depth=28):
    if min(c)>=0:return True
    if c[0]<0 or c[-1]<0 or not depth:return False
    # de Casteljau at 1/2, common positive scale factor 2^degree
    n=len(c)-1; left=[]; right=[]
    for j in range(n+1):
        left.append(c[0]<<(n-j));right.append(c[-1]<<(n-j))
        c=[x+y for x,y in zip(c,c[1:])]
    return nonnegative(left,depth-1) and nonnegative(right[::-1],depth-1)


def majorant(q,g,H,D):
    # 1-5(z-1)+(z-1)^2 H(z)/D >= z^(-5)
    l,r=sorted([1-g,1+(q-1)*g])
    if not (l>0 and D>0 and H):raise ValueError("domain")
    a=[-D*j for j in range(1,6)]+H
    if not nonnegative(powers_to_bernstein(a,l,r)):
        raise ArithmeticError('insufficient univariate majorant',q,g)
    P=[6*D,-5*D]+[0]*len(H)
    for k,h in enumerate(H):
        P[k]+=h;P[k+1]-=2*h;P[k+2]+=h
    return P


@lru_cache(1)
def transforms(q,n,N):
    # Preparations for the blossom in the p simplex.
    K=types(N,q)
    alist=[a for d in range(n+1) for a in alltypes(d,q)]
    ids={a:i for i,a in enumerate(alist)}
    lookup=[[factorial(k)//factorial(k-v) if v<=k else 0
             for v in range(n+1)] for k in range(N+1)]
    initial=[]
    for k in K:
        initial.append([prod(lookup[i][j] for i,j in zip(k,a)) for a in alist])
    # in-place triangular transform in descending total degree
    lower=[]
    for i in range(q):
        groups=[]
        for j in range(1,n+1):
            g=[(t,ids[shift(a,i,-j)],comb(a[i],j))
               for t,a in enumerate(alist) if a[i]>=j]
            groups.append(g)
        lower.append(groups)
    return np.asarray(initial,dtype=object),lower,ids


def blossom(q,n,N,g):
    # U[K,alpha] divided by (N)_n * denominator(g)^|alpha| is
    # the Bernstein coefficient at K of the product of (1-g+q*g*p_i)^alpha_i.
    a,b=g.numerator,g.denominator
    I,lower,ids=transforms(q,n,N)
    factors=[(q*a)**d*factorial(N-d)//factorial(N-n) for d in range(n+1)]
    U=I*np.asarray([factors[sum(alpha)] for alpha in ids],dtype=object)
    for groups in lower:
        P=U.copy()
        for j,group in enumerate(groups,1):
            ii,jj,c=zip(*group)
            U[:,ii]+=P[:,jj]*(np.asarray(c,dtype=object)*(b-a)**j)
    start=ids[alltypes(4,q)[0]]
    return U[:,start:].T


@lru_cache(None)
def four_base(q,i,j):
    # Coefficients before multiplying by additional powers of sum(y).
    # Basis order z² I, z diag(y), yy^T, ||y||² I, diag(y²).
    out=defaultdict(lambda:[0]*5)
    def addterm(indices,c,k):
        w=tuple(indices.count(t) for t in range(q))
        for a in alltypes(4-len(indices),q):
            out[add(w,a)][k]+=c*multi(a)
    for k,v in [(0,0),(1,1),(4,2)]:
        if i==j:addterm([i]*v,1,k)
        addterm([i]*(v+1),-1,k)
        addterm([j]*(v+1),-1,k)
        for h in range(q):addterm([h]*(v+2),1,k)
    addterm([i,j],1,2)
    for h in range(q):
        for k in [2,3]:
            addterm([i,h,h],-1,k)
            addterm([j,h,h],-1,k)
            for t in range(q):addterm([t,t,h,h],1,k)
        if i==j:addterm([h,h],1,3)
    return [out[a] for a in alltypes(4,q)]


@lru_cache(1)
def arrays(q,n):
    pairs=list(combinations_with_replacement(range(q),2))
    base=np.array([four_base(q,i,j) for i,j in pairs],dtype=object).transpose(1,0,2)
    pieces=[base]
    groups=[]
    for d in range(4,n+1):
        lst=alltypes(d,q)
        if d>4:
            prev={a:i for i,a in enumerate(alltypes(d-1,q))}
            H=np.zeros((len(lst),len(pairs),5),dtype=object)
            for j in range(q):
                v,w=zip(*[(k,prev[shift(a,j,-1)]) for k,a in enumerate(lst) if a[j]])
                H[list(v)]+=pieces[-1][list(w)]
            pieces.append(H)
        target={a:i for i,a in enumerate(types(d+2,q))}
        groups.append(np.array([[target[sortedtype(shift(shift(a,i,1),j,1))]
                                 for i,j in pairs] for a in lst]))
    return np.concatenate(pieces),groups


def symmetrize(q,n,N,m,g,c,P,D):
    # Shape (3, #w types, #p types, #upper triangular entries).
    # Index 0,1,2 refers to the power of s=lambda/g in the field.
    r=q-1
    b=g.denominator
    K=types(N,q)
    ntri=q*(q+1)//2
    base,groups=arrays(q,n)
    H=base@np.array([[r*c[0],-r*c[1],r*c[4]-c[3]],
                     [0,q*r*c[1],-2*q*r*c[4]],
                     [0,0,q*r*c[2]],[0,0,q*c[3]],[0,0,q*q*r*c[4]]],dtype=object)
    T=blossom(q,n,N,g)
    j0=0;C=None
    for d in range(6,m+1):
        beta=types(d,q)
        new=np.zeros((3,len(beta),len(K),ntri),dtype=object)
        if C is not None:
            ix={a:i for i,a in enumerate(types(d-1,q))}
            for h,v in enumerate(beta):
                for i,l in enumerate(v):
                    if l:new[:,h]+=l*C[:,ix[sortedtype(shift(v,i,-1))]]
        if d<=n+2:
            idx=groups[d-6]
            p0=P[d-6]*q*q*b**(n+2-d)
            # Symmetrize beta=alpha+e_i+e_j.  The orbit size is
            # q! / prod_c multiplicity(c)!.
            factors=[p0*prod(factorial(c) for c in v)*
                     prod(factorial(c) for c in Counter(v).values()) for v in beta]
            tile=T[j0:j0+len(idx)]
            for h in range(ntri):
                rank=np.argsort(idx[:,h])
                column=idx[rank,h]
                starts=np.r_[0,np.flatnonzero(column[1:]!=column[:-1])+1]
                targets=column[starts]
                z=H[j0:j0+len(idx),h][rank]
                A=tile[rank]
                for t in range(3):
                    V=np.add.reduceat(A*z[:,t,None],starts,axis=0)
                    new[t,targets,:,h]+=V*np.array([factors[i] for i in targets],dtype=object)[:,None]
            j0+=len(idx)
        C=new
    assert j0==len(T)
    den=factorial(q)*r*c[0]*D*(b**n)*(factorial(N)//factorial(N-n))*factorial(m)
    return C,den


def initial(q,N,c):
    r=q-1
    c0,c1,c2,c3,c4=c
    d=N*(N-1)
    den=q*r*c0*d
    pairs=list(combinations_with_replacement(range(q),2))
    values=[]
    for k in types(N,q):
        def u(i,j):
            return d+q*q*k[i]*(k[j]-(i==j))-q*(k[i]+k[j])*(N-1)
        trace=sum(u(i,i) for i in range(q))
        values.append([[den*int(i==j),q*r*c1*(N-1)*(q*k[i]-N)*int(i==j),
                    r*c2*u(i,j)+(c3*trace+q*r*c4*u(i,i))*int(i==j)] for i,j in pairs])
    return np.array(values,dtype=object).transpose(2,0,1),den


def tangent(q,A):
    # exact restriction to e_i-e_q
    r=q-1
    pairs=list(combinations_with_replacement(range(q),2))
    k={p:i for i,p in enumerate(pairs)}
    i,j,h=zip(*[(k[a,b],k[a,r],k[b,r]) for a,b in pairs if b<r])
    return A[...,i]-A[...,j]-A[...,h]+A[...,k[r,r],None]


def stats(q,m):
    den=(q-1)*(q-2)*m*(m-1)*(m-2)
    A=[];B=[]
    for v in types(m,q):
        x=m*(m-1)*(m-2)
        y=sum(i*(i-1)*(m-2) for i in v)
        z=sum(i*(i-1)*(i-2) for i in v)
        A.append(q*(x-y)*(q-2))
        B.append(q*((q+1)*y-q*z-x))
    return np.array(A,dtype=object),np.array(B,dtype=object),den


@lru_cache(None)
def lowering(q,d):
    ix={a:i for i,a in enumerate(types(d,q))}
    return np.array([[ix[sortedtype(shift(v,i,1))] for i in range(q)]
                     for v in types(d-1,q)])


def chamber(q,m,V,total=None):
    # Discard just the forced zeros at vertex one, uniform vertex,
    # and a single draw away from the uniform vertex in the top dimension.
    if q==1:
        if total==m:return
        yield V[0]
    elif not m:
        yield V[0]
    else:
        for d in range(m,-1,-1):
            block=V[[a[-1]==0 for a in types(d,q)]]
            if total is not None or d>=2:
                yield from chamber(q-1,d,block,m if total is None else total)
            if d:V=V[lowering(q,d)].sum(axis=1)//q


def positive(q,A,rad):
    # A in upper triangular format, componentwise error at most rad.
    # Certify positive definiteness by rounded Schur complements.
    r=q-1
    I,J=np.triu_indices(r)
    X=np.empty(A.shape[:-1]+(r,r),dtype=np.int64)
    X[...,I,J]=X[...,J,I]=A
    for k in range(r,0,-1):
        m=np.abs(X).max(axis=(-1,-2))
        step=1+(m>>29)
        X=X//step[...,None,None]
        X[...,np.arange(k),np.arange(k)]-=k*(rad+1)
        if X[...,0,0].min()<=0:
            raise ArithmeticError('matrix not verified',k,int(X[...,0,0].min()))
        if k>1:
            X=X[...,0,0,None,None]*X[...,1:,1:]-X[...,1:,:1]*X[...,:1,1:]
        rad=0


def rounded(A,D):
    t=(A*(1<<44))//D
    if t.max()>=1<<58 or t.min()<=-(1<<58):
        raise ArithmeticError("range")
    return np.asarray(t,dtype=np.int64)


def linear(A,i,j):
    d=lcm(i.denominator,j.denominator)
    return d*A[0]+int(d*i)*A[1]+int(d*j)*A[2],d


def validate(q,g,g0,n,N,m,c,H,D,points):
    if not (type(D) is int and all(type(v) is int for v in H) and
            all(x>=0 and y>=0 for x,y in points)):
        raise ValueError("field data")
    if not (q in (3,4,5) and 4<=n<=N and n+2<=m<128 and 0<=g0/g<=1 and
            len(c)==5 and c[0]>0 and all(type(v) is int for v in c)):
        raise ValueError("invalid input")
    P=majorant(q,g,H,D)
    if len(P)!=n-3:raise ValueError("degree")
    s=g0/g
    T,Ld=initial(q,N,c)
    T=tangent(q,T)
    L=T.sum(axis=0)
    positive(q,rounded(L,Ld),1)
    A,B,Ad=stats(q,m)
    C,Cd=symmetrize(q,n,N,m,g,c,P,D)
    C=tangent(q,C)
    count=0
    for s1,s2 in ((s,s*s),((s+1)/2,s),(F(1),F(1))):
        U,Ud=linear(T,s1*g,s2*g*g)
        Ud*=Ld
        Z,Zd=linear(C,s1,s2)
        Zd*=Cd
        for x,y in points:
            common=lcm(x.denominator,y.denominator)
            X,Y=int(common*x),int(common*y)
            # All expressions over a common positive denominator.
            E=L*(common*(Ud//Ld))-X*U
            if Y==0:
                positive(q,rounded(E,common*Ud),1)
                continue
            C0=(B[:,None,None]*E[None]+A[:,None,None]*Y*U[None])*Zd-Y*Z*(Ad*Ud)
            den=Ad*common*Ud*Zd
            X0=rounded(C0,den)
            groups=[]
            for a in chamber(q,m,X0):
                groups.append(a)
                if len(groups)==128:
                    positive(q,np.stack(groups),m+1)
                    count+=len(groups)*len(L);groups=[]
            if groups:
                positive(q,np.stack(groups),m+1)
                count+=len(groups)*len(L)
    assert count==3*sum(int(y>0) for x,y in points)*len(L)*(comb(m+q-1,q-1)-q-1)
    return count
