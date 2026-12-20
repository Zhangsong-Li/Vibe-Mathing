"""Poisson feature certificate for Appendices D and H. The standalone run
verifies 8/5 <= rho <= 4. Other intervals are supplied by companion scripts.

Python 3.10+ and NumPy. Floating-point linear algebra only proposes integer
polynomial coefficients. All bounds and acceptance tests are rational.
The program recomputes the witnesses and proves coverage by subdivision.
"""
import os
for lib in ('OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS',
            'OMP_NUM_THREADS'):
    os.environ[lib] = '1'
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache
from math import comb, factorial, isqrt, lcm
import numpy as np
import verify_curvature
from verify_signal import expneg, Q as GRID


BITS = 144
UNIT = 1 << BITS
one = F(1)


def ceildiv(a, b):
    return (a+b-1)//b


def up(x):
    return ceildiv(UNIT*x.numerator, x.denominator)


def root_up(x):
    assert x >= 0
    return F(isqrt((x.numerator << (2*BITS))//x.denominator)+1, UNIT)


@lru_cache(None)
def basis(k):
    # A polynomial sum p[j,m] y^j s^m, with j>=1 and j+m<=k.
    cols = [(j, m) for j in range(1, k+1) for m in range(k+1-j)]
    idx = {pair: i for i, pair in enumerate(cols)}
    rows = []
    for ell in range(k+1):
        for a in range(k+1-ell):
            for b in range(k+1-ell-a):
                if not a+b+ell:
                    continue
                # coefficient of t^a s^b in P(1+t+s,s)
                h = []
                if ell == 0:
                    h = [(i, comb(j, a)*comb(j-a, b-m))
                         for i, (j, m) in enumerate(cols)
                         if j >= a and 0 <= b-m <= j-a]
                ii = idx.get((a+ell, b))
                w = comb(a+ell, ell)*(-1)**a
                fac = factorial(a)*factorial(b)*factorial(ell)
                rows.append((a, b, ell, h, ii, w, fac))
    return cols, rows


@lru_cache(None)
def setup(x0, x1, k):
    cols, rows = basis(k)
    center = float((x0+x1)/2)
    J = lcm(x0.denominator, x1.denominator)
    i0, i1 = int(J*x0), int(J*x1)
    t0 = x0/(1-x0)
    scale = [UNIT]
    for ell in range(1, k+1):
        D = one
        if x0 == x1:
            D = 1-x0-(1-2*x0)*(-x0/(1-2*x0))**ell
        scale.append(up(D * x1**(ell-1) * (1-t0)**ell))
    M = np.zeros((len(rows), len(cols)))
    clean = []
    for n, (a, b, ell, h, ii, w, fac) in enumerate(rows):
        for i, f in h:
            M[n, i] += f*(1-center)**a
        if ii is not None:
            M[n, ii] += (1 if ell else -1)*w*center**a
        M[n] *= (fac*scale[ell]/UNIT)**.5
        clean.append((a, b, ell, h, ii, w, scale[ell]*fac,
                      (J-i0)**a, (J-i1)**a, i0**a, i1**a, J**(2*(k-a))))
    target = np.array([float(m == 0) for j, m in cols])
    return clean, M, target, J**(2*k)


def squared_coefficients(data, p):
    """Uniform integer upper bounds on the squared polynomial coefficients."""
    out = []
    for a, b, ell, h, ii, w, factor, u0, u1, x0, x1, common in data:
        f = 0 if ii is None else p[ii]*w
        if ell:
            d = f*x1
        else:
            t = sum(p[i]*n for i, n in h)
            d = max(abs(t*u0-f*x1), abs(t*u1-f*x0),
                    abs(t*u0-f*x0), abs(t*u1-f*x1))
        out.append(d*d*factor*common)
    return out


@lru_cache(None)
def inner(m,j,n,k,r,o):
    # Formal Wick product, with |z|^2 unnormalized, vectors a,b have
    # squared norm r-1, cross o=r-1 or -1. Dimension r-1.
    if min(m,j,n,k)<0:
        return 0
    assert m+2*j==n+2*k
    if j==0:
        return factorial(m)*o**n*(r-1)**k
    return n*(n-1)*(r-1)*inner(m,j-1,n-2,k,r,o) + 2*k*(2*n+2*k+r-3)*inner(m,j-1,n,k-1,r,o)


@lru_cache(None)
def gram(r,j):
    m=range(j%2,j+1,2)
    S,D=[np.array([[inner(i,(j-i)//2,l,(j-l)//2,r,o) for i in m] for l in m],dtype=object) for o in (r-1,-1)]
    return S+(r-1)*D,(r*r-1)*(S-D)


def multiply(a,b):
    z={}
    for (i,j,l,k),u in a.items():
        for (v,w,p,y),x in b.items():
            key=i+v,j+w,l+p,k+y
            z[key]=z.get(key,0)+u*x
    return z


def powers(x,k):
    p=[{(0,0,0,0):1}]
    for i in range(k):
        p.append(multiply(p[-1],x))
    return p


@lru_cache(None)
def data0(q,k,Cmax,smax):
    # Formal variables (T,s,b_i dot Z,||Z||^2). The squared norms of
    # the coefficient vectors b_i are r-1. R vanishes at the mean signal.
    r=q-1
    true=powers({(0,0,0,0):1,(1,0,0,0):r,(0,1,0,0):1},k)
    false=powers({(1,0,0,0):-1,(0,0,1,0):1},k)
    R=powers({(1,0,0,0):2*r,(1,1,0,0):2*r,(2,0,0,0):r*q,(0,0,0,1):r},k//2)
    cols=[(i,b,j) for j in range(min(Cmax,k//2)+1) for b in range(min(smax,k-1-2*j)+1) for i in range(1,k+1-2*j-b)]
    d={}
    for c,(i,b,j) in enumerate(cols):
        for slot,poly in enumerate([true[i],false[i]]):
            for (a,m,u,v),x in multiply(poly,R[j]).items():
                l=u+2*v
                key=(a,b+m,l)
                if sum(key)==0:
                    continue
                if key not in d:
                    d[key]=np.zeros((2,l//2+1,len(cols)),dtype=object)
                d[key][slot,u//2,c]+=x
    return d,cols


def rootmatrix(K):
    w,V=np.linalg.eigh(np.asarray(K,dtype=float))
    X=V[:,w>1.e-12*w.max()]*np.sqrt(w[w>1.e-12*w.max()])
    return X.T


@lru_cache(None)
def radmat(q,k,Cmax,smax):
    d,cols=data0(q,k,Cmax,smax)
    target=np.array([float(b==j==0) for i,b,j in cols])
    r=q-1
    M=[]
    extra=[]
    for (a,b,l),(U,V) in d.items():
        p,c=gram(r,l)
        for j,(L,T) in enumerate(((p,U-V),(c,V))):
            C=rootmatrix(L)@np.asarray(T,dtype=float)
            C*=np.sqrt(factorial(a)*factorial(b)/r/q**(2*a)/(q*r)**l)
            for row in C:
                if row.any():
                    M.append(row)
                    extra.append((a,b,l,j))
    return np.array(M),np.array(extra).T,target


@lru_cache(None)
def arrangements(q,k,jmax,smax):
    """Return sparse integer contraction data. J clears every denominator."""
    r=q-1
    J=r*q**(2*k)*(q*r)**k
    d,cols=data0(q,k,jmax,smax)
    m,extra,target=radmat(q,k,jmax,smax)
    rows=basis(k)[1]
    ind={(a,b,ell):i for i,(a,b,ell,*_) in enumerate(rows)}
    indexed=np.array([ind[tuple(row[:3])] for row in extra.T])
    which=extra[3]
    sparse=[]
    for (a,b,ell),(U,V) in d.items():
        G0,G1=gram(r,ell)
        for slot,(G,A) in enumerate(((G0,U-V),(G1,V))):
            if not G.any() or not A.any():
                continue
            vector=[[(i,c) for i,c in enumerate(row) if c] for row in A]
            entries=[(i,j,c) for i,row in enumerate(G)
                     for j,c in enumerate(row) if c]
            factor=factorial(a)*factorial(b)*q**(2*(k-a))*(q*r)**(k-ell)
            sparse.append((ind[a,b,ell],slot,vector,entries,factor))
    return m,indexed,which,target,sparse,J,cols


def radial_coefficients(p,sparse,n):
    values=[[0]*n,[0]*n]
    for row,slot,vector,entries,factor in sparse:
        u=[sum(c*p[i] for i,c in b) for b in vector]
        z=sum(u[i]*u[j]*c for i,j,c in entries)
        if z < 0 or type(z) is not int:
            raise ArithmeticError('Gram error')
        values[slot][row]=factor*z
    return values


# Appendix H. Interpolate the numerator for each quadratic-form entry in q.
# The column with index i of this transformation gives the coefficient
# of q^(d-i), scaled by d!, using the nodes q=3,...,d+3.
def interpolation(d):
    result=[]
    for k in range(3,d+4):
        p=[1];den=1
        for i in range(3,d+4):
            if i!=k:
                den*=k-i
                p=[a-i*b for a,b in zip([0]+p,p+[0])]
        result.append([c*(factorial(d)//den) for c in reversed(p)])
    return result


@lru_cache(None)
def interpolated_matrices(k,m,s):
    d=2*k+1
    nodes=interpolation(d)
    points=defaultdict(lambda:[0]*(d+1))
    for Q in range(3,4+d):
        r=Q-1
        data,cols=data0(Q,k,m,s)
        for (a,b,e),(U,V) in data.items():
            scale=factorial(a)*factorial(b)*Q**(d-2*a-2*e-1)
            A,B=gram(r,e)
            for slot,C,T in [(0,A,U-V),(1,B,V)]:
                nz=[[(i,y) for i,y in enumerate(row) if y] for row in T]
                for i,x in enumerate(nz):
                    for j,y in enumerate(nz):
                        c=scale*C[i,j]
                        if not c:continue
                        for l,u in x:
                            for h,v in y:
                                if l<=h:
                                    points[(slot,a,b,e,l,h)][Q-3]+=c*u*v*(1+(l<h))
    fac=factorial(d)
    terms=defaultdict(list)
    pairs={}
    for (slot,a,b,e,l,h),vec in points.items():
        for i,col in enumerate(zip(*nodes)):
            coef,rem=divmod(sum(z*w for z,w in zip(col,vec)),fac)
            if rem:raise ArithmeticError('Lagrange')
            if coef:
                index=pairs.setdefault((l,h),len(pairs))
                terms[slot,a,b,e,i].append((index,coef))
    out=[]
    for st in range(2):
        for row,(a,b,e) in enumerate(rows0(k)):
            poly=[(i,terms[st,a,b,e,i]) for i in range(d+1) if (st,a,b,e,i) in terms]
            if poly:out.append((st,row,e,poly))
    return list(pairs),out


@lru_cache(None)
def interval_forms(x,X,k,j,b):
    qmid=min(4096,max(3,round(2/(x+X))))
    M,idx,which,target,sparse,J,cols=arrangements(qmid,k,j,b)
    pairs,mats=interpolated_matrices(k,j,b)
    D=2*k+1
    J=lcm(x.denominator,X.denominator)
    numer0,numer1=int(x*J),int(X*J)
    powers=[(numer0**i*J**(D-i),numer1**i*J**(D-i)) for i in range(D+1)]
    weights=[up((1-X)**(-e-1)) for e in range(k+1)]
    return M,idx,which,target,(pairs,mats,powers,weights),J**D*UNIT,cols


def interval_coefficients(p,sparse,n):
    pairs,out,powers,weights=sparse
    # After reciprocal substitution each polynomial in x is divided
    # by (1-x)^(ell+1). Bound each signed coefficient at its worse end.
    v=[p[i]*p[j] for i,j in pairs]
    values=[[0]*n for _ in range(2)]
    for st,row,e,poly in out:
        total=0
        for i,coeff in poly:
            z=sum(v[l]*c for l,c in coeff)
            total+=z*powers[i][int(z>0)]
        assert total>=0 and type(total) is int
        values[st][row]=total*weights[e]
    return values

@lru_cache(None)
def hellinger(q,l,L,r):
    """Return U in [0,1] for which all 0 < u <= U pass the Hellinger test."""
    beta=-(q-1)*l
    z=F(q-1,q)
    K=q*q*((1-beta)/4+beta*z*root_up(z))
    if q==3:
        for lo,hi,k in verify_curvature.STRIPS:
            if lo <= -L <= -l <= hi:
                K=min(K,k)
    def ok(u):
        v=1/(1+u)
        s=1-u/2
        a=2+(q-2)*L*s
        m=s+u*u/(3*(1+u)) if q==3 else s
        D=r*q*v/(a+root_up(a*a-(q*L*m)**2))
        e=expneg((GRID*D.numerator)//D.denominator)
        return D>1 and r*K*e < GRID
    if ok(one):
        return one
    if not ok(F(0)):
        return F(0)
    lo,hi=F(0),one
    for _ in range(14):
        m=(lo+hi)/2
        if ok(m):
            lo=m
        else:
            hi=m
    return lo


def entropy(x0,l,L,h0,h1,r,R):
    """A lower bound for rho*u/(1+u) when the strict test does not hold."""
    if l < 0:
        q=x0.denominator
        a=L*L-L*(1-L)*F(q-2,q)
        b=(1-l)*(1+(q-1)*l)
        if not b:
            return F(0)
        z=F(q,2)
        if a:
            z=min(z,b*(R+a)/(a*(R-a)))
        k=b+a*z
        G=(R*z-k)/(k*k)
        n=1+h0*L*(F(q,2)-1)
        return R/(1+max(n*G,R-1))
    c=2*x0+(1-2*x0)*l
    if not c:
        return F(0)
    # For fixed h, lambda, y and 1/rho extremize over W in [0,1/c].
    # At y=1 or y=cW write n/k=a+bW.
    ans=1
    for h in h0,h1:
        for g in l,L:
            A=(1-h)*g/(1-g)
            for a,b in ((1+A,-A),(h/(1-g),((1-h)*(c-g)-h*g*c)/(1-g))):
                for tau in (1/r,1/R):
                    w=1/c
                    if b<0:
                        w=min(w,max(0,(b*tau-a)/(2*b)))
                    ans=max(ans,(1-a)*tau,tau+(a+b*w)*(w-tau))
    return 1/ans


@lru_cache(None)
def rows0(k):
    return [(a,b,ell) for a,b,ell,*_ in basis(k)[1]]


def envelopes(x1,l,L,u,h0,h1,rho,k):
    """Upper bounds for each C^a B^b D^ell/u, affine in h on [h0,h1]."""
    t=x1/(1-x1)
    lm=min(max((1-t)/2,l),L)
    C=[up(((1-lm)*(t+lm)+u*(t+(1-t)*max(l*h,L*h)))/rho) for h in (h0,h1)]
    D=[up((1-l+u*(1-min(l*h,L*h)))/rho) for h in (h0,h1)]
    B=up(max(l*l,L*L)/rho)
    if min(C+D)<0:
        raise ArithmeticError('invalid weights')
    c,d=[[[base**i for i in range(k+1)] for base in V] for V in (C,D)]
    bpower=[B**i for i in range(k+1)]
    delta=abs(C[0]-C[1])*abs(D[0]-D[1])
    out0,out1=[],[]
    for a,b,ell in rows0(k):
        deg=a+b+ell
        extra=0
        if a and ell:
            extra=a*ell*delta*max(c[0][a-1],c[1][a-1])*max(d[0][ell-1],d[1][ell-1])
        den=(4*u.numerator) << (BITS*(deg-1))
        mult=bpower[b]*u.denominator
        out0.append(ceildiv((4*c[0][a]*d[0][ell]+extra)*mult,den))
        out1.append(ceildiv((4*c[1][a]*d[1][ell]+extra)*mult,den))
    return out0,out1


def dot(v,w):
    return sum(i*j for i,j in zip(v,w,strict=True))


stats=Counter()
worst=0


def witness(x,X,l,L,u,U,h,H,r,R,short,mode,extension=False):
    global worst
    k,jmax,smax=mode
    radial=jmax>0
    if radial and x<X:
        M,idx,which,target,sparse,J,cols=interval_forms(x,X,k,jmax,smax)
    elif radial:
        q=x.denominator
        if not x==X==F(1,q):
            raise ValueError("radial polynomials require a fixed q")
        M,idx,which,target,sparse,J,cols=arrangements(q,k,jmax,smax)
    else:
        data,M,target,J0=setup(x,X,k)
        J=J0*UNIT
        cols=basis(k)[0]
    weights=envelopes(X,l,L,u,h,H,r,k)+envelopes(X,l,L,U,h,H,r,k)
    # Include the interval below the lower endpoint u, where
    # 1/rho <= u_actual/(K*(1+u_actual)).
    if short:
        K=r*u/(1+u)
        lo=K/(R-K)
        small=envelopes(X,l,L,lo,h,H,R,1)
        j=0
        for i,(a,b,ell) in enumerate(rows0(k)):
            if a+b+ell==1:
                for v in range(2):
                    weights[v][i]=max(weights[v][i],small[v][j])
                j+=1
            if u>1 and a+b+ell==2:
                for v in range(2):
                    w=weights[v][i]
                    weights[v][i]=ceildiv(w*(u.numerator+u.denominator)**2,
                                          4*u.numerator*u.denominator)
    # Refine the factor D_ell <= 1 used by setup on an interval.
    if x<X and not radial:
        even=up(1-x)
        odd=up(1-x+X**3/(1-2*X)**2)
        refine=[(i,odd if ell%2 else even)
                for i,(a,b,ell) in enumerate(rows0(k)) if ell>=2]
        for w in weights:
            for i,factor in refine:
                w[i]=ceildiv(w[i]*factor,UNIT)
    w0=h+(1-h)*x/(1-x)
    w1=H+(1-H)*X/(1-X)
    w0=max(F(0),w0)
    w1=min(one,w1)
    if w0>w1:
        raise ArithmeticError("empty weight interval")
    W=np.array(weights,dtype=float)/float(UNIT)
    if radial:
        W=W[:,idx]
        split=which
    else:
        split=np.asarray([int(ell>0) for a,b,ell in rows0(k)])
    trials=(one,F(4,3),F(3,4),F(5,3),F(1,2),F(5,2),F(1,4),F(4))
    if extension:
        trials=(one,F(5,3),F(4,3),F(2),F(5,2),F(3,4),F(1,2),F(4),F(1,4),
                F(13,20),F(7,8),F(9,8),F(3,2),F(3,5))
    for omega in trials:
        # For scalar features the perpendicular part can be bounded using
        # just ell=0, ell=1 and ell>=2. See Appendix D.
        A=omega+(1-omega)*(w0 if omega>1 else w1)
        if radial or omega<=1:
            Wp=W*(float(A)*(1-split)+float(A/omega)*split)
        else:
            z=X*X/(1-3*X+X*X)
            E=A*(z+(1-z)/omega)
            Wp=W*np.array([float(A if ell==0 else A/omega if ell==1 else E)
                           for a,b,ell in rows0(k)])
        # Lower endpoint typically costs more. Mix in the far endpoint
        # if a first trial does not already prove the box.
        base=(.85*Wp[0]+.15*Wp[1]) if l<0 else (.15*Wp[0]+.85*Wp[1])
        avg=.90*base+.05*(Wp[2]+Wp[3])
        for _ in range(4):
            G=M.T@(M*avg[:,None])
            try:
                z=np.linalg.solve(G+1.e-13*np.eye(len(target)),target)
            except np.linalg.LinAlgError:
                break
            total=target@z
            if total<=0 or not np.all(np.isfinite(z)):
                break
            z/=total
            vals=Wp@((M@z)**2)
            if max(vals)<1.000005:
                p=[round(float(s)*(1<<50)) for s in z]
                mass=sum(p[i] for i,(_, *tail) in enumerate(cols) if not any(tail))
                if radial:
                    method=interval_coefficients if x<X else radial_coefficients
                    V,T=method(p,sparse,len(weights[0]))
                    bound=[omega.numerator*i+omega.denominator*j for i,j in zip(V,T,strict=True)]
                else:
                    V=squared_coefficients(data,p)
                    a,b=omega.numerator,omega.denominator
                    c=X*X/(1-3*X+X*X) if omega>1 else F(0)
                    bound=[w*(a*c.denominator if not ell else b*c.denominator+
                               (a-b)*c.numerator*(ell>=2))
                           for w,(_,_,ell) in zip(V,rows0(k),strict=True)]
                cost=A.numerator*max(dot(bound,w) for w in weights)
                budget=A.denominator*omega.numerator*J*mass*mass*UNIT
                if not radial:
                    budget*=c.denominator
                if 10**6*cost < 999999*budget:
                    stats['accepted']+=1
                    stats['weighted']+=int(omega!=1)
                    stats['radial']+=int(radial)
                    worst=max(worst,ceildiv(10**9*cost,budget))
                    return True
            # A numerical heuristic for abandoning the proposal.
            if avg@((M@z)**2)>1.0001:
                break
            avg=.4*avg+.6*Wp[int(np.argmax(vals))]
    return False


def cover(x,X,l,L,mode,r=F(8,5),R=F(2),maxlevel=64,*,extension=False,extra=None):
    """Both children of each split are retained. No uncovered endpoints."""
    if l<0 and (x!=X or x!=F(1,x.denominator) or L>0):
        raise ValueError('invalid negative-channel box')
    if extension and not F(3,2)<=r<=R<=F(8,5):
        raise ValueError("incorrect Appendix H range")
    if not extension and r< F(8,5) and not (L<=0 and x==X and x.denominator>=12 and r>=1):
        raise ValueError('unsupported initial interval')
    if mode[1]==0 and X>F(1,4):
        raise ValueError('scalar split bound used outside q>=4')
    U0=F(2) if extension else F(5,3)
    stack=[(x,X,l,L,r,R,F(0),one,F(0),U0,0),
           (x,X,l,L,r,R,max((1-U0)/2,-X/(1-2*X)),F(0),one,U0,0)]
    while stack:
        box=stack.pop()
        x,X,l,L,r,R,h,H,u,U,level=box
        # Only reciprocals of integers need to be retained.
        if x<X:
            X=F(1,ceildiv(X.denominator,X.numerator))
            if x:
                x=F(1,x.denominator//x.numerator)
            if x>X:
                continue
        stats['boxes']+=1
        h=max(h,(1-U)/2,-X/(1-2*X))
        u=max(u,1-2*H)
        if r>1:
            U=min(U,1/(r-1))
        # The q>=12 negative extension uses a pair-of-children bound
        # at the bottom of the range. The ordinary calls use r>=8/5.
        if r==1 and L<=0 and x==X and x.denominator>=12:
            U=min(U,F(6,x.denominator-4))
        if u>U or h>H:
            continue
        K=entropy(x,l,L,h,H,r,R) if h>=0 else F(0)
        if extra is not None:
            # 'extra' raises the necessary X=rho*(1-v) under failure of
            # the field test. None denotes an excluded moment box.
            K=extra(l,L,r,R,u,U,h,H,K)
            if K is None:
                stats['geometric']+=1
                continue
        if K:
            u=max(u,K/(R-K))
        if l<0 and u<1 and extra is None:
            upper=hellinger(x.denominator,l,L,r)
            if upper>=U:
                stats['Hellinger']+=1
                continue
            u=max(u,upper)
        if u>U:
            stats['entropy']+=1
            continue
        # Restrict the short interval to the current upper endpoint U.
        short=u<K/(r-K)
        u0=min(U,K/(r-K)) if short else u
        low=K*(1+u0)/u0 if short else r
        if u0>0 and witness(x,X,l,L,u0,U,h,H,low,R,short,mode,extension):
            continue
        if level>=maxlevel:
            raise ArithmeticError('unresolved',box,[round(float(t),8) for t in box])
        # Width heuristics only set the order of subdivision.
        span=[3*(X-x),L-l,F(1,20)*(R-r),F(1,6)*(H-h),F(1,12)*(U-u0)]
        if extra is not None:
            span=[3*(X-x),L-l,F(1,5)*(R-r),F(1,3)*(H-h),F(1,9)*(U-u0)]
        if not u0:
            span=[X-x,L-l,0,0,0]
        j=2*span.index(max(span))
        z=(x,X,l,L,r,R,h,H,u,U,level+1)
        m=((u0 if j==8 else z[j])+z[j+1])/2
        if not z[j]<m<z[j+1]:
            raise ArithmeticError('empty split',box)
        stack.append(z[:j]+(m,)+z[j+1:])
        stack.append(z[:j+1]+(m,)+z[j+2:])


def verify():
    global worst
    stats.clear()
    worst=0
    verify_curvature.verify()
    for r,R,hi in ((F(8,5),F(2),F(7,8)), (F(2),F(4),F(13,16))):
        for q in range(3,21):
            x=F(1,q)
            mode=(10,3,5) if q<=5 else ((9,2,5) if q<=10 else (9,0,0))
            lo=-F(1,q-1)
            if q==3:
                low=lo
                for a,b,c in reversed(verify_curvature.STRIPS):
                    if low!=-b:
                        raise ValueError("gap between curvature intervals")
                    cover(x,x,-b,-a,(12,3,7),r,R)
                    low=-a
                cover(x,x,low,-F(1,5),(10,3,5),r,R)
                cover(x,x,-F(1,5),F(0),(13,5,4),r,R)
            else:
                cover(x,x,lo,F(0),mode,r,R)
            if q<=10:
                endpoint=F(9,10) if R==2 else hi
                start=F(0)
                if q==3:
                    cover(x,x,F(0),F(1,4),(12,4,5),r,R)
                    start=F(1,4)
                cover(x,x,start,endpoint,mode,r,R)
        print('discrete through',r,R,dict(stats),flush=True)
        # The analytic small corner is proved in the note.
        cover(F(1,512),F(1,11),F(0),hi,(9,0,0),r,R)
        cover(F(0),F(1,512),F(1,512),hi,(9,0,0),r,R)
        print('all through',r,R,dict(stats),flush=True)
    print('largest certified ratio at most',worst,'/ 1000000000')


if __name__=='__main__':
    verify()
