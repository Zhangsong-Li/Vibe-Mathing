"""Small T at the four-colouring critical point. All witnesses are dyadics
projected exactly onto the stated cancellation spaces. No LP solver is used.
"""
from fractions import Fraction as Q
from math import factorial, comb, lcm
from functools import cache
import numpy as np
from .modes import N as n, coefficients, basis, inverse, L

t=Q(1,20)
E=np.eye(n,dtype=object)*Q(1)
N=coefficients()[2][0]*12
J=coefficients()[3][0]
assert N[0]==1
def rational(a,shape):
    a=np.asarray(a)
    assert a.shape==shape and a.dtype==np.float64 and np.isfinite(a).all()
    assert np.max(abs(a))<=10**5
    return np.array([Q(float(z)) for z in a.ravel()],dtype=object).reshape(shape)
def ordinary(p,c):
    # Enforce c.N=0 and ((lambda-1)p+lambda c).J=0.
    c=c.copy();c[0]-=c@N
    p=p.copy();k=np.argmax(abs(J))
    p[k]-=((L-1)*p+L*c)@J/((L-1)*J[k])
    return p,c
def sixth(p):
    H=basis(6)[:, :n][1:]
    assert H.shape==(4,n)
    # rational elimination with fixed pivots
    from itertools import combinations
    for cols in combinations(range(n),4):
        pick=list(cols)
        try: B=inverse(H[:,pick])
        except StopIteration:continue
        y=p.copy();y[pick]-=B@(H@p)
        assert not (H@y).any() and y@(N*N)==0
        return y
    raise ArithmeticError('rank')
def row(p,c):
    return np.r_[-p,p+c,Q(0)]
def supports(bounds):
    lo,hi=bounds
    assert lo[0]==hi[0]==1 and (lo>0).all() and (hi<=8).all() and (lo<=hi).all()
    ca=np.vstack([E[1:]-lo[1:,None]*E[0],hi[1:,None]*E[0]-E[1:]])
    return [row(0*c,c) for c in ca]
def phi(u):
    return u*u*sum((-t*u)**j/factorial(j+2) for j in range(14))
def coarse(bounds,co,rows):
    low,high=bounds
    last=None
    for turn in co:
        hmin=np.array(list(map(phi,low)),dtype=object)
        hmax=high*high/2
        left=0*N;right=0*N
        for j,a in enumerate(turn):
            i=1+j//2;s=(-1)**j
            c=-s*(E[i]-N[i]*E[0])
            p,c=ordinary(a[:n],c)
            assert (c==-s*(E[i]-N[i]*E[0])).all()
            rows.append(row(p,c))
            upper=sum(np.maximum(p*hmin,p*hmax))
            (left if s<0 else right)[i]=s*Q(-((-upper*2**40)//1),2**40)
        if last is not None:
            left=np.maximum(left,last[0]);right=np.minimum(right,last[1])
        last=(left,right)
        low=np.maximum(low,N+t*np.minimum(0,left))
        high=np.minimum(high,N+t*np.maximum(0,right))
        assert (left<=right).all() and (low<=high).all()
    return last

# Truncate H after j=14, then take all Bernstein controls on [0,1/20]
# times the current V interval. Common integer denominator D, with a
# rigorous error including rounding and the discarded exponential tails.
D=2**56
error=Q(1,D)+Q(1,10**14)
assert 8**3*Q(1,2)**14/factorial(17)<Q(1,10**14)
@cache
def tmat():
    return np.array([[Q(comb(i,j),comb(30,j))*t**j for j in range(31)] for i in range(31)],dtype=object)
@cache
def moment(w):
    a=np.zeros((31,17),dtype=object)
    for j in range(15):
        for m in range(j+3):
            a[j+m,m]=Q((-1)**j*comb(j+2,m),factorial(j+2))*w**(j+2-m)
    return tmat()@a,tmat()@np.vstack([a[1:],0*a[0]])
@cache
def vmat(l,h):
    return np.array([[sum(comb(k,r)*comb(16-k,m-r)*h**r*l**(m-r)
                          for r in range(m+1))/comb(16,m)
                      for k in range(17)] for m in range(17)],dtype=object)
def controls(box):
    l,h=box
    assert (l<=h).all() and l[0]==h[0]==0
    assert ((N+t*np.minimum(0,l))>=0).all() and ((N+t*np.maximum(0,h))<=8).all()
    out=[]
    for w,x,y in zip(N,l,h):
        a,b=moment(w);c=vmat(x,y)
        v=np.broadcast_to(c[1],(31,17))
        r=(np.stack([b@c,a@c,v])*D)//1
        out.append(r)
    return np.stack(out,axis=-1)
def upper(C,p0,p1,c):
    a=np.stack([p0,p1,c])
    d=lcm(*(u.denominator for u in a.ravel()))
    b=np.array([[int(u*d) for u in v] for v in a],dtype=object)
    v=sum(b[i]*C[i] for i in range(3))
    return Q(v.max(1).sum(1).max(),d*D)+error*sum(abs(a).ravel())
def check_inside(l,h,box):
    assert (l<=h).all() and (l>=box[0]).all() and (h<=box[1]).all()
def check(Dat):
    bounds=rational(Dat['bounds'],(2,n))
    co=rational(Dat['co'],(2,28,30))
    v=rational(Dat['v'],(2,28,30))
    boxes=rational(Dat['boxes'],(3,2,n))
    x=rational(Dat['x'],(45,))
    rows={2:supports(bounds),4:[],6:[]}
    check_inside(*coarse(bounds,co,rows[4]),boxes[0])
    for r,turn in enumerate(v):
        C=controls(boxes[r])
        l,h=boxes[r].copy()
        for j,a in enumerate(turn):
            p,c=ordinary(a[:n],a[n:])
            rows[4].append(row(p,c))
            i=1+j//2;s=(-1)**j
            bound=upper(C,0*N,p,c+s*E[i])
            if s>0:h[i]=min(h[i],bound)
            else:l[i]=max(l[i],-bound)
        check_inside(l,h,boxes[r+1])
    a=sixth(x[:n]);p,c=ordinary(x[n:2*n],x[2*n:])
    rows[6].append(row(a,0*N))
    rows[4].append(row(a+t*p,t*c))
    last=upper(controls(boxes[-1]),a,p,c)
    print('Initial contradiction bound <',float(last)+1.e-10,flush=True)
    assert last<0
    for k in rows:
        A=np.stack(rows[k]);rows[k]=A
        assert not A[:,30].any()
        assert not (A[:,:30]@basis(k,True).T).any()
    return rows,bounds
if __name__=='__main__':
    import sys
    check(np.load(sys.argv[1],allow_pickle=False))
