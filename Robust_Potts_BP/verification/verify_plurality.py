"""Finite-q and alphabet-uniform plurality checks using integer arithmetic."""
from verify_counts import Q, prod, up, rat, ratio, expneg, entropy, ceildiv
from collections import Counter

def masses(a,n=160):
    # A Poisson law bounded below pointwise by the first n+1 terms.
    assert 0<=a<(n+1)*Q
    num=[Q];f=Q;den=Q
    for j in range(1,n+1):
        num.append(prod(num[-1],a)//j)
        f=ceildiv(up(f,a),j)
        den+=f
    den+=ratio(up(f,a),(n+1)*Q-a)
    return [rat(x,den) for x in num]

def advance(n,D,w,terms=160):
    a=prod(D,w)
    e=up(D,Q-w)
    y=ceildiv(e,n)
    r=expneg(y)
    M=[0]*(terms+2)
    p=e
    for j in range(1,terms+2):
        if y<=(j-1)*Q:
            M[j]=min(p,ratio(up(r,p),Q-ceildiv(y,j+1)))
        else:M[j]=p
        p=ceildiv(up(p,y),j+1)
    L=[0]*(terms+1)
    for j in range(terms,0,-1):
        v=max(0,rat(Q,Q+M[j])-M[j+1])
        L[j]=v if j==terms else min(v,L[j+1])
    yes=sum(prod(u,v) for u,v in zip(L,masses(a,terms)))
    return max(0,(n*yes-Q)//(n-1))

def pwr(x,b):
    r=Q
    while b:
        if b&1:r=prod(r,x)
        b>>=1
        x=prod(x,x)
    return r

def success(l,h,q):
    # Integral over the tie variable of (l*(1-t)+h*t)^(q-1).
    if l==h:return pwr(h,q-1)
    if h==0:return 0
    a=b=Q;s=0
    for i in reversed(range(q.bit_length())):
        s=prod(s,a+b)
        a=prod(a,a);b=prod(b,b)
        if q>>i&1:
            s=prod(s,l)+b
            a=prod(a,l);b=prod(b,h)
    return s//q

def exact(n,D,w,terms=160):
    # Explicit bounds for an individual alphabet size.
    a=prod(D,w)+prod(D,Q-w)//n
    e=up(D,Q-w)
    y=ceildiv(e,n)
    if a>terms*Q or y>terms*Q:return 0
    winning=0
    t=masses(a,terms)
    f=masses(y,terms)
    s=0
    for r,v in zip(t,f):
        if r:
            winning+=prod(r,success(s,s+v,n))
        s+=v
    return max(0,(n*winning-Q)//(n-1))

def seed(n,l,L):
    return ((n-4)*Q-4*n*L+2*(n-1)*prod(l,l))//(n+2)

def box(n,l,L,r,R,tails=False,rounds=42):
    c=seed(n,l,L)
    D=rat(r,up(L,L))
    for j in range(rounds+1):
        if entropy(Q,c,l,R) and entropy(Q,c,L,R):return j
        x=(advance if tails else exact)(n,D,prod(l,c))
        if x<=c:return None
        c=x
    return None

def verify(n=180,tails=False,lower=(1,64),upper=(3,20),verbose=0,rdep=False):
    count=Counter()
    work=[(rat(*lower),ratio(*upper),Q,3*Q//2)]
    while work:
        l,L,r,R=work.pop()
        j=box(n,l,L,r,R,tails)
        if j is None:
            if rdep and 15*(L-l)<R-r:
                u=(r+R)//2
                work.extend([(l,L,r,u),(l,L,u,R)]);continue
            if L-l<2**54:raise RuntimeError(('unproved',n,l/Q,L/Q,r/Q,R/Q))
            u=(l+L)//2
            work.extend([(l,u,r,R),(u,L,r,R)])
        else:count[j]+=1
    if verbose:print('threshold',n,'cells',sum(count.values()),'steps',max(count),flush=True)
    return count

def verify_all():
    if not __debug__:
        raise RuntimeError('Use Python with assertions enabled.')
    total=verify(150,True)
    print('q >= 150, cells',sum(total.values()),'steps',max(total),flush=True)
    for q in range(64,150):
        total.update(verify(q))
    print('All q >= 64, cells',sum(total.values()),'steps',max(total),flush=True)
    return total

if __name__=='__main__':verify_all()
