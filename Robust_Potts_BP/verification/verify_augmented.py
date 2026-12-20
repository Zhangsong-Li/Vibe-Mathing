"""Integer count and affinity tests for the additional alphabets in Appendix M."""
from collections import Counter
from verify_plurality import (seed, exact, entropy, rat, ratio, ceildiv,
                              expneg, Q, prod, up)

# lambda<=1/50 and q>=32
def small(n):
    l=ratio(1,50)
    v=seed(n,0,l)
    assert v>Q//2
    for i in range(14):
        z=rat(v*n,4*Q+2*(n-2)*l)
        assert z>Q
        w=ceildiv(n*expneg(z),2)
        if n*w*(Q**2)<2*(Q-l)**2*v:return i
        v=max(v,Q-w)
    raise ArithmeticError((n,v/Q))
def better(n,l,L):
    a=((n-4)*Q**2-4*(n-2)*L*Q+2*(n-1)*L*L)
    assert 0<=l<=L<=Q//6
    return a//((n+2)*Q-4*L)
def boxn(q,l,L,r,R,steps=36):
    c=better(q,l,L)
    assert 0<c<Q and Q<=r<=R
    D=rat(r,up(L,L))
    for j in range(steps+1):
        if entropy(Q,c,l,R) and entropy(Q,c,L,R):return j
        # Thin at an effective signal of at most 5/4.
        D=min(D,rat(5*Q//4,up(L,L)))
        x=exact(q,D,prod(l,c),224 if l<Q//28 else 160)
        if x<=c:return None
        c=x
    return None
def certificate(q,end=150,lo=20):
    st=[(rat(lo,1000),ratio(end,1000),Q,3*Q//2)]
    gw=Counter()
    while st:
        l,L,r,R=st.pop()
        c=boxn(q,l,L,r,R)
        if c is not None:gw[c]+=1;continue
        if R-r<2**60 and L-l<2**56:raise ArithmeticError((q,l/Q,L/Q,r/Q,R/Q))
        if R-r>64*(L-l) and R-r>Q//1000:
            m=(r+R)//2
            st.extend([(l,L,r,m),(l,L,m,R)])
        elif L-l>=2**57:
            m=(l+L)//2
            st.extend([(l,m,r,R),(m,L,r,R)])
        elif R-r>=2**60:
            m=(r+R)//2
            st.extend([(l,L,r,m),(l,L,m,R)])
        else:raise ArithmeticError((q,l/Q,L/Q,r/Q,R/Q))
    return gw

def verify_all():
    if not __debug__:
        raise RuntimeError('Use Python with assertions enabled.')
    first=max(small(n) for n in range(35,64))
    print('Affinity test, maximum steps', first, flush=True)
    total=Counter()
    for n in range(35,64):
        result=certificate(n)
        total.update(result)
        print('q',n,'rectangles',sum(result.values()),'steps',max(result),flush=True)
    print('Plurality test, rectangles',sum(total.values()),'steps',max(total),flush=True)
    return total

if __name__=='__main__':
    verify_all()
