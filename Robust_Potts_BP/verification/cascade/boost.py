"""Retain a binary reliability statistic in the one-step Fisher comparison."""
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import subprocess
from cascade.link import Q,improve

class Two:
    def __init__(self):
        self.proc=subprocess.Popen([str(Path(__file__).resolve().parent/'powers')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        self.calls=0
    @lru_cache(40000)
    def bounds(self,t,S,u,R):
        assert all(isinstance(v,int) and 0<=v<Q*2 for v in (t,S,u,R))
        self.proc.stdin.write(f'{t} {S} {u} {R}\n')
        self.proc.stdin.flush()
        h=list(map(int,self.proc.stdout.readline().split()))
        assert len(h)==11 and all(0<=a<2*Q*100 for a in h)
        self.calls+=1
        # Raw quantities in units of 10^-10.
        # Total v, tau, then mass, v and tau on each part.
        def rows(z):
            a,b,c,d,e,f,g,i,j,k,l=z
            w=12*c-11*d
            p=12*(e+i)-11*(f+k)
            r=12*(f+j)-11*(g+l)
            V=(5*a-1)/4; T=(25*b-15*a+2)/12
            A=(5*p-w)/4;B=(25*r-15*p+2*w)/12
            return [V,w,A,B,1-w,V-A,T-B]
        def bnds(i):
            x=F(h[i],Q*100)
            d=x*F(1,10**7)+F(3,Q*100)
            return x,d
        mid=rows([bnds(i)[0] for i in range(11)])
        rad=[sum(abs(s)*bnds(i)[1] for i,s in enumerate(r)) for r in _weights]
        lo=[a-b for a,b in zip(mid,rad)]
        hi=[a+b for a,b in zip(mid,rad)]
        v=lo[0]
        ans=[]
        for k in (1,4):
            V=lo[k+1]
            g=lo[k+2]/hi[k+1];G=min(F(1),hi[k+2]/V)
            assert 0<V<hi[k+1]<hi[k]<1 and 0<g<G
            ans.append((V,V/hi[k],g,G))
        return v,tuple(ans)
    def close(self):
        self.proc.stdin.close()
        assert self.proc.wait()==0
        self.proc.stdout.close()

def _linear():
    def f(z):
        a,b,c,d,e,f,g,i,j,k,l=z
        w=12*c-11*d
        p=12*(e+i)-11*(f+k)
        r=12*(f+j)-11*(g+l)
        V=5*a/4; T=(25*b-15*a)/12
        A=(5*p-w)/4;B=(25*r-15*p+2*w)/12
        return V,w,A,B,-w,V-A,T-B
    return tuple(zip(*[f([F(i==j) for j in range(11)]) for i in range(11)]))
_weights=_linear()

def advance2(q,b,B,r,parts):
    assert q==5 and 0<b<=B<1 and 1<=r<=F(3,2)
    a=b/4;A=B/4
    x=[]
    for mass,v,g,G in parts:
        t=int(Q*a*min(g,(g+a*v)/(1+a*g)))
        S=int(Q*r*mass*(1+F(t,Q))/(1+A*G))
        x.extend([t,S])
    return tuple(x)
def refine(oracle,q,b,B,r,prior,n=35,tol=F(1,50000)):
    v,m=oracle.bounds(*prior)
    for j in range(n):
        p=advance2(q,b,B,r,m)
        z,m=oracle.bounds(*p)
        if z<=v:break
        old=v
        v=z;prior=p
        if v-old<=tol:break
    return v,prior
def strong(one,two,q,b,B,pts,n=35,m=12,stop=None):
    assert q==5 and 0<b<=B<1
    v,P=improve(one,q,b,B,F(1),(3000000,6000000),n=140)
    prior=P+(0,0)
    out=[]
    for i,j in zip(pts,pts[1:]):
        r=F(i,1000);R=F(j,1000)
        v,prior=refine(two,q,b,B,r,prior,n=n if i==1000 else m)
        out.append((r,R,v,prior))
        if stop is not None and stop(r,v,prior):break
    return out
