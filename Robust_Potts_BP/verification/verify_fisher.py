"""Fisher information comparison in Appendix P. Run after building poisson/mass."""
import subprocess
from pathlib import Path
from functools import lru_cache
from fractions import Fraction as F
from math import isqrt
import verify_features as vf
from poisson.pair import cover

UNIT=10**9
def rootlo(x):
    return F(isqrt(x.numerator*UNIT**2//x.denominator),UNIT)
def roothi(x):
    return rootlo(x)+F(1,UNIT)
def exp(x):
    assert x>=0
    return F(vf.expneg(int(x*vf.GRID)),vf.GRID)

class Count:
 def __init__(self):
    self.proc=subprocess.Popen([str(Path(__file__).resolve().parent/'poisson/mass')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    self.calls=0
 @lru_cache(None)
 def value(self,q,s,t):
    r=q-1
    x=int(UNIT*q*t/(1+t))
    S=int(UNIT*s)
    self.calls+=1
    assert s>0 and 0<t<F(1,r) and x>0 and S>0
    self.proc.stdin.write(f'{q} {x} {S}\n')
    self.proc.stdin.flush()
    i=int(self.proc.stdout.readline())
    assert i>0
    return 1-F(i,UNIT)
 def close(self):
    self.proc.stdin.close()
    assert self.proc.wait()==0
    self.proc.stdout.close()

def step(a,q,v,b,B,rho,grid=False):
    r=q-1
    g=max((r*v-1)/(q-2),1-(1-v)/(2*v))
    if q==5:
        g=max(g,min(F(11,10)*v-F(1,10),F(337,1000)))
    assert 0<g<1
    G=[g,F(1)]
    if q==5 or grid:G=[g]+[F(i,10) for i in range(3,10) if g<F(i,10)]+[F(1)]
    assert 0<b<=B<=1 and 1<=rho<=F(3,2)
    z=[]
    for l,u in zip(G[:-1],G[1:]):
        w=b if v>=u*u else B
        s=rho*v*(1+min(F(0),w**2*(v-u**2)/(r+w*u)**2))
        t=b*min(l,(r*l+b*v)/(r+b*l))/r
        z.append(a.value(q,s,t))
    return min(z)

def hell(q,v,b):
    r=q-1
    g=1-(1-v)/(2*v)
    assert g>=0
    z=2-(q-2)*b*g/r
    return q*v/(z+roothi(z*z-(q*b*g/r)**2))
def kh(q,b,B):
    r=q-1
    if B==1:
        return q*q*((1-B)/4+B*F(r,q)*roothi(F(r,q)))
    return curvature(q,b,B)
@lru_cache(None)
def curvature(q,b,B):
    r=q-1
    t=q*B/(r+B)
    k=F(0)
    for j in range(128,256):
        l=F(j,256);u=F(j+1,256)
        x=l*(1-l)
        y=x/(1-t*u)
        z=x/(1-t*(1-l))
        k=max(k,y*roothi(y)+z*roothi(z))
    c=1+b/r
    return q*q*k/(c*rootlo(c))
def test(a,q,b,B,rho,R,split=False,n=65):
    v=F(28,100) if q==5 else F(q-4,q+2)
    r=q-1
    for i in range(n):
        if v>F(1,2):
            K=vf.entropy(F(1,q),-B/r,-b/r,1-F(1,2)/v,F(1),rho,R)
            if R*(1-v)<K:return 'E',i,v
        if v>F(4,5):
            D=hell(q,v,b)
            z=exp(rho*D)
            if q==5:
                D1=q/(roothi(1-b)+roothi(1+b/r))**2
                for _ in range(8):
                    z=min(z,exp(rho*(D1-r*r*z/b)))
            if D>1 and R*kh(q,b,B)*z<1:return 'H',i,v
        u=step(a,q,v,b,B,rho,split)
        if u<=v:break
        v=u
    return '?',i,v

def sweep(a,q,m,M,d=28):
    stack=[(m,M,F(1),F(3,2),0)]
    from collections import Counter
    done=Counter()
    nit=0
    while stack:
        b,B,r,R,n=stack.pop()
        T,i,v=test(a,q,b,B,r,R,n>=6)
        if T!='?':
            done[T]+=1
            nit=max(nit,i)
            continue
        if n>=d:raise ArithmeticError(q,*map(float,(b,B,r,R,v)),done,a.calls)
        if (R-r)>3*(B-b) and (R-r)>F(1,100000):
            z=(R+r)/2
            stack.extend([(b,B,z,R,n+1),(b,B,r,z,n+1)])
        else:
            z=(B+b)/2
            stack.extend([(z,B,r,R,n+1),(b,z,r,R,n+1)])
    print(q,m,M,done,'steps',nit,'calls',a.calls,flush=True)
def verify():
    if not __debug__:
        raise RuntimeError('Use Python without -O.')
    print('initial',cover(5,F(1,32),F(28,100),F(95,100),F(1),[F(4,5),F(1)]),flush=True)
    print('initial h',cover(5,F(28,100),F(43,100),F(999,1000),F(1),[F(2,5)],F(-1,10)),flush=True)
    a=Count()
    try:
        for q,M,N in [(5,9999,10000),(6,8200,10000),(7,6500,9800),(8,4900,6200)]:
            sweep(a,q,F(M,10000),F(N,10000))
    finally:a.close()
if __name__=='__main__':verify()
