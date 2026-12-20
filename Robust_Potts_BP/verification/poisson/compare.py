"""Verify reference-experiment comparisons by subdivision of compact parameters."""
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
import subprocess

UNIT=10**8
ALPHA=F(17,25)
def ceil(x):return -((-x.numerator)//x.denominator)
def code(x):return int(x*UNIT)
def jensen(q,b):
    r=(1+b/(q-1))/(1-b)
    return 4*(r*r+r+1)**3/(27*(r*r+r)**2)
def expcheck(x,y):
    # e^x y < 1 via 1-x/k <= exp(-x/k)
    assert x>=0 and y>0
    if x>=3 or y>=1:return False
    # A positive lower approximation to exp(-x).
    c=10**24
    z=c-ceil(x*c/2**26)
    for _ in range(26):
        z=z*z//c
    return z>y*c

class Program:
    def __init__(self,program):
        self.child=subprocess.Popen([str(program)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        self.n=0
    def check(self,q,x,b,s):
        self.n+=1
        self.child.stdin.write(f'{q} {x} {b} {s}\n')
        self.child.stdin.flush()
        i=int(self.child.stdout.readline())
        assert i>0
        return F(i,UNIT)
    def close(self):
        self.child.stdin.close()
        assert self.child.wait()==0
        self.child.stdout.close()

def verify(q,Bmax,c0,c1,K,co,verbose=False,curve=()):
    c,hp,hm,dp,dm,dd=co
    M=F(Bmax,100)
    T=q*M/(q-1+M)
    assert 0<T<=F(39,100)
    def low(b):return (F(c0)+c1*b)/100
    state=Counter()
    audit=Program(Path(__file__).resolve().parent/'reference')
    def visit(a,b,l,H,n):
        state['boxes']+=1
        b0=(q-1)*a/(q-a)
        v=low(b0)
        u=1/v-1
        l=max(l,v)
        if l>H:return
        th=min(T,b/(1-(1-ALPHA*a)*u/2))
        amp=ceil((q-1)*th/(q-th)*UNIT)
        check=F(amp,UNIT)
        Cx=H*(b-a)*dp*dm/(dp+dm)
        Cs=(H-l)*hp*hm/(hp+hm)
        if Cx+Cs<F(3,10)+(H-1)/4:
            x=max(200000,code((a*dm+b*dp)/(dp+dm)))
            y=code((l*hm+H*hp)/(hp+hm))
            x0=F(x,UNIT)
            s0=F(y,UNIT)
            assert 0<x0<=T and 0<s0<=F(3,2) and 0<th<=T
            cost=H*u*c*th**2+H*dd*((1-ALPHA*a)*u*th/2)**2
            cost+=max((H-s0)*hp,(s0-l)*hm)
            cost+=s0*max((b-x0)*dp,(x0-a)*dm)
            cost+=30*(q+1)*(H*th**(K-1)/(1-th)+s0*x0**(K-1)/(1-x0))
            if cost<2:
                base=audit.check(q,x,amp,y)
                cm=min(F(3,2),H/v,*(max(a,H/c) for a,c in curve))*base*jensen(q,check)
                if expcheck(cost,cm):
                    state['proved']+=1
                    state['maxdepth']=max(state['maxdepth'],n)
                    if verbose and state['proved']%1000==0:
                        print(q,state,'trials',audit.n,'x, S',round(float(a),6),round(float(l),6),flush=True)
                    return
                if n>=36:raise ArithmeticError(('unresolved',q,*map(float,(a,b,l,H,check,th,v,cost,cm))))
        if n>=36:raise ArithmeticError(('depth',q,a,b,l,H))
        if Cx>Cs:
            w=(a+b)/2
            visit(a,w,l,H,n+1);visit(w,b,l,H,n+1)
        else:
            w=(l+H)/2
            visit(a,b,l,w,n+1);visit(a,b,w,H,n+1)
    try:
        visit(F(0),T,low(0),F(3,2),0)
    finally:
        audit.close()
    print('q',q,dict(state),'reference calls',audit.n,flush=True)
    return state
