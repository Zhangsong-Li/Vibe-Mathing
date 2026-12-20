"""Fixed lower comparison experiments for one channel band."""
from fractions import Fraction as F
from pathlib import Path
from functools import lru_cache
import subprocess
import time

Q=10**8
class Chain:
 def __init__(self):
    self.proc=subprocess.Popen([str(Path(__file__).resolve().parent/'recur')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    self.calls=0
 @lru_cache(150000)
 def bounds(self,q,t,S):
    assert 0<t*(q-1)<Q and 0<S<2*Q and isinstance(t,int) and isinstance(S,int)
    self.proc.stdin.write(f'{q} {t} {S}\n')
    self.proc.stdin.flush()
    u,w=map(int,self.proc.stdout.readline().split())
    self.calls+=1
    e=40
    lo=1-F(u+e,Q);hi=1-F(u-e,Q)
    g=(3*lo-1+F(w-e,Q))/(2*hi)
    G=(3*hi-1+F(w+e,Q))/(2*lo)
    assert 0<lo<=hi<=1 and 0<g<=G
    return lo,g,min(G,F(1))
 def close(self):
    self.proc.stdin.close()
    assert self.proc.wait()==0
    self.proc.stdout.close()

def advance(q,b,B,r,m):
    v,g,G=m
    a=b/(q-1);A=B/(q-1)
    t=int(Q*a*min(g,(g+a*v)/(1+a*g)))
    S=int(Q*r*v*(1+F(t,Q))/(1+A*G))
    return t,S
def improve(oracle,q,b,B,r,prior,n=105,tol=F(1,50000),verbose=False):
    assert 0<b<=B<=1 and 1<=r<=F(3,2)
    t,S=prior
    m=oracle.bounds(q,t,S)
    for i in range(n):
        g,C=advance(q,b,B,r,m)
        w=oracle.bounds(q,g,C)
        if verbose and (i%10==0):print(i,t,S,*map(float,m),flush=True)
        if w[0]<=m[0]:break
        delta=w[0]-m[0]
        m=w;t,S=g,C
        if delta<=tol:break
    return m[0],(t,S)
def curve(oracle,q,b,B,pts,det=False):
    assert q==5
    prior=(3000000,6000000)
    out=[]
    for i,j in zip(pts,pts[1:]):
        r=F(i,1000);R=F(j,1000)
        v,prior=improve(oracle,q,b,B,r,prior,n=(150 if i==1000 else 30) if det else (96 if i==1000 else 16))
        out.append((r,R,v,prior))
    return out
