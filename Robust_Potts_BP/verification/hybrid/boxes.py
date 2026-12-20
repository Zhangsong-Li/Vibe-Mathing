"""Subdivision for the mixed field. Mesh queries are exact integer inputs."""
from fractions import Fraction as F
from collections import Counter
import subprocess
from pathlib import Path
from poisson.compare import ceil,expcheck
from verify_fisher import step
import time
scale=10**8
def floor(x):return int(x*scale)
def number(x):
    i=floor(x)
    assert F(i,scale)==x
    return i
def beta(q,t):return (q-1)*t/(q-t)
def prior(q,b,m):
    d=q*b/((q-1)*(1-b)*m)
    return 1+(3+d)*d*d/4
class Mesh:
 def __init__(self):
    self.child=subprocess.Popen([str(Path(__file__).resolve().parent/'mesh')],text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    self.calls=0
    self.n=0
 def value(self,q,b,x,s,c,m):
    self.calls+=1
    code=ceil(b*scale)
    self.child.stdin.write(f'{q} {m} {x} {code} {s} {number(c)}\n')
    self.child.stdin.flush()
    i,k,e=self.child.stdout.readline().split()
    assert int(i)>0 and int(k)>0
    self.n+=int(k)
    return F(int(i),scale)*prior(q,F(code,scale),m)
 def close(self):
    self.child.stdin.close()
    assert self.child.wait()==0
    self.child.stdout.close()

def lower(a,q,t,T,n=23):
    b=beta(q,t);B=beta(q,T)
    v=F(q-4,q+2)
    for _ in range(n):
        nv=step(a,q,v,b,B,F(1))
        if nv<=v:break
        v=nv
    return v
def minratio(v,t,T,alpha,kappa):
    u=(1-v)/(2*v)
    assert kappa*T*u<1
    def gap(x):return u*(1-alpha*x)/(1-kappa*x*u)
    y=1-max(gap(t),gap(T))
    assert 0<y<1
    return F(int(y*10000),10000)
def verify(audit,q,t,T,c,h,v,y,C,bounds,tail,m=8,depth=33,verbose=False):
    hp,hm,dp,dm=bounds
    st=Counter()
    Smin=v+(1-v)*h
    B=beta(q,T)
    assert 0<v<1 and 0<=h<1 and y*t>=F(5,100)
    def visit(a,b,l,H,n):
        st['boxes']+=1
        # Only x=t' y' with t<=t'<=T and y<=y'<=1.
        u=min(T,b/y)
        R=min(F(3,2),H/Smin)
        z=min(F(3,2)*(1-v),R*(1-v),(F(3,2)-l)/(1-h))
        cost=z*C+(R+H)*tail
        ex=H*(b-a)*dp*dm/(dp+dm)
        es=(H-l)*hp*hm/(hp+hm)
        if ex+es < F(1,6)+max(F(0),H-Smin)*F(3,2):
            x=floor((a*dm+b*dp)/(dp+dm))
            s=floor((l*hm+H*hp)/(hp+hm))
            x0=F(x,scale);s0=F(s,scale)
            assert 0<x0<=T and 0<s0<=F(3,2)
            cost+=max((b-x0)*dp,(x0-a)*dm)*H+max((H-s0)*hp,(s0-l)*hm)
            cost+=(s0-H)*tail
            if cost<2:
                value=audit.value(q,beta(q,u),x,s,c,m)
                if expcheck(cost,R*value):
                    st['ok']+=1
                    st['maxdepth']=max(st['maxdepth'],n)
                    if verbose and st['ok']%2000==0:
                        print('steps',st['ok'],'x,S',float(a),float(l),flush=True)
                    return
                if n>=depth:raise ArithmeticError(('unresolved',q,*map(float,(a,b,l,H,v,y,c,h,C,cost,value,R))))
        if n>=depth:raise ArithmeticError(('depth',n,float(a),float(l)))
        if es>ex:
            w=(l+H)/2
            visit(a,b,l,w,n+1);visit(a,b,w,H,n+1)
        else:
            w=(a+b)/2
            visit(a,w,l,H,n+1);visit(w,b,l,H,n+1)
    visit(y*t,T,Smin,F(3,2),0)
    return st
def params(row):
    t,T,c,alpha,kappa,h,m=row
    return (F(t,1000),F(T,1000),F(c,100),F(alpha,1000),F(kappa,1000),F(h,10000),m)
def constants(g,a,row):
    q=g.q
    t,T,c,alpha,kappa,h,m=params(row)
    v=lower(a,q,t,T)
    y=minratio(v,t,T,alpha,kappa)
    g.field(c)
    co=g.coeff(t,T,y,alpha,h,kappa)
    B0=g.bounds(T)
    return v,y,co,B0
def report(g,row,values):
    v,y,co,B0=values
    print(g.q,*row,format(float(v),'.9f'),float(y),float(co),*[float(n) for n in B0],float(g.tail),flush=True)
def check(g,a,audit,row):
    vals=constants(g,a,row)
    report(g,row,vals)
    t,T,c,alpha,kappa,h,m=params(row)
    st=verify(audit,g.q,t,T,c,h,*vals,g.tail,m)
    print('accepted',dict(st),audit.calls,audit.n,flush=True)
    return st
