"""Two intensities, with optional tests at priors with one small coordinate."""
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import subprocess
import numpy as np
from cascade.trace import lower,counts,signal,lift,RAW
from poisson.coefficients import pp
from poisson.compare import ceil,expcheck
from collections import Counter
from itertools import product

M=10**8
D=10000
class Machine:
    def __init__(self,name):
        self.p=subprocess.Popen([str(Path(__file__).resolve().parent/name)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        self.n=self.calls=0
    def read(self,x):
        self.p.stdin.write(' '.join(map(str,x))+'\n')
        self.p.stdin.flush()
        self.calls+=1
        z=self.p.stdout.readline().split()
        assert z
        return z
    @lru_cache(20000)
    def radial(self,b,B,prior,axes):
        assert 0<b<=B<1 and len(prior)==4 and len(axes)>0
        c=b/B
        x=self.read([*prior,c.numerator,c.denominator,len(axes),*axes])
        assert len(x)==len(axes) and all(0<int(i)<2*M for i in x)
        return tuple(F(int(i),M) for i in x)
    @lru_cache(30000)
    def grid(self,m,k,B,s,Y,u,v):
        assert (s*M).denominator==(B*M).denominator==1
        assert all(type(j)==int for j in (m,k,u,v)) and 0<Y<1 and Y.denominator<=M
        val,p,err,z=self.read([m,k,int(B*M),int(s*M),Y.numerator,Y.denominator,u,v])
        assert int(p)>0 and int(val)>0
        self.n+=int(p)
        return F(int(val),M)
    def close(self):
        self.p.stdin.close()
        assert self.p.wait()==0
        self.p.stdout.close()

@lru_cache(40)
def radial(n,j):
    x=F(j,1000)
    assert 100<=j<=980 and 20<=n<=64
    w=lower(x,n-2)
    a=[0]+[(v*i*(n-i)*RAW/(n*(n-1))).__floor__() for i,v in enumerate(w,1)]+[0]
    assert max(map(abs,a))<=40*RAW
    return np.array(a,dtype=np.int64)[counts(5,n)].sum(1)
def assemble(k,n,Y,C,Z,axes):
    assert 10<=k<=25 and k<=n<=64 and 0<Y<1 and Y.denominator<=100000
    v,d=signal(5,k)
    assert d<=2400 and len(C)==len(v)-1 and C.shape==(len(Z),2)
    assert C.dtype==Z.dtype==np.int64 and Z.ndim==1
    assert 0<=C.min() and C.max()<=4*10**12 and (C%10**6==0).all()
    assert 0<=Z.min() and Z.max()<=200*10**7
    B,H=np.r_[np.zeros((1,2),dtype=np.int64),C//10**6].T
    N=v*RAW//d+H*D*(d-v)//d
    # Two rates are U=N-V and V.
    h,l=(1-Y).as_integer_ratio()
    assert 0<h<=l<=100000
    V=np.array([int(x)*D*int(a)*l//(h*d) for x,a in zip(B,d-v)],dtype=np.int64)
    E=np.r_[0,Z]*1000*(d-v)//d
    L=lift(5,k,n,np.stack([N-V,V,E],axis=1))
    vn,dn=signal(5,n)
    out=np.column_stack([L,vn*RAW//dn,*[radial(n,x) for x in axes]])
    assert abs(out).max()<=100*RAW
    return out

class Region:
    def __init__(self,base,planes,gap,cur,K):
        assert 1<K<F(11,10) and 0<len(cur)<=40 and 3<=len(planes)<=2048
        a=np.asarray(planes,dtype=np.int64)
        assert a.shape==(len(planes),base.shape[1]-1) and abs(a).max()<=100*D
        assert a[:,2:].min()>=0 and a.shape[1]<=17
        # max over controls of E-hU-kV+iW-sum_j g_j rad_j
        U,V,E,v,*g=base.T
        B=np.array([-U,-V,v,*[-x for x in g]])
        assert abs(B).max()<=100*RAW and abs(E).max()<=100*RAW
        # Full integer calculation at scale 10^14. Avoid signed overflow.
        assert int(np.sum(np.abs(a),axis=1).max())<=5*10**6
        def rhs(weights,target):
            assert len(weights)==len(B) and all(abs(int(u))<=100*D for u in weights)
            assert sum(abs(int(w)) for w in weights)<=5*10**6
            return F(int((weights@B+D*target).max()),D*RAW)+F(1,100000)
        assert len(gap)==len(g)+1 and min(gap)>=0
        for T in (U,V,U+V):assert int(T.max())<=2*RAW
        cert=np.asarray([0,0,*gap],dtype=np.int64)
        y=rhs(cert,-U)
        P=[rhs(w,E) for w in a]
        def price(y,w,v,G):
            c=y+sum(F(int(x),D)*z for x,z in zip(w[3:],G))
            return max(c,c*K)-v*F(int(w[2]),D)
        self.tops=[]
        for r,R,v,G in cur:
            assert len(G)==len(g) and 0<v<1 and 1<=r<R<=F(3,2)
            assert price(y,cert,v,G)<0,('nonnegative',float(price(y,cert,v,G)))
            def val(w,z):
                p=price(z,w,v,G)
                return (max(p*r,p*R),R*p+max(0,(-1/R-p)*(R-r)))
            self.tops.append([val(w,z) for w,z in zip(a,P)])
        self.cur=cur
        self.h=[(F(int(x),D),F(int(y),D)) for x,y in a[:,:2]]
        self.w=a[:,:2].astype(float)/D
        self.t=np.array(self.tops,dtype=float)
        self.r=np.array([r for r,R,v,G in cur],float)
        self.R=np.array([R for r,R,v,G in cur],float)
        self.v=np.array([v for r,R,v,G in cur],float)
        self.maximum=K*F(int((U+V).max()),RAW)+F(1,100000)
        assert self.maximum<=F(119,100)
    def domain(self,u,U,v,V):
        # Reject boxes outside the support and collect surviving signal rows.
        f=self.w@np.array([(u+U)/2.,(v+V)/2.])+np.abs(self.w)@np.array([(U-u)/2.,(V-v)/2.])
        z=self.t[:,:,0]+f[None]/M
        j=z.argmin(1)
        out=[]
        for i,(r,R,a,G) in enumerate(self.cur):
            if U+V<M*r*a or u+v>M*R*self.maximum:continue
            l=j[i]
            if z[i,l]<1.e-6:
                h,k=self.h[l]
                if M*self.tops[i][l][0]+max(h*u,h*U)+max(k*v,k*V)<0:continue
            out.append(i)
        return out

def interp(x,z,c,h):
    w=z-x
    A=(c-h)**2*F(w*w,8*M*M)
    if x:A=min(A,max(F(0),c-h)*F(z*w*w,8*M*x*x))
    return A

def check(base,planes,gap,cur,b,B,Y,s,e0,grid,m,layers,depth=26,verbose=False):
    assert 0<b<B<1 and 0<Y<1 and 0<s<1 and 0<=e0<F(1,10)
    A=Region(base,planes,gap,cur,(B/b)**2)
    T=5*B/(4+B)
    J0=1+s/(5-s)*(1-b/B)
    C=((5-T)/T)**2
    G=((5-T*Y)/(T*Y))**2
    st=Counter()
    @lru_cache(None)
    def value(u,v):return grid.grid(m,layers,B,s,Y,u,v)
    @lru_cache(65536)
    def per(x,X,y,z):
        h,k=A.h[z]
        a=C if y==0 else G
        j=(h if y==0 else k)+2*e0
        return interp(x,X,a,j)
    # The following floating scores only choose which exact inequalities to test.
    def guess(x,X,c,j):
        w=(X-x)/M
        d=(float(c)-A.w[:,j]-2*float(e0))
        return np.minimum(.125*w*w*d*d,.125*np.maximum(0.,d)*(X/M)*(w*M/x)**2 if x else 1.e20)
    def visit(u,U,v,V,n):
        st['nodes']+=1
        active=A.domain(u,U,v,V)
        if not active:return
        du=guess(u,U,C,0);dv=guess(v,V,G,1)
        a=du.min();d=dv.min()
        if (a+d<.15+.9*max(0.,(u+v)/M-float(cur[0][2])) and U+V<=240000000) or n>=depth:
            st['trials']+=1
            corners=list(product((u,U),(v,V)))
            X=np.array(corners,float)/M
            vals=[value(*c) for c in corners]
            f=np.log(np.array(vals,float)*float(J0))[:,None]+X@(A.w.T+2*float(e0))
            z=f.max(0)+du+dv
            p=A.t[active,:,1]+z[None,:]+np.log(A.R[active,None])
            ix=p.argmin(1)
            def passes():
                for i0 in np.argsort(-p.min(1)):
                    i=active[i0];j=ix[i0]
                    h,k=A.h[j]
                    R=cur[i][1]
                    t=A.tops[i][j][1]+per(u,U,0,j)+per(v,V,1,j)
                    for (x,y),val in zip(corners,vals):
                        r=t+((h+2*e0)*x+(k+2*e0)*y)/M
                        cc=R*J0*val
                        if r<0:
                            if not cc<1-r+r*r/2-r**3/6:return False
                        elif not expcheck(r,cc):return False
                return True
            if p.min(1).max()<.00001 and passes():
                st['ok']+=1;st['maxdepth']=max(st['maxdepth'],n)
                return
            if n>=depth:
                i=np.argmax(p.min(1))
                raise ArithmeticError((u,U,v,V,float(cur[active[i]][0]),float(p.min(1).max()),float(vals[0]),A.h[ix[i]],float(e0),st,grid.calls))
            j=ix[np.argmax(p.min(1))]
            a=du[j];d=dv[j]
        if a>d or V-v<2:
            w=(u+U)//2;assert u<w<U
            visit(u,w,v,V,n+1);visit(w,U,v,V,n+1)
        else:
            w=(v+V)//2;assert v<w<V
            visit(u,U,v,w,n+1);visit(u,U,w,V,n+1)
    try:visit(0,ceil(M*F(3,2)*A.maximum),0,ceil(M*F(3,2)*A.maximum),0)
    finally:
        if verbose:print('stats',st,'calls',grid.calls,grid.n,flush=True)
    return st
