"""Exact and fixed-point preparatory steps for the scalar face test."""
from fractions import Fraction as Q
from pathlib import Path
from math import isqrt,comb
from functools import lru_cache
import io,lzma,struct,sys,time
from . import nodes
from .nodes import coefficients,imag,transform
nodes.NODES[12]=(0,2,9,19,32,47,64,81,96,109,119,126,128)
CO=coefficients(5)
M=len(CO)
IM={i:M+j for j,i in enumerate(i for i,a in enumerate(CO) if imag(a))}
N=M+len(IM)
assert M==37 and N==55
BITS=200;S=1<<BITS
CP=46;W=1<<CP
QZ=54;B=1<<QZ
def array(f,letter,n):
    return struct.unpack('<'+letter*n,f.read(struct.calcsize('<'+letter)*n))
def put(f,vec):
    f.write(struct.pack('<'+'q'*len(vec),*vec))
def getfile(p):
    f=io.BytesIO(lzma.decompress(Path(p).read_bytes()))
    n,r=array(f,'i',2);assert n==N and 2<=r<=400
    h=array(f,'i',r);m=array(f,'i',r-1)
    assert h[0]==0 and h[-1]==80000000 and all(b>a for a,b in zip(h,h[1:]))
    assert all(0<v<=64 for v in m)
    return f,h,m
def readrow(f):
    return array(f,'q',N)
def static(f,r,dest):
    out=bytearray()
    for k in range(r*2*N):
        row=array(f,'q',2*N)
        cap=sum(map(abs,row));assert 0<cap<=9000<<40
        out.extend(struct.pack('<'+'q'*(2*N),*row))
    dest.write(out)
def interval_norm(a,b):
    return isqrt(a*a+b*b)+1 if b else abs(a)
def complex_values(values,slot0=None):
    return [(x,values[IM[j]] if j in IM else 0) for j,x in enumerate(values[:M])] if slot0 is None else [(slot0,0)]+[(values[j],values[IM[j]] if j in IM else 0) for j in range(1,M)]
def packed(pairs):
    return [a[0] for a in pairs]+[pairs[j][1] for j in IM]
def cube(x):
    return [a*b for a,b in zip((1,3,3,1),((128-x)**3,(128-x)**2*x,(128-x)*x*x,x**3))]
def minuslog(h):
    u=S*h//(2*S-h);w=u*u//S
    v=0
    for i in range(240,-1,-1):
        v=S//(2*i+1)+w*v//S
    return 2*u*v//S
def expc(r,t):
    # Both components are at most 50 in modulus, r <= 2.
    assert -50*S<=r<=2*S and abs(t)<=50*S
    x=r//512;y=t//512
    a,b=S,0
    for i in range(42,0,-1):
        a,b=S+(x*a-y*b)//(i*S),(x*b+y*a)//(i*S)
    for _ in range(9):
        a,b=(a*a-b*b)//S,2*a*b//S
    return a,b
def values(h,v):
    x=minuslog(h)
    z=x*S//h if h else S
    s=v[0];zs=z*s>>BITS
    a=complex_values(v,S)
    c=[];f=[]
    for r,i in a:
        u,w=expc(-x*r>>BITS,-x*i>>BITS)
        c.append((u,w))
        f.append(((S-u)*S//h,-w*S//h) if h else (r,i))
    a=packed(a);fc=packed(f);c=packed(c)
    return fc+[zs*j>>BITS for j in a]+[z*j>>BITS for j in a]+[z*j>>BITS for j in c]+[zs]+c
@lru_cache(None)
def lin():
    T=transform(12)
    return [[round(c*(1<<120)) for c in row] for row in T]
def evaluate(h0,h1,m,i,c):
    # h0,h1 in 1e-8 units
    a=h0*m+i*(h1-h0);den=100000000*m
    hs=[((128*a+v*(h1-h0))*S)//(den*128) for v in nodes.NODES[12]]
    assert all(not v or v>=S>>40 for v in hs)
    # Analytic bounds on complex disks of radius ten in the local variable
    top=a+11*(h1-h0)
    assert 10*top<=9*den
    x0=minuslog(hs[0])
    dx=11*(h1-h0)*S//(den-top)+1
    V=[complex_values(row) for row in c]
    for j in range(M):
        r,s=V[0][j]
        rad=0
        for k in range(1,4):
            u,v=(sum((-1)**(k-t)*comb(k,t)*V[t][j][w] for t in range(k+1)) for w in range(2))
            rad+=comb(3,k)*11**k*interval_norm(u,v)
        bound=interval_norm(r,s)+rad
        if j==0:
            assert bound<=2*W
        else:
            assert bound<=16*W
            assert -x0*r+x0*rad+dx*bound<=W*S//2
    vs=[]
    for u,h in zip(nodes.NODES[12],hs):
        b=cube(u)
        v=[sum(xx*yy for xx,yy in zip(b,z))<<(BITS-CP-21) for z in zip(*c)]
        vs.append(values(h,v))
    # coefficient order f, g, dg/ds, df/da, dg/da, C
    shift=120+BITS-QZ
    vals=list(zip(*vs))
    out=[[ (sum(map(int.__mul__,row,col))+(1<<(shift-1)))>>shift for col in vals] for row in lin()]
    assert all(abs(k)<64*B for row in out for k in row)
    return out,hs
def errors(hs,u,d):
    x=minuslog(hs[-1])+1
    z=(x*S//hs[-1]+1) if hs[-1] else S
    # Scalar errors in units 2^-54
    x=(x>>(BITS-QZ))+2; z=(z>>(BITS-QZ))+2
    assert x<2*B and z<3*B
    v=[max(a,b) for a,b in zip(*d)]
    cm=complex_values(v,0);delta=[interval_norm(a,b) for a,b in cm]
    cf=[complex_values(row[-N:]) for row in u]
    bound=[max(interval_norm(*entry) for entry in col)+4 for col in zip(*cf)]
    ec=[];eg=[];ef=[]
    for a,cc in zip(delta,bound):
        t=expc(x*a<<(BITS-CP-QZ),0)[0]+(1<<60)
        ec.append(cc*(t-S)//S+1 if a else 0)
        eg.append(z*v[0]*a//(W*W)+1 if a else 0)
        ef.append((z*x*a*a*cc*t)//(2*W*W*B*B*S)+1 if a else 0)
    return [v+[v[i] for i in IM] for v in [ef,eg]],ec
def readcells(f,m,h,out,consumer=None):
    tic=time.time()
    last=None
    for k,(h0,h1,n) in enumerate(zip(h,h[1:],m)):
        for j in range(n):
            c=[readrow(f) for _ in range(4)]
            d=[readrow(f) for _ in range(2)]
            assert all(abs(v)<=12*W for r in c for v in r)
            assert all(0<v<W//2 for r in d for v in r)
            assert all(50*(3*c[l][0]-(3-l)*d[0][0]-l*d[1][0])>3*41*W for l in range(4))
            if last is None:
                a0=[]
                for e in CO:
                    # a_i(0) from quadratic response at uniform, n_i/n_0
                    v=2*(1-sum((Q(x,24)**2-Q(y*4,25)**2) for x,y in e))
                    w=-4*sum(Q(x,24)*Q(y*4,25) for x,y in e)
                    a0.append((v,w))
                for z,b,r in zip(packed(a0),c[0],d[0]):assert abs(z*W-b)<r
            else:assert last==(c[0],d[0])
            last=c[-1],d[-1]
            u,hs=evaluate(h0,h1,n,j,c)
            e,ec=errors(hs,u,d)
            # append control blocks for C++ verification
            for row in (*u,*d,*e):put(out,row)
            if consumer:consumer(k,j,h0,h1,n,c,d,u,hs,e,ec)
        if k%25==0:print(k,'cells',sum(m[:k+1]),'elapsed',round(time.time()-tic,2),flush=True)
    assert not f.read(1)
def checks(path,output,consumer=None):
    f,h,m=getfile(path)
    with open(output,'wb') as out:
        nodes.ii(out,len(h),*m)
        static(f,len(h),out)
        readcells(f,m,h,out,consumer)
    print('done',len(h),sum(m),flush=True)
