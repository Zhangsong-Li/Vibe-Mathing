"""Data for angular and radial Bernstein rules."""
from pathlib import Path
from fractions import Fraction as Q
from functools import cache
from itertools import chain
from math import floor, log2, isqrt
import sys,struct
from coloring import nodes as nd
from coloring.field_nodes import termdata,cm,product2,div,comp,add
from coloring.weights import critical_slope
from coloring.character import CO,IM
NODE=(0,6,23,51,89,137,193,256,325,398,474,550,626,699,768,831,887,935,973,1001,1018,1024)
D=len(NODE)-1
SIZE=D+1
Y=(0,1,2,4,6,8)+tuple(range(11,177,3)) # ends at 176
R=tuple(range(32))+tuple(range(32,176,3)) # j=0-> [1/2,1], j=1-> [1/4,1/2]; j>=32: log form [j,j+3]
F=1<<114
@cache
def transform(z=NODE):
    T=nd.lagrange(z,0,1024)
    a=max(sum(map(abs,row)) for row in T)
    b=c=0
    for l,h in zip(z,z[1:]):
        b=max(b,*(sum(map(abs,row)) for row in nd.lagrange(z,l,h)))
        c=max(c,*(abs(v)/1024**len(z) for v in nd.polynomial(l,h,z)))
    print('rule',len(z)-1,'norm',float(a),'Lebesgue',float(b),'product',float(c),flush=True)
    assert a<=1<<21 and b<=Q(31,10)
    return T
def log2const():
    u=sum(Q(2,(2*i+1)*3**(2*i+1)) for i in range(60))
    return round(F*u)
def curv(w):
    z=list(map(cm,w))
    d=[product2(a,comp(a)) for a in z]
    n=tuple(sum(col)*Q(3,2) for col in zip(*d))
    # 2nd Taylor coefficient L_i(1+t l)[l]
    v=[]
    for a,m,u in zip(z,map(comp,z),d):
        b=product2(m,m)
        c=(9*b[0]+9-3*a[0],9*b[1]-3*a[1])
        v.append(product2(u,c))
    return div(tuple(sum(col)*Q(9,2) for col in zip(*v)),n)
def puthead(out,field=False):
    nd.ii(out,SIZE,int(field))
    nd.wide(out,log2const())
    for row in transform():
        nd.wide(out,*(round((1<<79)*v) for v in row))
    for i,w in enumerate(CO):
        nd.ii(out,IM.get(i,-1),*(v for c in w for v in c))
        n=tuple(sum(col)*Q(3,2) for col in zip(*(product2(a,comp(a)) for a in map(cm,w))))
        t=critical_slope(w);u=curv(w)
        nd.wide(out,*(round(F*z) for z in (*n,*[3*v for v in t],*[v/108 for v in u])))
        if field:
            a,_=termdata(w)
            nd.wide(out,*(v<<12 for v in a))
def interval(i):
    assert i<32
    return Q(1,2**(i+1)),Q(1,2**i)
def angular(l,r):
    return [Q(l)+Q(w,1024)*(r-l) for w in NODE]
def standard(i):
    if i<32:return (0,*interval(i))
    return (1,i,i+3)
def trih(it,l,h):
    a,b=interval(it)
    lo=a+l*(1-a);hi=b+h*(1-b)
    return (0,lo,hi),((a+h*(1-a)-lo)/(hi-lo),(b+l*(1-b)-lo)/(hi-lo))
def tay(l,h,J):
    return (0,l,h+(1-h)*Q(1,2**J))
def radial(sect):
    log,a,b=sect
    zs=angular(a,b)
    return [(1,u,0) if log else (0,u,0) for u in zs]
def data(path,plus,R0,Y0,field=False):
    assert sys.byteorder=='little'
    with open(path,'wb') as g:
        puthead(g,field)
        nd.ii(g,int(not plus),len(R0),len(Y0)-1)
        for a0,b0 in zip(Y0,Y0[1:]):
            for x in angular(a0,b0):
                assert (x*F).denominator==1
                nd.wide(g,int(x*F))
        for sec in R0:
            nd.ii(g,sec[0])
            for i,t,e in radial(sec):
                assert (t*F).denominator==1
                nd.wide(g,int(t*F))
def filled(prefix,name,l,h,J,field=False):
    specs=[trih(i,l,h)[0] for i in range(J)]
    if l:specs.append(tay(l,h,J))
    data(prefix+name+'.in',False,specs,Y,field)

R2=tuple(range(32))+tuple(range(32,500,3))
Y2=tuple(Y)+tuple(range(179,273,3))
Y3=tuple(range(272,459,3))
def ycount(J):
    return min(i for i,v in enumerate(Y2) if v>=J+52)
def settings(spec,out):
    j,l,h=spec
    nd.ii(out,len(R),len(Y)-1,j,int(not l),0)
    for i in range(j):
        out.write(struct.pack('<qq',*(round((1<<52)*v) for v in trih(i,l,h)[1])))
