"""Decode a certificate, check its endpoints and form exact inputs for the face comparisons."""
from fractions import Fraction as Q
from pathlib import Path
from math import isqrt
import lzma,io
from coloring.character import (array, put, packed, complex_values, interval_norm, evaluate, errors,
                                  CO, IM, M, N, QZ, CP, B, W, nodes)
from coloring.bands import slope, discrepancy, box

def head(f):
    j,lo,hi,den,mask,r=array(f,'i',6)
    assert 1<=j<=32 and 0<=lo<hi<=den and 0<den<=(1<<30) and 1<=mask<32 and 2<=r<=400
    l=Q(lo,den);h=Q(hi,den)
    assert (den&(den-1))==0
    ix=list(range(4));b=4
    for k,count in enumerate([5,7,7,7,7]):
        if mask>>k&1:ix.extend(range(b,b+count))
        b+=count
    ix+= [IM[x] for x in ix if x in IM]
    knots=array(f,'i',r);parts=array(f,'i',r-1)
    assert knots[0]==0 and knots[-1]<=83500000
    assert all(y>x for x,y in zip(knots,knots[1:])) and all(0<n<=64 for n in parts)
    return (j,l,h),ix,knots,parts

def unpack(x,ix):
    result=[0]*N
    for i,z in zip(ix,x):result[i]=z
    return result

def extract(f,ix,h,m,face,store=False):
    parts=[]
    n=len(ix)
    nodes.ii(face,len(h),*m)
    nodes.ii(face,n,*ix)
    for k in range(len(h)):
        for i in range(2*n):
            row=array(f,'q',2*n)
            assert 0<sum(abs(w) for w in row)<=9000<<40
            put(face,unpack(row[:n],ix)+unpack(row[n:],ix))
    last=None
    for k,(h0,h1,v) in enumerate(zip(h,h[1:],m)):
        for j in range(v):
            c=[unpack(array(f,'q',n),ix) for _ in range(4)]
            d=[unpack(array(f,'q',n),ix) for _ in range(2)]
            assert all(abs(z)<=12*W for r in c for z in r)
            assert all(0<r[i]<W for r in d for i in ix)
            assert all(2*(3*c[r][0]-(3-r)*d[0][0]-r*d[1][0])>3*W for r in range(4))
            if last is None:
                start=packed([slope(e) for e in CO])
                assert all(abs(start[i]*W-c[0][i])<d[0][i] for i in ix)
            else:assert last==(c[0],d[0])
            last=(c[-1],d[-1])
            u,hs=evaluate(h0,h1,v,j,c)
            e,ec=errors(hs,u,d)
            for row in (*u,*d,*e):put(face,row)
            a=Q(h0*v+j*(h1-h0),v*100000000)
            b=Q(h0*v+(j+1)*(h1-h0),v*100000000)
            parts.append((a,b,c,d,u,e,ec))
    assert not f.read(1)
    y=Q(h[-1],100000000)
    s=Q(last[0][0],W);w=Q(last[1][0],W)
    assert s+w<Q(2,3) or max(s-w,Q(2,3))>Q(401,100)*(1-y)
    return parts

def limits(data):
    if data[0][0]!=0:return box(data)
    h=data[-1][1]
    assert h<=Q(1,1000)
    E=[0]*M
    y=[round(u*B) for u in packed([slope(e) for e in CO])]
    for a,b,c,d,u,e,ec in data:
        assert all(r>=0 for v in c for r in v[:M])
        width=[max(r,s) for r,s in zip(*d)]
        delta=[interval_norm(x,y0)<<(QZ-CP) for x,y0 in complex_values(width,0)]
        for row in u:
            E=[max(e0,w+3*t) for e0,w,t in zip(E,discrepancy(row[:N],y),delta)]
    c0=[B]*M+[0]*len(IM)
    c1=[v-round(h*w) for v,w in zip(c0,y)]
    eps=[int(h*r)+3 for r in E]
    return ((B,c0,[0]*M),(int((1-Q(9,10)*h)*B),c1,eps))
def read(path,facefile):
    f=io.BytesIO(lzma.decompress(Path(path).read_bytes()))
    spec,ix,h,m=head(f)
    with open(facefile,'wb') as face:
        data=extract(f,ix,h,m,face)
    return spec,ix,h,m,data
