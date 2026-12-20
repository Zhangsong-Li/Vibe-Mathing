"""Rational matrix inequalities, with a cancellation at the first endpoint."""
from .bands import *
from .field_nodes import cm,product2,div,comp
def critical_slope(w):
    z=list(map(cm,w))
    d=[product2(a,comp(a)) for a in z]
    s=tuple(sum(col)*Q(3,2) for col in zip(*d))
    a=tuple(sum(col) for col in zip(*(product2(b,comp(c)) for b,c in zip(d,z))))
    return div(a,s)
def line(c,t):
    s,C,eps=t
    a=[];u=[]
    for j,((x,y),(z,w)) in enumerate(zip(complex_values(c),complex_values(C))):
        a.append((-(x*z+y*w)/B,(x*w-y*z)/B))
        u.append(-(abs(x)+abs(y))*eps[j]/B)
    return [v*s/B for v in c]+packed(a)+u
def correct(vec):
    sl=packed([critical_slope(t) for t in CO])
    assert sl[0]==Q(1,3)
    vec[0]=-3*sum(v*y for v,y in zip(vec[1:],sl[1:]))
def export(filename,rows,data):
    with open(filename,'wb') as out:
        nodes.ii(out,3*len(rows))
        start=0
        for i,j,v in rows:
            assert start==i<j
            c=[Q(z,1<<40) for z in v]
            if start==0:correct(c)
            for w in [c+[0]*(N+M)]+[line(c,t) for t in box(data[i:j])]:
                assert len(w)==2*N+M
                assert sum(map(abs,w))<=128
                put(out,[round(t*(1<<48)) for t in w])
            start=j
        assert start==len(data)
def loadrows(path):
    info=[]
    for line0 in Path(path).read_text().splitlines():
        i,j,*v=map(int,line0.split())
        assert len(v)==N
        info.append((i,j,v))
    return info
