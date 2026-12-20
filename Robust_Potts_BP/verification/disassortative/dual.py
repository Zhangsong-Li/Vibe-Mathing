"""Weights and exact changes of basis for the field comparisons."""
from coloring.weights import line, correct
from coloring.character import (CO, IM, M, N, nodes, put, B)
from fractions import Fraction as Q
from math import isqrt
from .tube import limits
from .charts import R2, Y2, ycount, trih, standard
T=1<<52
def scale(a,b):
    assert 0<a<=b
    v=(a/b)**7
    return isqrt(isqrt(isqrt((v.numerator<<416)//v.denominator)))
def smin(r):
    log,a,b=standard(R2[r])
    return Q(1,2**b) if log else a
def sizes(spec,angular=Y2):
    J,l,h=spec
    assert not l or angular==Y2
    return len(R2),len(angular)-1,J,ycount(J) if l else len(angular)-1
def ratio(spec,Y,R,ny,angular=Y2):
    J,l,h=spec
    k=Q(1,2**angular[Y+1])
    k0=Q(1,2**angular[min(Y+1,ny)])
    a=smin(R)
    if R<J:u=a+l*(1-a)
    elif l:u=l
    else:u=smin(R-1)
    return scale(a+k,u+k0),scale(a,u)
def upper_modulus(a,b):
    x=(a*a+b*b)*(1<<160)
    i=isqrt(x.numerator//x.denominator)
    return Q(i+(x!=i*i),1<<80)
def sharp_line(c,t):
    z=line(c,t)
    for j,i in IM.items():
        z[2*N+j]=-upper_modulus(c[j],c[i])*t[2][j]/B
    return z
def weights(spec,ix,data,rows,out,extra=13,selected=False,sharp=True,angular=Y2):
    nr,ny,J,ng=sizes(spec,angular)
    start=rows[0][0] if selected else 0
    j,l,h=spec
    nodes.ii(out,nr,ny,J,ng,len(rows),int(not l),extra,int(start==0))
    for i in range(J):put(out,[round(T*v) for v in trih(i,l,h)[1]])
    put(out,[round(T*(1-t)**2) for t in (l,h)])
    for y in range(ny):
        for r in range(nr):
            put(out,ratio(spec,y,r,ng,angular))
    for a,b,z in rows:
        assert a<b<=len(data) and (a==start or selected)
        assert len(z)==N and all(not u or i in ix for i,u in enumerate(z))
        c=[Q(u,1<<40) for u in z]
        if a==0:correct(c)
        put(out,[round(v*(1<<48)) for v in c])
        for t in limits(data[a:b]):
            put(out,[round(T*Q(t[0],B))])
            vals=sharp_line(c,t) if sharp else line(c,t)
            assert len(vals)==2*N+M and sum(map(abs,vals))<=128
            put(out,[round(v*(1<<48)) for v in vals[N:]])
        start=b
    assert selected or start==len(data)
