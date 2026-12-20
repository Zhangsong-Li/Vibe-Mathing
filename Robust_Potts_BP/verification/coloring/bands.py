"""Continuous degree and characteristic-function bounds on each band."""
from .character import *
def slope(e):
    v=2*(1-sum((Q(x,24)**2-Q(y*4,25)**2) for x,y in e))
    w=-4*sum(Q(x,24)*Q(y*4,25) for x,y in e)
    return (v,w)
def interpolate(a,b,t):
    u,v=t.numerator,t.denominator
    return [((v-u)*r+u*s)//v for r,s in zip(a,b)]
def discrepancy(a,b):
    return [interval_norm(r,s)+8 for r,s in complex_values([i-j for i,j in zip(a,b)])]
def near(data):
    h=data[-1][1]
    assert h<=Q(1,20)
    E=[0]*M
    y=[round(u*B) for u in packed([slope(e) for e in CO])]
    for a,b,c,d,u,e,ec in data:
        assert all(r>=0 for v in c for r in v[:M])
        width=[max(r,s) for r,s in zip(*d)]
        delta=[interval_norm(x,y0)<<(QZ-CP) for x,y0 in complex_values(width,0)]
        for row in u:
            E=[max(p0,del0+3*rad) for p0,del0,rad in zip(E,discrepancy(row[:N],y),delta)]
        if a>=Q(1,10000):
            for k in range(4):
                z=a+(b-a)*Q(k,3)
                assert Q(3*c[k][0]-(3-k)*d[0][0]-k*d[1][0],3*W) >=1-Q(9,10)*z
        else:
            assert b<=Q(1,5000)
            assert max(r[1] for r in u)+4+3*delta[1] <= (Q(3,4)+Q(1,40000))*B
    c0=[B]*M+[0]*len(IM)
    c1=[v-round(h*w) for v,w in zip(c0,y)]
    eps=[int(h*r)+3 for r in E]
    return ((B,c0,[0]*M),(int((1-Q(9,10)*h)*B),c1,eps))
def box(data):
    l=data[0][0];h=data[-1][1]
    if l==0:return near(data)
    C=data[0][4][0][-N:];D=data[-1][4][-1][-N:]
    lt=(data[0][2][0][0]-data[0][3][0][0])<<(QZ-CP)
    rt=(data[-1][2][-1][0]-data[-1][3][-1][0])<<(QZ-CP)
    E=[0]*M
    S=0
    for a,b,c,d,u,e,ec in data:
        for k,row in enumerate(u):
            t=(a-l+(b-a)*Q(k,12))/(h-l)
            chord=interpolate(C,D,t)
            E=[max(r,x+y) for r,x,y in zip(E,discrepancy(row[-N:],chord),ec)]
        for k in range(4):
            t=(a-l+(b-a)*Q(k,3))/(h-l)
            y=Q(3*c[k][0]-(3-k)*d[0][0]-k*d[1][0],3*W)
            S=max(S,int((1-t)*lt+t*rt-B*y)+1)
    return ((lt-S,C,E),(rt-S,D,E))
