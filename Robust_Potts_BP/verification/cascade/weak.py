from pathlib import Path
from fractions import Fraction as F
from collections import Counter
from cascade.link import curve,Q
from poisson.compare import Program,ceil,expcheck,jensen
from poisson.coefficients import combo
from poisson.pair import cover

def initial():
    return cover(5,F(1,32),F(13,100),F(0),F(1),[F(1),F(4,5),F(2,3),F(1,2)])

def small(one):
    pts=[1000,1005,1010,1020,1035,1050,1080,1120,1180,1250,1350,1450,1500]
    rows=[]
    for l,g in [(12,20),(20,50)]:
        u=curve(one,5,F(l,1000),F(g,1000),pts,True)
        rows.append([int(1000*x[2]) for x in u])
    B=F(12,1000)
    rec=(3000000,6000000)
    p=[]
    for i in pts[:-1]:
        t=60000 if i<1080 else 100000
        for j in range(176 if i==1000 else 25):
            v,g,G=one.bounds(5,*rec)
            S=int(Q*F(i,1000)*v*(1-4*F(t,Q))/(1+B*G/4))
            w=one.bounds(5,t,S)
            if w[0]<=v:break
            rec=t,S
        p.append(int(one.bounds(5,*rec)[0]*1000))
    rows.append(p)
    bounds=[207,221,237,265,302,335,388,450,524,593,670,729]
    assert all(all(v>=r for v,r in zip(row,bounds,strict=True)) for row in rows)
    for l,L,h in [(207,250,-4),(250,320,-10),(320,375,-20)]:
        assert F(l,1000)+F(h,100)*(1-F(l,1000))>=F(1,6)
        cover(5,F(l,1000),F(L,1000),F(0),F(1,20),[F(j,20) for j in (2,3,4,5,6,8,10,12,15,17,19,20)],F(h,100))
    c=combo(5,10,10,8,F(1,10))
    return verify(5,[(F(i,1000),F(v,1000)) for i,v in zip(pts[:-1],bounds,strict=True)],c)

def verify(B0,curve,cost,K=8):
    q=5;B=F(B0,100);T=5*B/(4+B)
    c,hp,hm,dp,dm,dd=cost
    state=Counter()
    v=curve[0][1];u=1/v-1
    G=F(1,6)
    audit=Program(Path(__file__).resolve().parents[1]/'poisson'/'reference')
    def visit(a,b,l,H,n):
        state['n']+=1
        # x in [0,T]
        S=(l*hm+H*hp)/(hp+hm)
        t=min(T,b/G)
        X=(a*dm+b*dp)/(dp+dm)
        if (H-l)*hp*hm/(hp+hm)+(b-a)*H*dp*dm/(dp+dm)<F(11,100)+(l-v)*F(1,2):
            x=max(200000,int(X*Q));s=int(S*Q)
            y=F(x,Q);A=F(s,Q)
            assert 0<y<=T
            cost=H*u*c*t*t+H*dd*t*t*(1-G)**2
            cost+=max((A-l)*hm,(H-A)*hp)+A*max((b-y)*dp,(y-a)*dm)
            cost+=180*(H*t**(K-1)/(1-t)+A*y**(K-1)/(1-y))
            if cost<1:
                e=audit.check(q,x,ceil(B*Q),s)
                cm=min(F(3,2),H/v,*(max(z,H/u1) for z,u1 in curve[1:]))*F(e)*jensen(q,B)
                if expcheck(cost,cm):
                    state['ok']+=1;return
                if n>=26:raise ArithmeticError(('gap',*map(float,(a,b,l,H,y,t,v,cost,cm))))
        if n>=30:raise ArithmeticError(('depth',a,b,l,H))
        if H*(b-a)*dp*dm/(dp+dm)>(H-l)*hp*hm/(hp+hm):
            m=(a+b)/2;visit(a,m,l,H,n+1);visit(m,b,l,H,n+1)
        else:
            w=(l+H)/2;visit(a,b,l,w,n+1);visit(a,b,w,H,n+1)
    try:visit(F(0),T,v,F(3,2),0)
    finally:
        audit.close()
    state.update(trials=audit.n)
    return state
