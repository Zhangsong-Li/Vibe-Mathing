"""Field-grid data, with exact constants for the Hessian formulas."""
from .nodes import *
from math import isqrt
def cm(z):return Q(z[0],24),Q(4*z[1],25)
def product2(z,w):return (z[0]*w[0]-z[1]*w[1],z[0]*w[1]+z[1]*w[0])
def add(z,w):return z[0]+w[0],z[1]+w[1]
def div(z,w):
    u=product2(z,(w[0],-w[1]))
    t=w[0]**2+w[1]**2
    return u[0]/t,u[1]/t
def comp(z):return 1-z[0],-z[1]
def sq(y):return y[0]**2+y[1]**2
def pairnorm(a,b,n):
    t=sq(a)*sq(b)/sq(n)
    return isqrt((t.numerator<<204)//t.denominator)
def termdata(w):
    z=list(map(cm,w));m=[comp(a) for a in z]
    diag=[product2(b,a) for b,a in zip(m,z)]
    n=tuple(Q(3,2)*sum(t) for t in zip(*diag))
    s=div(tuple(sum(t) for t in zip(*(product2(a,b) for a,b in zip(diag,m)))),n)
    assert all(abs(3*r)<=3 for r in s)
    A=[];cap=0
    for i in range(3):
        for j in range(3):
            c=diag[i] if i==j else tuple(-r for r in product2(z[i],z[j]))
            r,t=div(c,n)
            if i==j:
                u=sum(pairnorm(z[i],z[k],n) for k in range(3) if k!=i)
            else:
                u=-pairnorm(z[i],z[j],n)
                if i<j:cap-=u
            A.extend((round(r*(1<<102)),round(t*(1<<102)),u))
    assert (cap+3)*10<=6*(1<<102)
    return A,[round(r*3*(1<<102)) for r in s]
CUT=[0,1,4,8,12,16,22,30,40,52,64]+list(range(80,1184+1,16))
def transform_rad():
    w=[1]+[i*2 for i in NODES[18][1:]]
    T=lagrange(w,0,256)
    assert max(sum(map(abs,row)) for row in T)<2**18
    for a,b in zip([0]+w,w):
        assert max(sum(map(abs,row)) for row in lagrange(w,a,b))<6
        assert max(map(abs,polynomial(a,b,w)))*10**11<=2*256**19
    return T
def field_nodes(path,cut=CUT):
    assert sys.byteorder=='little'
    a=coefficients(5)
    n=18;z=NODES[n]
    pts=[]
    for v,w in zip(cut,cut[1:]):
        pts.append([Q(v*128+r*(w-v),512) for r in z])
    T=[Q(i+(i==0),256) for i in [2*x for x in z]]
    origin=[(r*t/2,r*(1-t)/2) for r,t in product(T,T)]
    x=set(v for row in pts for v in row)
    allv=x|{i+j for i in x for j in x}|{v for i,j in origin for v in (i,j,i+j)}
    P={v:i for i,v in enumerate(sorted(allv))}
    print('nodes',len(x),'intervals',len(pts),'seeds',len(P),'ctrl',len(pts)**2*19**2,flush=True)
    with open(path,'wb') as f:
        ii(f,n,len(pts)**2,len(P),37,55,5,1)
        for row in transform(n):wide(f,*(round((1<<81)*w) for w in row))
        im=37;slots=[]
        for w in a:
            ii(f,im if imag(w) else -1,*(z0 for pair in w for z0 in pair))
            if imag(w):im+=1
            val,s=termdata(w);slots.append(val)
            wide(f,*s)
        for v in P:wide(f,*seed(v,Q(4,25)))
        for row in transform_rad():wide(f,*(round((1<<81)*w) for w in row))
        for slot in slots:wide(f,*slot)
        for i,xs in enumerate(pts):
            for j,ys in enumerate(pts):
                op=int(i==j==0)
                ii(f,op)
                pp=origin if op else product(xs,ys)
                ii(f,*(P[r] for x,y in pp for r in (x,y,x+y)))
