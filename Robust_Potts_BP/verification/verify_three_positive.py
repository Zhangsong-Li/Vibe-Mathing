"""Control weights, scalar estimates and rational proofs for three colors."""
import verify_features as vf
from fractions import Fraction as F
from math import isqrt, comb
from functools import lru_cache
from pathlib import Path
import json,subprocess,sys
from time import monotonic
SUPPORT=42
P=44
one=F(1)
def require(c,*detail):
    if not c:raise ArithmeticError(*detail)
def cubepos(a,b,c,d):
    # Bernstein over [-1,1] after x = 2r-1
    s=[a-b+c-d,2*b-4*c+6*d,4*c-12*d,8*d]
    z=[sum(s[j]*F(comb(k,j),comb(3,j)) for j in range(k+1)) for k in range(4)]
    def good(z,depth):
        if min(z)>=0:return True
        if depth>=18 or min(z[0],z[-1])<0:return False
        u=[(x+y)/2 for x,y in zip(z,z[1:])]
        v=[(x+y)/2 for x,y in zip(u,u[1:])]
        w=sum(v)/2
        return good([z[0],u[0],v[0],w],depth+1) and good([w,v[1],u[2],z[-1]],depth+1)
    return good(z,0)
def pd(y,z,c,e,d,b):
    # z I + y(c X+e xx/3+d V+s b(H-I)) >= 0.001 I
    D=d+2*min(0,e)
    z=z-F(1,1000)+y*min(0,D)
    x=y*c
    t=y*max(0,D)
    return cubepos(z,z+x-b*y,x+t,t)
def cap(l,g,y0,y1):
    lo=(1-g)*y0;hi=min(one,(1-l)*y1)
    if lo>=1:return None
    cap=F(1)
    if g<=F(3,5):
        z=min(F(k,1000) for i,k in enumerate([690,720,750,770,800,825],1) if g<=F(i,10))
        cap=z if lo>=F(1,15) else max(z,F(836,1000))
    elif lo>=F(1,5):cap=F(84,100)
    if g>F(3,5):
        if lo>=F(3,20):cap=min(cap,F(852 if g<=F(3,4) else 860,1000))
        else:cap=min(cap,F(867,1000))
    if hi<=F(1,5):cap=min(cap,F(821,1000)+F(305,1000)*hi)
    for y,A in [(10,860),(12,810),(14,770),(15,760),(16,745),(17,735),(18,725),(19,715)]:
        if y0>=y:cap=min(cap,F(A,1000))
    if lo:cap=min(cap,1/(3*lo))
    z=min(cap*hi,F(1,3))
    E=cap*cap*(sum(z**k/((k+1)*(k+2)) for k in range(5))+z**5/(42*(1-z)))
    return cap,E
def side(l,g,y0,y1,a):
    def bound(y,i):
        return [(1-g)*y,y/((2+2*g)+2*a*g*g*y),y/(y+8) if y0>=10 else F(0)][i]
    j=max(range(3),key=lambda i:bound((y0+y1)/2,i))
    return bound(y0,j),bound(y1,j)
def scalar(t):
    if not t:return 0
    s=round(abs(t)*(1<<P))
    return max(1,s)*(1 if t>0 else -1)
def controls(l,g,r):
    y0,y1=map(F,r[:2])
    h,c,e,d,b,t,u=[F(i,10**7) for i in r[2]]
    a,K=cap(l,g,y0,y1)
    require(0<=y0<y1<=20 and min(t,u,b)>=0 and abs(h)<1 and a*y1*(1-l)<1,'field',r)
    B=side(l,g,y0,y1,a)
    s0=l/g
    for i,(y,z) in enumerate([(y0,1-h),(y1,1+h)]):
        require(pd(y,z,c,e,d,b),'positive field',r,i)
        k=a*y
        for s,S in [(s0,s0*s0),((1+s0)/2,s0),(1,1)]:
            w=[-a*z-y*K*t-u,(1+s*g-k)*d,(1-k)*c,(1+s*g-k)*e,
               (1-k)*b,(1-k*(1-l))*b,u*B[i],t,
               s*y*b-z,-s*y*c,-S*y*e,-S*y*d,s*y*b]
            yield [scalar(x) for x in w]
def rt(q):
    require(q>0)
    u=1<<88
    s=isqrt((q.numerator*u*u)//q.denominator)
    return F(s,u),F(s+1,u)
@lru_cache(10000)
def deriv(a,b):
    x,X=rt(a);y,Y=rt(b)
    return (1/(X+Y)**2,1/(x+y)**2),(-1/(x*(x+y)**3),-1/(X*(X+Y)**3)),(-1/(y*(x+y)**3),-1/(Y*(X+Y)**3))
def slope(a,b,l):
    L=deriv(a,b)
    K=deriv(1+l*(a-1),1+l*(b-1))
    return [((x-h*v)/(1-l),(X-h*u)/(1-l)) for h,(x,X),(u,v) in zip((1,l,l),L,K)]
def tangents(l,M):
    for i in range(M+1):
        for j in range(i+1):
            count=[i-j+1,j+1,M-i+1]
            s=[3*sum(F(count[k],k+1) for k in range(h,3))/(M+3) for h in range(3)]
            vals=[]
            for h in range(3):
                a=s[h];b=s[(h+1)%3]
                f,r,t=slope(a,b,l)
                for k in range(3):
                    R=F(3*int(h<=k),k+1)-a
                    T=F(3*int((h+1)%3<=k),k+1)-b
                    y=3*(k+1)*(f[0]+r[int(R<0)]*R+t[int(T<0)]*T)
                    vals.append((y.numerator<<SUPPORT)//y.denominator)
            yield vals
def part(data,exe):
    l,g=F(data['l']),F(data['g'])
    n,m=data['n'],data['m']
    require(0<=l<g<=1)
    W=[x for row in data['good'] for x in controls(l,g,row)]
    args=[[g.numerator,g.denominator,n,m,len(W)],*tangents(l,m),*W]
    payload=''.join(' '.join(map(str,row))+'\n' for row in args)
    p=subprocess.run([str(exe)],input=payload,text=True,capture_output=True)
    if p.returncode:
        msg=p.stderr
        if 'control ' in msg:
            j=int(msg.split('control ')[1].split()[0])
            msg+=str(data['good'][j//6])
        raise ArithmeticError(l,g,msg)
    return int(p.stdout.split()[2])


# Power basis over the rationals, low degree first.
def add(*args):
    r=[F(0)]*max(map(len,args))
    for p in args:
        for k,x in enumerate(p):r[k]+=x
    return r
def mul(*args):
    t=[one]
    for p in args:
        w=[F(0)]*(len(p)+len(t)-1)
        for i,x in enumerate(p):
            for j,y in enumerate(t):
                w[i+j]+=x*y
        t=w
    return t
def positive(p,b):
    """Prove nonnegativity on [0,b] by Bernstein coefficients."""
    a=[x*b**i for i,x in enumerate(p)]
    n=len(a)-1
    y=[sum(a[j]*F(comb(i,j),comb(n,j)) for j in range(i+1)) for i in range(n+1)]
    def ok(w,k):
        if min(w)>=0:return True
        if k>20 or w[0]<0 or w[-1]<0:return False
        L=[];R=[]
        while w:
            L.append(w[0]);R.append(w[-1])
            w=[(x+y)/2 for x,y in zip(w,w[1:])]
        return ok(L,k+1) and ok(R[::-1],k+1)
    require(ok(y,0),'polynomial',b,min(y),y[-1])
def logarithm(p,h,b,m=26):
    """Check h(v) (-log(1-p(v))) <= p(v) on [0,b]."""
    positive(h,b)
    positive(p,b)
    r=add([1],mul([-1],p))
    positive(add(r,[F(-1,100)]),b)
    z=[one]
    terms=[]
    for i in range(1,m+1):
        z=mul(z,p)
        terms.append(mul([F(1,i)],z))
    upper=add(mul(r,add(*terms)),mul(z,p,[F(1,m+1)]))
    positive(add(mul(p,r),mul([-1],h,upper)),b)
def survival_checks():
    logarithm([0,F(41,25)],[1,-F(836,1000)],F(1,15))
    logarithm([0,F(41,25)],[1,-F(821,1000),-F(305,1000)],F(1,5))
    for Y,C in [(10,3),(20,4)]:
        q=[1,F(1,3),F(1,6)]
        p=add(mul([1,-F(1,Y)],[1,-F(1,Y)],q,[8,-C]),
              mul([-2,F(1,Y)],add([4],mul([0,-1],q))))
        positive(p,one)
    for Y,z in [(10,860),(12,810),(14,770),(15,760),(16,745),
                (17,735),(18,725),(19,715)]:
        a=F(z,1000)
        S=[0,1+F(8,Y),-F(3,Y)]
        logarithm(S,mul([1,-a],[1,-F(1,Y)],[1,-F(1,Y)]),1/(3*a))
    logarithm([0,F(7,5),F(-1,5)],mul([1,-F(73,100)],[1,-F(1,20)]),F(12,25))


def moment_box(l,g,v,V,A,mode=(6,2,4),level=48):
    l,g,v,V,A=map(lambda t:F(str(t)),(l,g,v,V,A))
    V=min(V,1/(3*A))
    if V<v:return
    stack=[(l,g,v,V,F(-1),F(1),0)]
    x=F(1,3)
    while stack:
        z=stack.pop()
        l,g,v,V,h,H,n=z
        vf.stats['boxes']+=1
        u,U=1/V-1,1/v-1
        h=max(h,(1-U)/2)
        u=max(u,1-2*H)
        if h>H or u>U:continue
        low=1/(1-A*v)
        if vf.witness(x,x,l,g,u,U,h,H,low,F(3,2),False,mode,True):continue
        if n>=level or max(g-l,V-v,H-h)<F(1,2**14):
            raise ArithmeticError([round(float(t),7) for t in z])
        span=[(g-l)*(1+1/v), (V-v)/v, H-h]
        j=2*span.index(max(span))
        z=(l,g,v,V,h,H,n+1)
        m=(z[j]+z[j+1])/2
        stack.append(z[:j]+(m,)+z[j+1:])
        stack.append(z[:j+1]+(m,)+z[j+2:])


def moments():
    vf.stats.clear()
    vf.worst=0
    for i,z in enumerate([690,720,750,770,800,825]):
        moment_box(F(i,10),F(i+1,10),F(1,15),F(3,5),F(z,1000))
    moment_box(F(3,5),F(7,10),F(1,5),F(3,5),F(83,100))
    moment_box(F(7,10),one,F(1,5),F(3,5),F(84,100))
    for l,g,A in [(F(3,5),F(3,4),F(852,1000)),(F(3,4),one,F(86,100))]:
        moment_box(l,g,F(3,20),F(1,5),A,(7,3,5))
    print("Moment certificates",dict(vf.stats),"largest ratio at most",
          vf.worst,"/ 1000000000",flush=True)


HERE=Path(__file__).resolve().parent
def data():
    rows=json.loads((HERE/'three_positive.json').read_text())
    x=F(0)
    for a in rows:
        l,g=F(a['l']),F(a['g'])
        require(l==x and l<g<=1,'channel coverage',x,l,g)
        x=g
        y=F(0)
        for r in a['good']:
            require(y==F(r[0]),'interval coverage',l,g,y,r[0])
            y=F(r[1])
            require(len(list(controls(l,g,r)))==6)
        require(y==20 or (1-g)*y>=1,'short band',l,g,y)
    require(x==1,'endpoint')
    return rows


def verify(parts):
    require(set(parts)<=set(['scalar','moments','fields']))
    rows=data()
    print("Channel bands",len(rows),"cells",sum(len(a['good']) for a in rows),flush=True)
    if not parts or 'scalar' in parts:
        survival_checks()
        print("Passed scalar and coverage checks",flush=True)
    if not parts or 'moments' in parts:
        moments()
    if not parts or 'fields' in parts:
        count=0
        exe=HERE/'three_field'
        if not exe.is_file():
            sys.exit("Compile three_field.cpp first, as described in README.md.")
        start=monotonic()
        for a in rows:
            count+=part(a,exe)
            print("Fields through",a['g'],"cumulative matrices",count,
                  "seconds",round(monotonic()-start,1),flush=True)


if __name__=='__main__':
    verify(sys.argv[1:])
