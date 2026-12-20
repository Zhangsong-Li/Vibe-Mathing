"""Check the six-color disassortative case. See Appendix R."""
import json,lzma
from pathlib import Path
from collections import Counter
from fractions import Fraction as F
import numpy as np
import verify_symmetric as sy
from poisson.coefficients import combo
from poisson.compare import verify
from poisson.pair import cover
from verify_fisher import Count
from tilted.coeff import CO,bound
from tilted.boxes import Grid,lower,cap

ROOT=Path(__file__).resolve().parent
SMALL=[(F(r,100),F(v,100)) for r,v in
       [(100,39),(101,41),(103,44),(106,47),(110,50),(120,56),(135,62)]]

def small():
    with lzma.open(ROOT/'symmetric/v6_14_18_39_0.xz','rt') as f:obj=json.load(f)
    assert (obj['q'],obj['k'],obj['Bmax'],obj['c0'],obj['c1'])==(6,14,18,39,0)
    costs=[sy.cost(6,14,p) for p in obj['W']]
    counts=[]
    for r,v in SMALL:
        stack=[(F(0),F(18,100),1/v-1,F(3),0)]
        n=0
        while stack:
            b,B,l,U,k=stack.pop()
            U=sy.ceiling(6,b,U)
            if l>U:n+=1;continue
            z=b*sy.tau(6,U)
            def check(u):
                return sy.strict(costs,14,(1+u)*(1-z)/(6*r),(1+u)*(1+B/5)/(6*r),u)
            if any(x and y for x,y in zip(check(l),check(U),strict=True)):
                n+=1;continue
            assert k<40
            if 5*(B-b)>2*(U-l):
                m=(b+B)/2
                stack.extend([(b,m,l,U,k+1),(m,B,l,U,k+1)])
            else:
                m=(l+U)/2
                stack.extend([(b,B,l,m,k+1),(b,B,m,U,k+1)])
        counts.append(n)
    print('small v bounds',counts,flush=True)
    c=combo(6,11,10,10,F(21,100))
    print('small generator',c,flush=True)
    return verify(6,F(51,5),39,0,10,c,curve=SMALL[1:])

def parse(data):
    q,l,u,m,k,n,mesh,s,y,detail=[data[h] for h in ('q','left','right','m','k','n','mesh','s','y','detail')]
    assert all(type(x) is int for x in [q,l,u,m,k,n,mesh,s,y,detail])
    assert q==6 and 1020<=l<u<=8200 and 7<=m<=15 and m<=k<=16 and k>=10 and 18<=n<=38
    assert 2<=abs(mesh)<=38 and detail in (0,1)
    b=F(l,10000);B=F(u,10000)
    s=F(s,CO);Y=F(y,CO)
    assert 0<Y<1 and F(14,100)<=s<=F(93,100)
    V=np.asarray(data['V'],np.int64)
    C=np.asarray(data['choices'],np.int64)
    assert C.min()>=0 and C.max()<=10**6
    return q,b,B,m,k,n,mesh,s,Y,bool(detail),V,C*10**6

def prove(data,a,g,verbose=False):
    q,b,B,m,k,n,mesh,s,Y,detail,V,C=parse(data)
    curve=lower(q,b,B,a,detail)
    assert curve
    T=q*B/(q-1+B)
    costs,bd,e0=bound(q,m,k,n,T,Y,s,V,C)
    boxes=cap(q,b,B,Y,s,C,costs,bd,e0,curve,g,mesh,verbose=verbose)
    assert boxes['ok']>0
    return boxes
def check():
    if not __debug__:raise RuntimeError('Enable Python assertions.')
    small()
    print('initial pairs',cover(6,F(1,4),F(28,100),F(18,100),F(83,100),[F(1,2),F(2,3),F(4,5),F(1)]),flush=True)
    with lzma.open(ROOT/'tilted/six.xz','rt') as f:records=json.load(f)
    a=Count();g=Grid()
    done=F(102,1000);total=Counter()
    try:
        for i,data in enumerate(records,1):
            q,b,B,*_=parse(data)
            assert b==done
            box=prove(data,a,g)
            total.update(box)
            done=B
            print('band',i,b,B,box['ok'],'cumulative mesh',g.calls,g.n,flush=True)
        assert done==F(82,100)
        print('coverage',len(records),'bands',total['ok'],'boxes',a.calls,'mass tests',g.calls,'mesh calls',g.n,'prior shapes',flush=True)
    finally:
        a.close();g.close()
if __name__=='__main__':check()
