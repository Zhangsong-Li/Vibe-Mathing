"""Five colors, negative channel. See Appendix S. Recompute every bound."""
from collections import Counter
from fractions import Fraction as F
import json,lzma
from pathlib import Path
import numpy as np
from cascade.link import Chain,curve
from cascade.boost import Two,strong
from cascade.weak import initial,small
from cascade.end import finalbands
from cascade.rational import bound,fixed_bound
from cascade.price import Grid,cap
from cascade.surface import Machine,assemble,check

ROOT=Path(__file__).resolve().parent
def bands(rows,start,end):
    a=start
    for v in rows:
        i,j=v[:2]
        assert type(i)==type(j)==int and a==i and i<j<=end
        a=j
        yield v
    assert a==end
def signal(pts):
    assert pts[0]==1000 and pts[-1]==1500 and pts==sorted(set(pts))
    assert all(type(i)==int for i in pts)
def control(c):
    w=np.asarray(c,dtype=np.int64)
    assert 0<=w.min() and w.max()<=4*10**6
    return w*10**6
def low(one,rows):
    g=Grid()
    stats=Counter()
    try:
        for a in bands(rows,500,5200):
            i,j,y0,s0,m,k,n,mesh,n0,C0,pl,*other=a
            b=F(i,10000);B=F(j,10000);Y=F(y0);s=F(s0);C=control(C0)
            assert 0<Y<1 and F(9,10)<=b/B<1 and B<=F(52,100)
            pts=other[0] if other else [1000,1004,1010,1020,1035,1050,1075,1110,1160,1230,1320,1420,1500]
            signal(pts)
            refs=curve(one,5,b,B,pts,True)
            Z,bd,e0=bound(5,m,k,n,5*B/(4+B),Y,s,C)
            stat=cap(5,b,B,Y,s,C,Z,bd,e0,refs,g,mesh,n0,pl,depth=34)
            stats.update(bands=1,nodes=stat['nodes'],accepted=stat['ok'],controls=int(Z.size))
            if stats['bands']%10==0:print('Single mark through',j,stats,g.calls,flush=True)
        stats.update(calls=g.calls,priors=g.n)
    finally:g.close()
    return stats
def high(one,two,rows):
    g=Machine('transfer')
    a=Machine('radial')
    stats=Counter()
    try:
        for rec in bands(rows,5200,8770):
            i,j,y0,s0,m,k,n,mesh,layers,n0,ax,pts,C0,pl,gap=rec
            b=F(i,10000);B=F(j,10000);Y=F(y0);s=F(s0);C=control(C0)
            assert 0<Y<1 and b>0 and B<F(88,100)
            signal(pts)
            if B>=F(53,100):
                phi=strong(one,two,5,b,B,pts)
            else:phi=curve(one,5,b,B,pts,True)
            axes=tuple(ax)
            assert 1<=len(axes)<=10
            cur=[(r,R,v,a.radial(b,B,tuple(prior)+(0,)*(4-len(prior)),axes)) for r,R,v,prior in phi]
            Z,e0=fixed_bound(m,k,n,5*B/(4+B),Y,s,C)
            base=assemble(k,n0,Y,C,Z,axes)
            st=check(base,pl,gap,cur,b,B,Y,s,e0,g,mesh,layers,depth=30)
            stats.update(bands=1,nodes=st['nodes'],accepted=st['ok'],controls=int(Z.size))
            if stats['bands']%10==0:print('Two marks through',j,stats,g.calls,flush=True)
        stats.update(calls=g.calls,priors=g.n,radial=a.calls)
    finally:g.close();a.close()
    return stats
def main():
    if not __debug__:raise RuntimeError('Keep assertions enabled.')
    with lzma.open(ROOT/'cascade/five.xz','rt') as f:lower,upper=json.load(f)
    one=Chain();two=Two()
    try:
        print('Initialization',initial(),flush=True)
        print('Weak channels',small(one),flush=True)
        print('Strong channels',finalbands(one,two),flush=True)
        print('One reference rate',low(one,lower),flush=True)
        print('Two reference rates',high(one,two,upper),flush=True)
        print('Passed five colors, negative channel.',one.calls,two.calls,flush=True)
    finally:one.close();two.close()
if __name__=='__main__':main()
