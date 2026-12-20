from fractions import Fraction as F
from pathlib import Path
from collections import Counter
import subprocess
from verify_fisher import roothi,exp,kh
from cascade.link import Chain,Q
from cascade.boost import Two,strong
from poisson.compare import ceil

class Field:
    def __init__(self):
        self.p=subprocess.Popen([str(Path(__file__).resolve().parent/'field')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        self.stat=Counter()
    def test(self,b,B,R,prior):
        assert b>0 and b<=B<1 and int(Q*B)==Q*B
        J=5*B/(4*b+B)
        top=ceil(Q*J*R)
        self.p.stdin.write(' '.join(str(i) for i in [*prior,int(Q*B),top])+'\n')
        self.p.stdin.flush()
        z,n,k,t=map(int,self.p.stdout.readline().split())
        if z:
            assert z==1 and n>=k>0 and t>0
            self.stat.update(boxes=k,keys=t,tests=1)
        return bool(z)
    def close(self):
        self.p.stdin.close()
        assert self.p.wait()==0
        self.p.stdout.close()
def hel(prior):
    w=F(0)
    for a,S in zip(prior[::2],prior[1::2]):
        x=F(a,Q)
        if not x:continue
        w+=5*F(S,Q)/(roothi(1-4*x)+roothi(1+x))**2
    return exp(w)
def band(one,two,field,b,B,pts,detail=False):
    steps=strong(one,two,5,b,B,pts,n=48,m=18)
    out=''
    for r,R,v,prior in steps:
        e=R*kh(5,F(1),F(1))*hel(prior)
        if detail:print(' at',float(r),round(float(v),6),round(float(e),6),flush=True)
        if B<=F(998,1000) and e>=1:
            if not field.test(b,B,R,prior):return False
            out+='F'
        else:
            if e>=1:return False
            out+='H'
    return out

def finalbands(one,two):
    p=[1000,1040,1150,1350,1500]
    f=[1000,1025,1120,1350,1500]
    intervals=[(8770,8790,[1000,1003,1015,1070,1250,1500]),
               (8790,8810,[1000,1004,1030,1120,1400,1500]),
               (8810,8850,[1000,1007,1040,1150,1500]),
               (8850,8900,[1000,1010,1050,1200,1500]),
               (8900,8950,[1000,1015,1080,1250,1500]),
               (8950,9050,[1000,1020,1100,1300,1500]),
               (9050,9200,[1000,1040,1150,1500]),
               (9200,9300,p),(9300,9370,p),(9370,9460,p),(9460,9550,p),
               (9550,9650,p),(9650,9710,p),(9710,9780,p),(9780,9850,p),
               (9850,9900,p),(9900,9935,f),(9935,9999,[1000,1030,1180,1500])]
    t=8770
    field=Field()
    try:
        for i,j,v in intervals:
            assert i==t and j>i and v[0]==1000 and v[-1]==1500 and v==sorted(set(v))
            ans=band(one,two,field,F(i,10000),F(j,10000),v)
            if not ans:raise ArithmeticError(('end',i,j))
            field.stat.update(bands=1,hellinger=ans.count('H'))
            t=j
        assert t==9999
        return field.stat
    finally:field.close()
