"""Verify Appendix Q. Run after compiling the programs with run_checks.py --build."""
from hybrid.generator import Generator
from hybrid.boxes import Mesh,params,check
from verify_fisher import Count
from verify_symmetric import minimum
from poisson.coefficients import combo
from poisson.compare import verify
from fractions import Fraction as F
def obtain(q):
 if q==8:
    return Generator(q,14,12,12,F(53,100)),[
        (220,340,4,620,940,40,6),
        (340,435,6,602,1070,94,6),
        (435,524,11,597,1220,240,7)]
 return Generator(q,17,15,15,F(69,100)),[
    (159,245,2,510,930,28,7),
    (245,312,3,580,946,43,8),
    (312,365,4,598,991,66,8),
    (365,405,5,600,1040,96,8),
    (405,441,6,603,1080,124,9),
    (441,471,8,601,1120,161,9),
    (471,495,9,600,1170,198,9),
    (495,515,11,600,1200,236,10),
    (515,535,13,600,1230,282,10),
    (535,553,15,597,1260,335,10),
    (553,570,17,600,1270,391,10),
    (570,585,19,600,1300,455,10),
    (585,600,20,596,1350,518,11),
    (600,613,22,595,1380,592,11),
    (613,625,25,596,1400,663,11),
    (625,637,27,588,1440,748,11),
    (637,647,30,581,1480,824,11),
    (647,657,32,578,1480,914,11),
    (657,667,33,571,1500,1000,11),
    (667,677,35,562,1520,1100,11),
    (677,685,36,559,1540,1200,12)]

SMALL=((8,20,30,63,31,13,11,11,33,49),(7,14,14,53,37,12,10,10,28,65))
def verify_all():
    if not __debug__:raise RuntimeError('Turn assertions on.')
    a=Count();audit=Mesh()
    try:
        for q,B,cap,c0,c1,L,J,K,b,E in SMALL:
            assert B<=cap and F(q*B,100*(q-1)+B)<=F(b,100)
            minimum(q,14,cap,c0,c1)
            c=combo(q,L,J,K,F(b,100))
            print('small channel',q,c,flush=True)
            verify(q,B,c0,c1,K,c)
            g,grid=obtain(q)
            covered=F(q*B,100*(q-1)+B)
            n=0;nc=audit.calls;nt=audit.n
            for row in grid:
                t,T,*_=params(row)
                assert t<=covered<T
                n+=check(g,a,audit,row)['ok']
                covered=T
            assert covered>=F(q*E,100*(q-1)+E)
            print('complete',q,'accepted',n,'mesh',audit.calls-nc,'priors',audit.n-nt,flush=True)
    finally:
        a.close();audit.close()
if __name__=='__main__':verify_all()
