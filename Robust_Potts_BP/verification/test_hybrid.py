"""Independent identities for the mixed-field comparison in Appendix Q."""
import itertools,math,unittest
import numpy as np
from fractions import Fraction as F
from test_symmetric import occupancies,direct_series
from hybrid.generator import bern,proj,pp,perm,cheb,UNIT,Generator
from hybrid.boxes import Mesh,prior,minratio,scale

def integrated(q,m,x,B,s,c):
    # Direct expansion by individual summands, on a shifted fine mesh.
    mu=s*(q-x)/(x*x)
    k=np.arange(int(mu+14*math.sqrt(mu)+144))
    pm=np.exp(k*math.log(mu)-mu-np.array([math.lgamma(int(i)+1) for i in k]))
    y=np.arange(-27.014,27.01,1/13)
    u=np.exp(y[:,None]+mu*x+math.log1p(-x)*k)
    A=1+B/(q-1)*(1.-q*np.arange(m+1)/m)
    ker=np.array([[(np.exp(-a*u)*u**n)@pm for n in range(3)] for a in A])
    Q=np.eye(q)[:,:-1]-np.eye(q)[:,[-1]]
    score=0.
    for shape in pp(m,q):
        p=np.array(shape+(0,)*(q-len(shape)))
        D=np.diag(1.+c*m*np.array([2.5 if r==0 else 1./(r+.25/r) for r in m-p]))
        C=np.linalg.inv(np.linalg.cholesky(Q.T@D@Q))@Q.T
        R=ker[p]
        w=q/13*np.exp(-y)
        T=np.zeros((q,q))
        M=A[p]
        for i in range(q):
            e=np.eye(q)*M[i]-M[:,None]*np.eye(q)[i]
            others=np.arange(q)!=i
            Z=R[:,0]
            a=R[:,1]/np.maximum(Z,1e-85)
            b=R[:,2]/np.maximum(Z,1e-85)
            t=w*R[i,2]*np.prod(Z[others],axis=0)/2
            E=e.T@a
            T+=(E*t)@E.T
            for j in np.flatnonzero(others):
                corr=(b[j]-a[j]*a[j])@t
                mass=w@(R[i,1]*R[j,1]*np.prod(Z[others&(np.arange(q)!=j)],axis=0))
                T+=np.outer(e[j],e[j])*(corr+c*mass/(2*M[i]*M[j]))
        score=max(score,np.linalg.eigvalsh(C@T@C.T)[-1])
    return score

class MixedTests(unittest.TestCase):
    def test_mixed_integral(self):
        a=Mesh()
        try:
            for q,m,x,b,s,c in ((7,6,.638,.65,.81,.21),(8,6,.211,.41,1.3,.06),(7,7,.118,.15,.60,.02)):
                f=F(round(100*b),100)
                upper=float(a.value(q,f,round(x*scale),round(s*scale),F(round(100*c),100),m)/prior(q,f,m))
                r=integrated(q,m,x,b,s,c)
                self.assertLess(r,upper)
                self.assertLess(upper-r,.00018)
        finally:a.close()

    def test_bernstein(self):
        x=F(5,11);a=F(2,7);b=F(53,70)
        for n in [2,7,16]:
            rows=bern(a,b,n)
            for j in range(n+1):
                u=sum(row[j]*math.comb(n,i)*x**i*(1-x)**(n-i) for i,row in enumerate(rows))
                self.assertEqual(u,(a+x*(b-a))**j)

    def test_tails(self):
        for q,T,K in [(7,F(69,100),15),(8,F(53,100),12)]:
            w,err=cheb(K,T,q)
            self.assertLess(err,F(6,10000))
            for z in (T*i/143 for i in range(144)):
                v=0
                for j,c in enumerate([10,6,2]):
                    delta=1/(1-z)**(j+1)-sum(math.comb(i,j)*w[i]*z**(i-j) for i in range(j,len(w)))
                    v+=abs(delta)*c*(T-z)**j
                self.assertLessEqual(v*q,err)

    def test_mixed_generator(self):
        q=5;n=5;c=.12
        p=np.array([.11,.15,.04,.19,.51]);v=np.array([.55,.15,.22,.07,.01])
        b=np.array([.6,-.25,.34,-.17,-.52])
        P=occupancies(n,p);W=occupancies(n,v)
        basis={a:i for i,a in enumerate(pp(n,q))}
        weights=np.zeros(len(basis))
        for a,x in W.items():weights[basis[perm(a)]]+=x
        for k in (2,3,4,5):
            A=(proj(q,k,n,n,False)+c*proj(q,k,n,n,True))/UNIT
            Z=np.einsum("ijkl,j->ikl",A,weights)
            val=0.
            for a,x in P.items():
                bb=b[np.argsort(-np.array(a))]
                val+=x*bb@Z[basis[perm(a)]]@bb
            def ref(w):
                return q*q*(direct_series(k,q,w,p,b)-c*(b@w)**2*(p@w)**(k-2))
            true=np.mean([ref(np.array(w)) for w in itertools.permutations(v)])
            self.assertLess(abs(val-true),2.e-8)

    def test_integer_mix(self):
        q=7;g=Generator(q,6,6,6,F(1,4))
        g.field(F(1,10))
        v=F(3,5);l=F(19,100);u=F(1,4);a=F(1,2);k=F(9,10)
        y=minratio(v,l,u,a,k)
        C=g.coeff(l,u,y,a,F(3,1000),k)
        self.assertTrue(0<C<1)
        for j in range(24):
            t=l+(u-l)*j/23
            z=(1-v)/(2*v)
            y0=1-z*(1-a*t)/(1-k*z*t)
            self.assertGreaterEqual(y0,y)
            self.assertEqual(1-y0,z*(1-a*t+k*t*(1-y0)))

    def test_rounding_minorant(self):
        def k(j):return F(5,2) if not j else F(4*j,4*j*j+1)
        for i in range(32):
            a,b=k(i),k(i+1)
            p=(a+i*(a-b))/(2*(a-b))
            p=max(i,min(i+1,p))
            self.assertLessEqual(p*(a+(p-i)*(b-a)),1)
if __name__=='__main__':unittest.main()
