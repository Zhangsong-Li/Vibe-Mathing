"""Independent small checks of the transforms in Appendix H."""
from fractions import Fraction as F
from itertools import permutations
from math import factorial, prod
import unittest

from verify_extension import cert_data
import verify_features as feat
import verify_field as field


def quadratic(q, coeff, p, b):
    x=[q*z-1 for z in p]
    v=sum(z*z for z in x)/(q*(q-1))
    u,l,a,c,d=coeff
    return (sum(beta**2*(u+l*t+c*v+d*t**2) for beta,t in zip(b,x))
            +a*sum(t*beta for t,beta in zip(x,b))**2/q)


def polynomial_average(q, p, w, b, c, s, g, poly):
    # Direct substitution in the differentiated posterior product.
    # No coefficient transformations or grouped orbit sums.
    a=[g*x+(1-g)/q for x in p]
    total=0
    for z0 in permutations(w):
        z=q*sum(x*y for x,y in zip(a,z0))
        f=[q*x*y/z for x,y in zip(a,z0)]
        t=sum(x*y for x,y in zip(b,z0))
        h=[q*(x*y-v*t)/z for x,y,v in zip(b,z0,f)]
        posterior=[s*x+(1-s)/q for x in f]
        # Multiply z*L by the relative factor z^5*A(z).
        A=sum(x*z**j for j,x in enumerate(poly))
        total+=z**6*A*quadratic(q,c,posterior,h)
    return total/factorial(q)


def power(counts,probs):
    return field.multi(counts)*prod(x**k for x,k in zip(probs,counts))


def mat_value(q,array,v):
    total=0
    i=0
    for j in range(q):
        for k in range(j,q):
            total+=array[i]*v[j]*v[k]*(1+(j!=k))
            i+=1
    return total


class FieldTests(unittest.TestCase):
    def test_coverage(self):
        self.assertEqual(len(list(cert_data())),86)

    def test_three_four_five_direct_substitution(self):
        # Use low degrees and a deliberately loose polynomial. Test both
        # signs and several p permutations, with ambient and tangent terms.
        for q in (3,4,5):
            g=F(-1,5) if q==3 else F(1,7)
            s=F(7,9)
            n,N,m=7,8,10
            c=[100,13,-9,6,5]
            H=[180,2];D=1
            poly=field.majorant(q,g,H,D)
            values,den=field.symmetrize(q,n,N,m,g,c,poly,D)
            init,u=field.initial(q,N,c)
            groups={x:i for i,x in enumerate(field.types(N,q))}
            weights={x:i for i,x in enumerate(field.types(m,q))}
            p=[F(4,11),F(7,11)]+[F(0)]*(q-2)
            w=[F(1,2),F(1,5),F(3,10)]+[F(0)]*(q-3)
            b=[2*i+1-q for i in range(q)]
            T=[F(v,c[0]) for v in c]
            direct=polynomial_average(q,p,w,b,T,s,g,poly)
            calculated=0;Lc=0
            for i in range(N+1):
                k=(i,N-i)+(0,)*(q-2)
                h=groups[tuple(sorted(k,reverse=True))]
                v=b.copy()
                if k[0]<k[1]:v[0],v[1]=v[1],v[0]
                ak=power(k,p)
                Lc+=ak*mat_value(q,init[:,h].sum(axis=0),v)/u
                for j in field.alltypes(m,3):
                    y=j+(0,)*(q-3)
                    z=weights[tuple(sorted(y,reverse=True))]
                    A=values[:,z,h]
                    calculated+=ak*power(y,w)*sum(s**l*mat_value(q,A[l],v)
                                                  for l in range(3))/den
            self.assertEqual(calculated,direct)
            self.assertEqual(Lc,quadratic(q,T,p,b))

    def test_variable_alphabet(self):
        # The interpolation nodes are 3,...,18. Check values far outside them.
        for q in (23,127,4096):
            x=F(1,q)
            args=7,1,4
            _,_,_,_,forms,den,cols=feat.interval_forms(x,x,*args)
            _,_,_,_,other,ref,cols2=feat.arrangements(q,*args)
            self.assertEqual(cols,cols2)
            p=[((-1)**i)*(i+1)**3 for i in range(len(cols))]
            n=len(feat.rows0(args[0]))
            A=feat.interval_coefficients(p,forms,n)
            B=feat.radial_coefficients(p,other,n)
            for v,w in zip(A,B):
                for l,k in zip(v,w):
                    self.assertGreaterEqual(l*ref,k*den)
                    self.assertLessEqual(l*ref*feat.UNIT,k*den*(feat.UNIT+1))

    def test_polynomial_rejection(self):
        with self.assertRaises(ArithmeticError):
            field.majorant(3,F(1,10),[0],1)

    def test_integer_matrix_check(self):
        import numpy as np
        field.positive(4,np.array([[1000,-100,-100,1000,-100,1000]],dtype=np.int64),2)
        with self.assertRaises(ArithmeticError):
            field.positive(4,np.array([[1000,700,700,1000,-700,1000]],dtype=np.int64),2)


if __name__=='__main__':
    unittest.main()
