"""Direct rational checks for the three-color field and its interval cover."""
from fractions import Fraction as F
from itertools import permutations
from math import prod
from pathlib import Path
import subprocess
import unittest

import verify_three_positive as pos

HERE = Path(__file__).resolve().parent
EXE = HERE/'three_field'


def dot(x,y):
    return sum(a*b for a,b in zip(x,y,strict=True))


def mass(coord):
    return sum((i+1)*a for i,a in enumerate(coord))


def point(coord):
    return [F(sum(coord[i:]),mass(coord)) for i in range(3)]


def fields(p,h):
    x=[3*a-1 for a in p]
    V=dot(x,x)/6
    return (dot(h,h),sum(t*b*b for t,b in zip(x,h)),dot(x,h)**2/3,V*dot(h,h))


def direct(pp,ww):
    # Evaluate at simple probability vectors. In particular this uses
    # no polynomial coefficient multiplication and no denominator clearing
    # until the last two lines of the function.
    P=point(pp)
    w=point(ww)
    g=F(7,10)
    a=[(1-g)/3+g*t for t in P]
    V=sum((3*t-1)**2 for t in w)/6
    W=sum((3*t-1)**2 for t in P)/6
    D=prod(3*t for t in P+a)*prod((3*dot(a,r))**5 for r in permutations(w))
    val=[V,V*W]
    B=[[F(1),F(-1),F(0)],[F(0),F(1),F(-1)],[F(1),F(0),F(-1)]]
    U=[]
    Y=[]
    for h in B:
        U.append(fields(P,h))
        T=[F(0)]*5
        for r in permutations(w):
            z=3*dot(a,r)
            t=[3*i*j/z for i,j in zip(a,r)]
            k=[3*(i*j-u*dot(h,r))/z for i,j,u in zip(h,r,t)]
            for i,v in enumerate(fields(t,k)):
                T[i]+=z*v/6
            T[4]+=3*dot(h,r)**2/z/6
        for i,v in enumerate(fields(a,h)):
            T[i]-=v
        Y.append(T)
    def packed(R):
        x,y,z=R
        return x,[(c-a-b)/2 for a,b,c in zip(x,y,z)],y
    for u in packed(U):
        val.extend([V*u[1],V*u[2]])
    for i,p in enumerate(P):
        x=3*p-1
        val.extend([-V*x/(3*a[i]),V*x*x/(9*a[i]*p)])
    val.extend([F(1),V*(1<<pos.SUPPORT)])
    for u in packed(Y):
        val.extend(u)
    scale=36*10**35*mass(pp)**38*mass(ww)**33
    return [D*z*scale for z in val]


class TestPositive(unittest.TestCase):
    def test_proof_inputs(self):
        rows=pos.data()
        self.assertEqual(len(rows),18)
        self.assertEqual(sum(len(t["good"]) for t in rows),203)
        pos.survival_checks()

    def test_scalar_rejections(self):
        with self.assertRaises(ArithmeticError):
            pos.positive([F(1),F(-3)],F(1))
        self.assertFalse(pos.cubepos(1,0,-3,0))
        self.assertFalse(pos.pd(1,1,0,0,-2,0))

    def test_tangent_bounds(self):
        # At a selected index, compare the linear support against f_1-f_l
        # at unrelated points. Coordinates for the linear form are gaps.
        for l in [F(0),F(1,5),F(197,200)]:
            t=list(pos.tangents(l,32))[143]
            for w in [point([1,1,1]),point([3,1,7]),point([300,11,1])]:
                gaps=[w[0]-w[1],w[1]-w[2],w[2]]
                for h in range(3):
                    x,y=3*w[h],3*w[(h+1)%3]
                    lower=3*pos.slope(x,y,l)[0][0]
                    trial=dot(t[3*h:3*h+3],gaps)/(1<<pos.SUPPORT)
                    self.assertLessEqual(trial,lower)

    @unittest.skipUnless(EXE.is_file(),"compile three_field.cpp for the direct comparison")
    def test_all_columns(self):
        s=subprocess.run([str(EXE),"--selftest"],text=True,check=True,capture_output=True)
        out={i:(t,u) for i,t,u in (map(int,z.split()) for z in s.stdout.splitlines())}
        self.assertEqual(set(out),set(range(31)))
        for j,(P,w) in enumerate([([1,2,1],[2,1,2]),([3,1,2],[1,3,1])]):
            for i,value in enumerate(direct(P,w)):
                self.assertEqual(value.denominator,1)
                self.assertEqual(value.numerator%1000000007,out[i][j],(j,i))


if __name__=='__main__':
    unittest.main()
