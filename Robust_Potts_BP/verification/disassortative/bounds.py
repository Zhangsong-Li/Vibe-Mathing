"""Exact checks for the numerical allowances in the three-color argument."""
from fractions import Fraction as Q
from math import factorial
from . import charts as c
from coloring.field_nodes import termdata, sq
from coloring.bounds import exp_upper

def rules(spec):
    J,l,h=spec
    assert 0<=l<h<=1 and 5<=J<=32
    if l:
        assert l>=Q(1,2**28) and 2**J*l>=1
        assert c.Y2[c.ycount(J)]>=J+52
    else:assert J==24 and h<=Q(1,2**28)
    for _,a,b in [c.trih(i,l,h)[0] for i in range(J)]+([c.tay(l,h,J)] if l else []):
        assert 0<a<b<=1 and b*16<=a*33
        assert a>=Q(1,1<<32)
    for i in range(J):
        for t in c.trih(i,l,h)[1]:assert 0<=t<=1

def verify(verbose=True):
    c.transform()
    assert c.R==tuple(range(32))+tuple(range(32,176,3))
    assert c.R2==tuple(range(32))+tuple(range(32,500,3))
    assert c.Y[0]==0 and c.Y[-1]==176 and c.Y2[-1]==c.Y3[0]==272 and c.Y3[-1]==458
    assert c.Y2[:len(c.Y)]==c.Y
    assert all(0<b-a<=(1 if a<2 else 2 if a<8 else 3)
               for seq in (c.Y2,c.Y3) for a,b in zip(seq,seq[1:]))
    for w in c.CO:
        assert sum(i for i,j in w)==24 and sum(j for i,j in w)==0
        assert all(6<=i<=18 or (i,j)==(0,0) for i,j in w)
        assert all(i in (0,6,8,12,18) for i,j in w)
        assert sum(max(0,j) for i,j in w)<=10
        assert all(sq(c.cm(z))<=4 for z in w)
        assert sq(c.critical_slope(w))*9<=Q(25,4)
        assert sq(c.curv(w))<=44**2
        termdata(w)
    # Ellipse semiaxes, phases and coordinate bounds.
    R=Q(26,5);aa=(R+1/R)/4-Q(1,2);bb=(R-1/R)/4
    assert aa<Q(849,1000) and (1-aa*Q(17,16))>Q(9,100)
    assert aa/2+1<Q(143,100)
    assert exp_upper(aa*Q(694,1000))<Q(181,100)
    assert exp_upper(3*aa*Q(694,1000))<Q(100,17)
    assert 3*bb*Q(694,1000)<Q(261,100)
    # At length 2, Re(k)>=-|k|*(angle-pi/2). At length 3, |k|<.024.
    assert exp_upper(2*aa*Q(694,1000))/4*(2*bb*Q(694,1000)-Q(157,100))<Q(14,100)
    assert exp_upper(3*aa*Q(694,1000))/256<Q(24,1000)
    y=Q(261,200)
    assert 1-y**2/2+y**4/24-y**6/720>Q(26,100)
    assert exp_upper(Q(8,5)*Q(22,7))<153 and exp_upper(Q(8,5)*Q(262,100))<67
    assert 4*(3+6*153)/Q(11,40)**2<50000
    assert 4*(3+6*67)/Q(11,40)**2<50000
    # Bound the basis ratios, including log tiles, before taking the power 7/8.
    assert 1/(Q(26,100)*Q(17,100)*Q(15,16))<26
    # The double-zero test uses the first radial tile. The entry estimates
    # use the unexpanded denominators with numerator factors at most two.
    C=Q(36,5)
    assert C*6*26**2*153<5*10**6
    def critical(phase,top,low):
        m=C*top*(phase+Q(5,2))*(2/low)**2
        return (m+40)/Q(11,40)**2
    assert critical(67,6,Q(22,100))<10**7
    assert critical(153,3,Q(14,100))<2*10**7
    assert critical(153,5,Q(26,100))<2*10**7
    assert critical(153,4,Q(45,100))<2*10**7
    # Degree 21 Chebyshev truncation and tensor interpolation.
    factor=2*Q(41,10)**2/R**21/(R-1)
    assert factor<Q(74,10**16)
    # Penalties for extrapolating beyond the chart.
    assert 6*Q(1,2**27)+4000*Q(1,2**40)<Q(6,10**8)
    # Series and rounding.
    assert 2*Q(1,8)**25/factorial(25)<Q(1,1<<114)
    assert 3*Q(201,1000)**57/57<Q(1,1<<114)
    assert 3*Q(1,3)**121<Q(1,1<<114)
    assert 3*Q(717,1000)**483/483<Q(1,1<<200)
    assert 2*Q(1,6)**43/factorial(43)<Q(1,1<<200)
    tr=(22*128*Q(1,1<<79)+22*Q(1,1<<96))*(2**21+1)+Q(1,1<<44)
    assert tr<Q(1,1<<42)
    assert Q(31,10)**2*Q(1,1<<43)+tr<Q(1,1<<39)
    assert 50000*factor+Q(12,10**11)+Q(1,1<<39)<Q(5,10**10)
    assert (2*10**7)*factor+Q(6,10**8)+Q(1,1<<39)+Q(1,10**9)<Q(21,10**8)
    if verbose:print('Three-color chart and error constants passed.',flush=True)
