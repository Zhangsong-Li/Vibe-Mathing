"""Independent checks on both charts and the channel triangles of Appendix K."""
from fractions import Fraction as Q
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import unittest
import numpy as np
from test_coloring import bv, direct_hess, pp, phi, OM, NORM
from disassortative import charts as ch, dual
import verify_three_negative as drv

class TestDisassortative(unittest.TestCase):
    def test_sectors(self):
        info=drv.sectors()
        self.assertEqual(len(info),44)
        self.assertEqual(sum(len(drv.loadrows(p)) for p in drv.CERT.glob('*.txt')),2175)
        self.assertEqual(sum(2*n*r for s,n,r,t in info.values()),313220)
        for (j,l,h),n,_,_ in info.values():
            for i in range(j):
                a,b=ch.interval(i)
                (_,c,d),(v,w)=ch.trih(i,l,h)
                for x,y in [(a,c),(a,c+v*(d-c)),(b,c+w*(d-c)),(b,d)]:
                    self.assertIn((y-x)/(1-x) if x<1 else l,(l,h))
            ny=dual.sizes((j,l,h))[-1]
            for r in (0,j-1,j,len(ch.R2)-1):
                for k in (0,ny-1,len(ch.Y2)-2):
                    f,g=dual.ratio((j,l,h),k,r,ny)
                    self.assertTrue(0<=f<=dual.T and 0<=g<=dual.T)

    def test_directional_moments(self):
        slope=3*(OM*(1.-OM)**2).sum(axis=1)/NORM
        cuts=(0,1,2,4)
        R=[ch.standard(i) for i in (0,3,32)]
        with TemporaryDirectory() as tmp:
            path=Path(tmp)
            for plus in (True,False):
              for matrix in (False,True):
                fn=drv.grid(path,'table',plus,R,cuts,matrix)
                raw=np.fromfile(fn,dtype='<f8')
                off=0
                for ir, (log,l,h) in enumerate(R):
                  for k,(y0,y1) in enumerate(zip(cuts,cuts[1:])):
                    width=3*((55 if plus else 92)+55*(ir==0)) if matrix else 55
                    N=width*ch.SIZE**2
                    tab=raw[off:off+N].reshape(ch.SIZE,ch.SIZE,width)
                    off+=N
                    for t,b in ((.21,.52),(.85,.19)):
                        s=float(l+(h-l)*b);s=2.**-s if log else s
                        z=2.**-(y0+(y1-y0)*t)
                        u=bv(ch.D,t);v=bv(ch.D,b)
                        got=np.einsum('i,j,ijk->k',u,v,tab)
                        D=1+z
                        r=np.array([3-(2-z)*s,s+(3-2*s)*z,s*D])
                        if not plus:r=(r.sum()-r)/2
                        if matrix:
                            a=2.**-h if log else float(l)
                            G=np.array([[-1.,1.,0.],[-1.,0.,1.]])*np.array([a+2.**-y1,a])[:,None]**.875
                            H,U=direct_hess(r,G)
                            exact=pp(H).T
                            if not plus:exact=np.c_[exact,U.T]
                            if not ir:
                                eye=(G@G.T)[[0,0,1],[0,1,1]]/D
                                E=((H-eye)-slope[:,None]*(H[0]-eye))/(1-s)**2
                                exact=np.c_[exact,pp(E).T]
                            exact=exact.ravel()
                        else:
                            exact=pp(D-phi(r)/3)*(1 if plus else 4)/(1-s)**2
                        np.testing.assert_allclose(got,exact,atol=1.2e-11,rtol=1.2e-11)
                self.assertEqual(off,len(raw))
if __name__=='__main__':unittest.main()
