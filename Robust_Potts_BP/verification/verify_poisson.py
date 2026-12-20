"""Verify the comparison with independent Poisson counts in Appendix O."""
from fractions import Fraction as F
from poisson.coefficients import combo
from poisson.compare import verify

def verify_all():
    if not __debug__:
        raise RuntimeError('Enable Python assertions.')
    for q,B,c0,c1,L,R,K,b in ((10,20,74,21,10,10,10,22),(9,35,71,26,15,13,13,38)):
        assert F(q*B,100*(q-1)+B)<=F(b,100)
        c=combo(q,L,R,K,F(b,100))
        print(q,'bounds',c,flush=True)
        verify(q,B,c0,c1,K,c)

if __name__=='__main__':verify_all()
