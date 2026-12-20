"""Additional certificate for q=12,...,20, 1 < rho <= 8/5, lambda<0.

For q >= 21 the analytic proof suffices. This file reuses the rational
bounds and the integer polynomial tests of verify_features.py.
"""
from fractions import Fraction as F
import verify_features as v


def verify():
    v.stats.clear()
    v.worst = 0
    for q in range(20,11,-1):
        x = F(1,q)
        mode = {14:(11,2,2), 13:(13,3,2), 12:(17,4,1)}.get(q, (10,2,2))
        v.cover(x,x,-F(1,q-1),F(0),mode,F(1),F(8,5))
        print('negative q through',q,dict(v.stats),flush=True)
    print('largest certified ratio at most',v.worst,'/ 1000000000')


if __name__ == '__main__':
    verify()
