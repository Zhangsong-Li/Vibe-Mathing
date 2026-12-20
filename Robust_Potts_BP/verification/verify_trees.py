"""Recompute the finite-channel examples of Appendix G.

Compile tree_core.cpp first. A numerical binning choice or a subdivision
may differ slightly between computers. Only the integer enclosures and
the exact inequalities below are used in the examples.
"""
from tree_bounds import F, Model, calculate, accuracy, moments, show, sufficient


# q, d, lambda, depth, base resolution, grouping, lower, upper, sufficient test
EXAMPLES = [
    (3,'4.8','-1/2',60,30,3,'0.8618','0.8637','Hellinger'),
    (3,'3','0.7',36,48,1,'0.7305','0.7341','entropy'),
    (3,'2','0.8',52,36,1,'0.6356','0.6428','entropy'),
    (4,'2.5','0.72',34,26,0,'0.6137','0.6352','entropy'),
    (5,'2.5','0.72',35,16,0,'0.5921','0.6483','entropy'),
    (3,'2','0.75',60,28,1,'0.5208','0.5471',None),
]


def verify():
    for q,d,l,t,h,g,a,b,claim in EXAMPLES:
        m = Model(q,F(d),F(l),t,h,grouping=g)
        lower, upper = calculate(m), calculate(m,True)
        lo = max(accuracy(x,m.W) for x in lower)
        hi = min(accuracy(x,m.W) for x in upper)
        result = sufficient(m,lower[-1])
        if not F(a) <= lo <= hi <= F(b):
            raise ArithmeticError('failed accuracy enclosure',m,lo,hi)
        if claim and result != claim:
            raise ArithmeticError('strict inequality not certified',m)
        print(f'q={q}, d={d}, lambda={l}, interval [{show(lo)}, {show(hi,True)}], '
              f'test {result}',flush=True)
        if q == 3 and l == '-1/2':
            Z = moments(lower[-1],m.W)[-1][1]
            if not m.d*Z < F(998,1000):
                raise ArithmeticError('coloring endpoint',m,Z)
            print('d Z upper bound',show(m.d*Z,True,9),flush=True)


if __name__=='__main__':
    verify()
