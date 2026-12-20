"""All correlation and information intervals of Appendix T, including both limits.

Witnesses contain coefficients and subdivision choices. No sampled posteriors
or estimates of the slack of any inequality are used by this checker.
"""
from pathlib import Path
import argparse
import os
import time

import numpy as np

from tetrad import profile, stream, mini, positive, junction


ROOT = Path(__file__).resolve().parent / 'tetrad' / 'proof'
SPLITS = [0.,.0125,.025,.0375,.05,.0625,.075,.09,.105,.12,.14,.16,.18,.2,
          .225,.25,.275,.30,.325,.35,.38,.41,.445,.48,.515,.55,.585,.62,
          .655,.69,.73,.77,.81,.85,.89,.93,.965,1.]
SLABS = list(zip(SPLITS, SPLITS[1:]))
BULK = set('E Y X V ds counts T orders'.split())
START = set('zero b Y0 U0 V0'.split())
EXTRA = set('cut3 C3 y3'.split())
FIELD = set('start end c z x lo hi plus V e A r l h'.split())


def dtypes(z, integers, complexkeys):
    for key, a in z.items():
        dtype = np.int64 if key in integers else np.complex128 if key in complexkeys else np.float64
        assert a.dtype == dtype and np.isfinite(a).all(), key
        if key in integers:
            assert (a >= 0).all() and (a < 1000000).all()
            if key not in ('counts','orders'):
                assert a.shape == ()


def read_fields(P, rows, name):
    """Require all the initial and later rectangles, without gaps."""
    H = positive.Fields(P.h)
    covered = np.zeros((len(P.E)-1,len(P.y)-int(P.extended)),bool)
    for f in rows:
        assert set(f) == FIELD
        dtypes(f, ('start','end','c','x','lo','hi'), ('V',))
        assert all(f[k].shape == () for k in ('plus','l','h'))
        assert f['r'].shape == (2,)
        j,k,c,a,b = (int(f[w]) for w in ('start','end','c','lo','hi'))
        assert 0 <= a < b < len(P.E) and 0 <= j <= k < len(P.y)
        assert f['l'] == P.E[a] and f['h'] == P.E[b]
        assert 0. < f['plus'] < 10.
        if c:
            assert c == 1 and not P.extended and j == 0 and f['x'] == 0
            y = 0.
        else:
            assert j < k and f['x'] in (1,2)
            y = P.y[j]
        assert f['r'][0] == y and f['r'][1] == P.y[k]
        P.verify_fit(j, k, bool(c), a, b, f['V'], f['e'], f['A'])
        H.add(f,(name,y,a,b))
        t = 1-int(P.extended)
        covered[a:b,j+t-c:k+t] = True
    assert covered.all(), (name,np.where(~covered))
    return H


def read_region(z, rows, name, ext):
    base = BULK if ext else BULK|START
    assert set(z) == base or (not ext and set(z) == base|EXTRA)
    dtypes(z, ('orders','counts'), ())
    assert z['orders'].ndim == z['counts'].ndim == 1
    if 'cut3' in z:
        assert z['cut3'].shape == ()
    P = profile.Profile(z, extended=ext)
    s,m = P.cells()
    H = read_fields(P, rows, name)
    print('Region',name,'y up to',P.y[-1],'face ratio %.9f'%s,
          'transition steps',m,'field tests',len(H.W),flush=True)
    return P,H


def reach(parent, children):
    children = sorted(children, key=lambda x: x.l)
    end = parent.h if not children else children[0].l
    junction.leave(parent,end)
    for child in children:
        assert child.l == end
        junction.join(parent,child)
        end = child.h
    assert end == parent.h


def parse(file):
    table = {}
    with np.load(file, allow_pickle=False) as src:
        for key in src.files:
            group,rec,col = key.split('/')
            data = table.setdefault(group,{}).setdefault(rec,{})
            assert col not in data
            data[col] = src[key]
    return table


def read_band(j):
    l,h = SLABS[j]
    table = parse(ROOT/f'b{j:02d}.npz')
    regions = {}
    children = {}
    for name, rec in sorted(table.items()):
        parent = name.rpartition('_')[0]
        if name != 'base':
            assert parent in regions
        z = rec.pop('moments')
        P,H = read_region(z, list(rec.values()), (j,name), name!='base')
        if name == 'base':
            assert (P.l,P.h) == (l,h)
        regions[name] = P,H
        children.setdefault(parent,[]).append(P)
    assert 'base' in regions
    for name,(P,H) in regions.items():
        reach(P,children.get(name,[]))
    return list(regions.values())


def check_grids(regions, mode):
    """Evaluate each needed coefficient for every witness, reusing the mesh."""
    start = time.monotonic()
    X = stream.Mesh(mode)
    batches = []
    for P,H,small in regions:
        test = H if mode else P.values
        batches.append((test.start(X),test,small))
    if mode and any(small for T,test,small in batches):
        s,I,V = mini.mesh()
        for T,test,small in batches:
            if small:
                test.check(s,I,V,miniature=True)
        del s,I,V
    limit = max(T for T,test,small in batches)
    total = 0
    display = 0
    for k,I,V in X.chunks(limit,size=100 if mode else 380):
        L = X.lo[I].sum(1)
        low = L.min()
        sliced = None
        for T,test,small in batches:
            if low >= T:
                continue
            if mode and small and low == 0:
                if sliced is None:
                    take = L>0
                    sliced = (I[take],V[take])
                if len(sliced[0]):
                    test.check(X,*sliced)
            else:
                test.check(X,I,V)
        total += len(I)
        if total >= display:
            print('Grid',mode,'controls',total,'sec %.2f'%(time.monotonic()-start),flush=True)
            display += 1000000
    count = sum(test.close() for T,test,small in batches)
    print('Grid',mode,'passed',count,'tests on',total,
          'controls before local refinements in %.2f s'%(time.monotonic()-start),flush=True)


def main():
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        raise RuntimeError('Enable assertions.')
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--bands', nargs='+', type=int, choices=range(len(SLABS)),
                     help='check only the listed zero-based bands')
    args = cli.parse_args()
    np.seterr(invalid='raise',divide='raise',over='raise')
    todo = list(range(len(SLABS))) if args.bands is None else args.bands
    assert SPLITS[0]==0. and SPLITS[-1]==1. and all(l<h for l,h in SLABS)
    regions = []
    for j in todo:
        A = read_band(j)
        regions.extend((P,H,SLABS[j][0]<.35) for P,H in A)
        print('Checked chart coverage',j,SLABS[j],flush=True)
    for mode in (0,1):
        check_grids(regions,mode)
    print('Passed',len(todo),'of',len(SLABS),'bands and',len(regions),'charts.',flush=True)


if __name__ == '__main__':
    main()
