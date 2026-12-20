"""Independent, small matrix tests for the graph-only estimator and selection."""
from dataclasses import replace
from itertools import combinations
import unittest

import numpy as np

from graph_only import (Form, Settings, estimate_frame, _cheb_action, _exp_action,
                        _sketch, _extract)
from robust_potts import robust_bp, simplex
from scalar_potts import choose_eigenvectors
from example_sbm import simulate, acc
from example_graph_only import add_hub


def by_enumeration(n, edges, s, trim):
    neighbors = [[] for _ in range(n)]
    deg = np.bincount(edges.reshape(-1),minlength=n)
    for i,j in edges:
        if max(deg[i],deg[j]) <= trim:
            neighbors[i].append(j)
            neighbors[j].append(i)
    P = np.zeros((n,n))
    for i in range(n):
        paths = [(i,)]
        for _ in range(s):
            paths = [p+(u,) for p in paths for u in neighbors[p[-1]]
                     if len(p) == 1 or u != p[-2]]
        for p in paths:
            P[i,p[-1]] += 1
    return P


class GraphOnlyTests(unittest.TestCase):
    def setUp(self):
        self.n = 9
        self.edges = np.array([(0,1),(1,2),(2,3),(3,0),(3,4),(2,4),
                               (2,5),(4,5),(4,6),(6,7),(2,7)])
        self.cfg = Settings(rounds=4,width=6,order=30,delta=.2,rate=.7)
        self.rng = np.random.default_rng(34182)

    def test_walk_counts(self):
        for trim in (4,9):
            for s in range(1,7):
                F = Form(self.n,self.edges,3,12,.7,replace(self.cfg,walk=s,trim=trim))
                X = by_enumeration(self.n,self.edges,s,trim)
                np.testing.assert_array_equal(X, F.paths(np.eye(self.n)))
                np.testing.assert_array_equal(X, X.T)

    def test_Hessian_form(self):
        n = self.n
        I = np.eye(n)
        for trim in (4,7):
            for s in (1,3):
                for lam in (.7,-.5,1.):
                    F = Form(n,self.edges,3,12,lam,replace(self.cfg,walk=s,trim=trim))
                    A = by_enumeration(n,self.edges,1,trim)
                    C = by_enumeration(n,self.edges,s,trim)/F.mu**s
                    t = F.t
                    H = (I-t*A+t*t*(np.diag(A.sum(axis=1))-I))/(1-t*t)
                    if 0 < lam < 1:
                        H += (12*t-1)/n
                    M = C@H@C
                    np.testing.assert_allclose(F.apply(I),M,atol=1e-13)
                    np.testing.assert_allclose(F.apply(I),F.apply(I).T,atol=1e-13)
                    self.assertLessEqual(np.linalg.norm(M,2)+F.g+self.cfg.penalty,
                                         F.upper_bound()+1.e-10)

    def test_walk_to_edge_identity(self):
        n, d = self.n, 12.
        i, j = self.edges.reshape(-1), self.edges[:, ::-1].reshape(-1)
        B = ((j[:,None] == i[None,:]) & (i[:,None] != j[None,:])).astype(float)
        T = self.rng.normal(size=(n,2))/np.sqrt(n)
        for lam in (.7,-.5):
            mu = d*lam
            U = T[j]/np.sqrt(d)
            for s in range(1,5):
                old, U = U, B@U/mu
                Z = by_enumeration(n,self.edges,s,n)@T/mu**s
                reverse = np.arange(len(i))^1
                np.testing.assert_allclose(mu*Z[j]/np.sqrt(d),
                                           mu*U+old[reverse],atol=2.e-14)
                lift = mu*(mu*Z[j]-Z[i])/(np.sqrt(d)*(mu*mu-1))
                diff = old-U
                np.testing.assert_allclose(lift-U,(mu*diff[reverse]-diff)/(mu*mu-1),
                                           atol=2.e-14)

    def test_center_and_cutoff(self):
        F = Form(self.n,self.edges,3,12,1.,replace(self.cfg,lift_cut=4))
        V = np.linalg.qr(self.rng.normal(size=(self.n,3)))[0]
        Y = F.lift(V)
        np.testing.assert_allclose(Y.T@Y,np.eye(2),atol=2e-12)
        np.testing.assert_allclose(Y.sum(axis=0),0.,atol=2e-12)
        high = (F.raw_degree[F.heads] > 4) | (F.raw_degree[F.tails] > 4)
        self.assertTrue(high.any())
        np.testing.assert_allclose(Y[high],0.,atol=2e-12)

    def test_polynomials(self):
        n = 16
        U = np.linalg.qr(self.rng.normal(size=(n,n)))[0]
        X = self.rng.normal(size=(n,3))
        for upper, scale in ((3.,1.5),(25.,16.5)):
            eig = np.linspace(-.8,upper,n)
            A = (U*eig)@U.T
            truth = U @ (np.exp(-scale*(eig+1))[:,None]*(U.T@X))
            result = _cheb_action(lambda x:A@x,X,scale,1.,140,upper)
            np.testing.assert_allclose(result,truth,atol=5.e-12)
            if scale < 2:
                result = _exp_action(lambda x:A@x,X,scale,1.,60)
                np.testing.assert_allclose(result*np.exp(-2.*scale),truth,atol=5.e-12)

    def test_sketch(self):
        F = Form(self.n,self.edges,3,12,.7,self.cfg)
        prev = np.linalg.qr(self.rng.normal(size=(self.n,2)))[0]
        U = _sketch(F,prev,self.rng)
        np.testing.assert_allclose(np.trace(U@U.T),1.,atol=1e-13)
        y = _extract(U,prev)
        np.testing.assert_allclose(prev.T@y,0.,atol=1e-13)
        np.testing.assert_allclose(y@y,1.,atol=1e-13)

    def test_selection(self):
        for q in (3,4,5):
            k = 7
            n = q*k
            e = np.array([pair for j in range(q)
                          for pair in combinations(range(j*k,(j+1)*k),2)])
            # K_k blocks have the same NB eigenvalue. Give each directed row
            # the exact simplex contrast, then rotate in the contrast space.
            V = simplex(q)
            R = np.linalg.qr(self.rng.normal(size=(q-1,q-1)))[0]
            E = V[e.reshape(-1)//k]@R*np.sqrt((q-1)/len(e.flatten()))
            Y, omit, sep = choose_eigenvectors(n,e,E,k-1,.9)
            all_pairs = [(i,j) for i in range(q) for j in range(i)]
            exact = [min(np.linalg.norm(np.delete((V[i]-V[j])@R,a))
                         for i,j in all_pairs) for a in range(q-1)]
            np.testing.assert_allclose(sep,exact,atol=1.e-12)
            self.assertEqual(omit,int(np.argmax(exact)))
            np.testing.assert_allclose(Y.T@Y,np.eye(q-2),atol=1.e-12)
            np.testing.assert_allclose(Y.T@E[:,omit],0.,atol=1.e-12)

    def test_smoke_graph_only(self):
        n,d,lam,q = 550,15.,.78,3
        labels,edges = simulate(n,q,d,lam,self.rng)
        e,_ = add_hub(n,edges,self.rng)
        cfg = Settings(rounds=8,order=55,width=5,rate=2.)
        Y = estimate_frame(n,e,q,d,lam,settings=cfg,seed=327)
        np.testing.assert_allclose(Y.T@Y,np.eye(q-1),atol=1e-12)
        y = robust_bp(n,e,Y,d,lam,4,seed=329)
        self.assertGreater(acc(labels,y,q),.8)


if __name__ == "__main__":
    unittest.main()
