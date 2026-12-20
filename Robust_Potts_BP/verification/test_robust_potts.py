"""Reproducible local consistency tests. Run with python3 test_robust_potts.py."""
from itertools import permutations, product, combinations
from math import factorial
import unittest

import numpy as np

from scalar_potts import (reference_score, _branch_coefficients, _interpolation,
                          _node_polynomial, _min_coefficient, _leave_one_out,
                          _tail, scalar_probabilities, scalar_bp)
from robust_potts import (direct_rounding, estimate_parameters, simplex, simplex_probabilities,
                          _pair_statistic, _distinct_tensor, _orientation, _log_kernel,
                          bp_log_scores, robust_bp, rounding_probabilities,
                          trim_vertex_edits)


class PostprocessingTests(unittest.TestCase):
    def test_trim_vertex_edits(self):
        # A dense set of added edges touches only vertices 0,1,2.
        n, D = 51, 3
        edges = np.array([(i, i+1) for i in range(3, n-1)]
                         + [(i, j) for i in range(3) for j in range(i+1, n)])
        raw = np.random.default_rng(13).normal(size=(2*len(edges), 3))
        Y, _ = np.linalg.qr(raw)
        remaining, X, removed = trim_vertex_edits(n, edges, Y, cutoff=D)
        self.assertTrue(removed[:3].all())
        self.assertLessEqual(removed.sum(), (D+2)*3)
        self.assertLessEqual(np.bincount(remaining.ravel()).max(), D)
        keep = ~removed[edges].any(axis=1)
        np.testing.assert_array_equal(remaining, edges[keep])
        np.testing.assert_allclose(X.T @ X, np.eye(3), atol=1e-14)
        sub = Y[np.repeat(keep, 2)]
        Q, _ = np.linalg.qr(sub)
        np.testing.assert_allclose(X @ X.T, Q @ Q.T, atol=1e-14)
        np.testing.assert_allclose(X.T @ sub, sub.T @ X, atol=1e-14)
        self.assertTrue(np.all(np.linalg.eigvalsh(X.T @ sub) > 0))
        sparse, frame, mask = trim_vertex_edits(n, remaining, cutoff=D)
        np.testing.assert_array_equal(sparse, remaining)
        self.assertIsNone(frame)
        self.assertFalse(mask.any())
        with self.assertRaisesRegex(ValueError, "rank"):
            trim_vertex_edits(5, np.array([(0, j) for j in range(1, 5)]),
                              np.eye(8, 2), cutoff=3)

    def test_orientation(self):
        rng = np.random.default_rng(5234)
        for q in (3, 4, 5, 8, 12):
            r = q - 1
            vertices = simplex(q)
            self.assertTrue(np.allclose(vertices @ vertices.T,
                                        (q * np.eye(q) - 1) / r))
            for sign in (-1, 1):
                O, _ = np.linalg.qr(rng.normal(size=(r, r)))
                O[0] *= sign
                points = vertices @ O.T
                tensor = np.einsum("ij,ik,il->jkl", points, points, points) / q
                self.assertAlmostEqual(np.linalg.norm(tensor)**2, (q-2) / r**2)
                found, gap = _orientation(tensor, vertices)
                dots = points @ found @ vertices.T
                self.assertGreater(gap, 0)
                self.assertTrue(np.allclose(dots.max(axis=1), 1, atol=1e-10))
                self.assertEqual(len(set(dots.argmax(axis=1))), q)

    def test_distance_rule(self):
        rng = np.random.default_rng(666)
        for q in (3, 4, 5, 12, 30):
            v = simplex(q)
            a = np.vstack([v, np.zeros_like(v), rng.normal(size=(1000, q-1))
                           * np.geomspace(.001, 20., 1000)[:, None]])
            rows = simplex_probabilities(a, v)
            np.testing.assert_allclose(rows[:q], np.eye(q), atol=1e-14)
            np.testing.assert_allclose(rows[q:2*q], 1/q, atol=1e-14)
            np.testing.assert_allclose(rows.sum(axis=1), 1.)
            self.assertTrue(np.all(rows >= 0.))
            direct = np.stack([np.sum((a-u)**2, axis=1) for u in v], axis=1)
            self.assertTrue(np.all(rows >= 1 - (q-1)/q * direct - 1e-14))
            # An erasure experiment saturates the moment guarantee. Reports
            # with mean v_i have norm-squared moment S = 1 / gamma.
            gamma = .67
            expected = gamma * rows[:q] + (1-gamma) * rows[q:2*q]
            np.testing.assert_allclose(expected, gamma*np.eye(q)+(1-gamma)/q)
            np.testing.assert_allclose(simplex_probabilities(1e120*v, v), 1/q)

    def test_pairs(self):
        rng = np.random.default_rng(354)
        sizes = np.array([0, 1, 2, 3, 5, 9])
        tails = np.repeat(np.arange(len(sizes)), sizes)
        h = rng.normal(size=(len(tails), 3))
        result = _pair_statistic(len(sizes), tails, h)
        direct = sum(sum(a @ b for a,b in permutations(h[tails == i], 2))
                     / (k * (k-1)) for i,k in enumerate(sizes) if k >= 2)
        self.assertAlmostEqual(result, direct / len(sizes))

    def test_parameter_inversion(self):
        rng = np.random.default_rng(533)
        n = 24
        for q, d, lam in [(3, 8, -.5), (4, 15, -.30), (3, 9, .8), (5, 8, 1.)]:
            # Populate the even and odd reversal sectors with orthonormal
            # columns whose signed energy difference is lam - 1/(d*lam).
            r = q-1
            m = n*d//2
            c = lam - 1/(d*lam)
            V = np.linalg.qr(rng.normal(size=(m, r)))[0]
            W = np.linalg.qr(rng.normal(size=(m, r)))[0]
            plus = np.sqrt(1+c) * V / 2
            minus = np.sqrt(1-c) * W / 2
            Y = np.empty((2*m, r))
            Y[::2] = plus + minus
            Y[1::2] = plus - minus
            rotation = np.linalg.qr(rng.normal(size=(r, r)))[0]
            np.testing.assert_allclose(estimate_parameters(n, Y @ rotation),
                                       [d, lam], atol=1e-14)

    def test_triples(self):
        rng = np.random.default_rng(5342)
        sizes = np.array([0, 1, 2, 3, 4, 8])
        tails = np.repeat(np.arange(len(sizes)), sizes)
        h = rng.normal(size=(len(tails), 4))
        tensor = _distinct_tensor(len(sizes), tails, h)
        direct = np.zeros_like(tensor)
        for i, k in enumerate(sizes):
            if k < 3:
                continue
            for a, b, c in permutations(h[tails == i], 3):
                direct += (np.einsum("i,j,k->ijk", a, b, c)
                           * factorial(k - 3) / factorial(k) / len(sizes))
        np.testing.assert_allclose(tensor, direct, atol=1e-13)

    def test_kernel(self):
        rng = np.random.default_rng(338)
        for q in (3, 4, 7):
            p = rng.dirichlet(np.ones(q), size=25)
            for lam in (-1/(q-1), -1/(2*q), 0., .3, 1.):
                actual = np.exp(_log_kernel(np.log(p), lam))
                np.testing.assert_allclose(actual, 1 - lam + q*lam*p, atol=1e-14)
        near = np.array([[0., -1500., -1500.]])
        out = _log_kernel(near, -.5)
        self.assertAlmostEqual(out[0, 0], -1500. + np.log(3.))

    def test_depth_two_by_enumeration(self):
        # 0 has children 1,2. They have leaves (3,4) and (5), respectively.
        # Some edges are listed toward the root and others away from it.
        edges = np.array([[1, 0], [0, 2], [1, 3], [4, 1], [2, 5]])
        n = 7  # vertex 6 is isolated
        gamma = .37
        for q in (3, 4):
            tau = np.array([0, 2, 0, 2, 0, 1, 0, 1, 1, 2])
            reported = tau[[4, 7, 8]]
            for lam in (-1/(q-1), -.19, .65, 1.):
                score = bp_log_scores(n, edges, tau, q, lam, gamma, 2)
                np.testing.assert_allclose(score[6], 0.)
                K = (1-lam)/q + lam*np.eye(q)
                K0 = (1-gamma)/q + gamma*np.eye(q)
                posterior = np.zeros(q)
                for x in product(range(q), repeat=6):
                    weight = np.prod([K[x[i], x[j]] for i, j in edges])
                    posterior[x[0]] += weight * np.prod(
                        [K0[x[i], t] for i, t in zip((3, 4, 5), reported)])
                posterior /= posterior.sum()
                got = np.exp(score[0] - np.logaddexp.reduce(score[0]))
                np.testing.assert_allclose(got, posterior, atol=1e-14)
                one = bp_log_scores(n, edges, tau, q, lam, gamma, 1)
                direct = (K @ K0)[:, tau[1]] * (K @ K0)[:, tau[2]]
                np.testing.assert_allclose(np.exp(one[0])/np.exp(one[0]).sum(),
                                           direct/direct.sum(), atol=1e-14)

    def test_whole_procedure(self):
        rng = np.random.default_rng(527)
        edges = np.array([[i, j] for j in range(1, 11) for i in range(j)])
        for q, d, lam in [(3, 10, .8), (4, 18, -1/3), (5, 10, 1.)]:
            Y, _ = np.linalg.qr(rng.normal(size=(len(edges)*2, q-1)))
            laws, fit = rounding_probabilities(12, edges, Y, d, lam)
            np.testing.assert_allclose(laws.sum(1), 1.)
            self.assertTrue(np.all(laws >= 0))
            self.assertAlmostEqual(fit.gamma, 1-1/(d*lam**2))
            self.assertTrue(fit.gamma-1e-14 <= fit.xi <= 1)
            weak, old = rounding_probabilities(12, edges, Y, d, lam, linear=True)
            self.assertTrue(np.all(weak >= .5/q - 1e-14))
            self.assertAlmostEqual(old.gamma, (1-1/(d*lam**2))/(8*(q-1)))
            self.assertIsNone(old.xi)
            got = robust_bp(12, edges, Y, d, lam, 4, seed=143)
            self.assertTrue(np.all((got >= 0) & (got < q)))
            np.testing.assert_array_equal(got,
                robust_bp(12, edges, Y, d, lam, 4, seed=143))

    def test_deterministic_rounding(self):
        edges = np.array([[i, j] for j in range(1, 15) for i in range(j)])
        rng = np.random.default_rng(801)
        Y, _ = np.linalg.qr(rng.normal(size=(2*len(edges), 2)))
        laws, fit = rounding_probabilities(15, edges, Y, 11, .66)
        heads = edges[:, ::-1].reshape(-1)
        tau = np.array([np.searchsorted(law.cumsum(), (v + .5)/15, side="right")
                        for law, v in zip(laws, heads)])
        expected = bp_log_scores(15, edges, tau, 3, .66, fit.gamma, 2).argmax(1)
        for seed in (11, 87):
            got = robust_bp(15, edges, Y, 11, .66, 2, deterministic=True, seed=seed)
            np.testing.assert_array_equal(got, expected)


    def test_scalar_moments(self):
        rng = np.random.default_rng(135)
        # Star and two triangles. The list at each head excludes the tail.
        edges = np.array([[0, i] for i in range(1, 8)]+[[1, 2], [6, 7]])
        tails = edges.reshape(-1)
        h = rng.normal(size=len(tails))
        degrees = np.bincount(tails)
        c = _branch_coefficients(8, tails, h, 6)
        for u, k in enumerate(degrees):
            xs = h[tails == u]
            for j in range(7):
                expect = sum(np.prod(w) for w in combinations(xs, j))
                self.assertAlmostEqual(c[u, j], expect)
        for r in (2, 3, 5):
            p = _tail(2., r)
            self.assertAlmostEqual(p, 1-np.exp(-2)*sum(
                2**j/factorial(j) for j in range(r)))
            all_lists = _leave_one_out(c, degrees, tails, h, r, p)
            for row in range(len(tails)):
                others = h[(tails == tails[row ^ 1]) & (np.arange(len(h)) != (row ^ 1))]
                self.assertEqual(all_lists[row, 0], 1.)
                for j in range(1, r+1):
                    expect = (np.mean([np.prod(w) for w in combinations(others, j)]) / p
                              if len(others) >= r else 0.)
                    self.assertAlmostEqual(all_lists[row, j], expect)

    def test_scalar_calibration(self):
        rng = np.random.default_rng(76)
        for q in range(3, 7):
            nodes = np.linspace(-.4, .6, q)
            m = np.array([np.mean(nodes**k) for k in range(2*q-1)])
            coeff = _node_polynomial(m, q)
            np.testing.assert_allclose(np.sort(np.roots(coeff)), nodes, atol=1e-12)
            c = _interpolation(nodes)
            np.testing.assert_allclose(np.vander(nodes,increasing=True) @ c.T,
                                       np.eye(q), atol=1e-12)
            p = _tail(5., q-1)
            lo = _min_coefficient(c, 1.2, p)
            # The debiasing of short lists gives the identity channel in mean.
            full = np.vander(nodes, increasing=True)
            full[:, 1:] /= p
            np.testing.assert_allclose(p*full @ c.T+(1-p)*c[:, 0],
                                       np.eye(q), atol=1e-12)
            for _ in range(50):
                xs = rng.uniform(-1.2, 1.2, size=2*q)
                f = [1.] + [np.mean([np.prod(w) for w in combinations(xs,j)]) / p
                            for j in range(1,q)]
                self.assertTrue(np.min(c@f) >= lo-1e-10)

    def test_scalar_procedure(self):
        # Disjoint cliques at lambda=1 give controlled directions and high
        # degrees. This tests code identities, not asymptotic assumptions.
        for q in (3, 4):
            m = 20
            n = q*m
            d = m-1
            edges = np.array([(i*m+a, i*m+b) for i in range(q)
                              for a,b in combinations(range(m),2)])
            tails = edges.reshape(-1)
            frame = simplex(q)[tails//m] * np.sqrt((q-1)/len(tails))
            y = reference_score(n, edges, frame, d, 1.)
            self.assertAlmostEqual(y@y, 1.)
            for sign in (-1, 1):
                laws, fit = scalar_probabilities(n, edges, sign*y, q, d, 1., clip=1.1)
                self.assertGreater(fit.determinant, 0)
                self.assertGreater(np.diff(fit.nodes).min(), .2)
                self.assertTrue(np.all(laws > 0))
                np.testing.assert_allclose(laws.sum(1), 1.)
                first = scalar_bp(n, edges, sign*y, q, d, 1., 2, seed=10, clip=1.1)
                second = scalar_bp(n, edges, sign*y, q, d, 1., 2, seed=10, clip=1.1)
                np.testing.assert_array_equal(first, second)
            with self.assertRaises(ValueError):
                scalar_probabilities(n, edges, y, q, d, 1., clip=1.1, kappa=10.)
            out = direct_rounding(n, edges, frame, d, 1., seed=34)
            self.assertTrue(np.all((out >= 0) & (out < q)))

if __name__ == "__main__":
    unittest.main(verbosity=2)
