"""Synthetic-only checks for the V7 ordinary operator and source objective."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP.parents[1]), str(EXP)]

import numpy as np
from scipy import sparse
from scipy.special import expit

from src import propagation, solver
from src.legacy import adapt, ft


class Diffusion(unittest.TestCase):
    def test_path_adjoint(self):
        W = np.array([[0., 1., 0.], [1., 0., 1.], [0., 1., 0.]])
        op = propagation.Operator(W, 1.)
        x = np.array([0., 1., 0.])
        np.testing.assert_allclose(op.forward(x), [1/3, 2/3, 1/3], atol=1e-11, rtol=0)
        np.testing.assert_allclose(op.transpose(x), [1/6, 2/3, 1/6], atol=1e-11, rtol=0)

    def test_dense_transpose_and_isolates(self):
        rng = np.random.default_rng(8173)
        for i in range(60):
            n = 1 + i % 13
            upper = np.triu(rng.uniform(size=(n, n)), 1)
            upper[upper < .4] = 0.
            upper[:, -1] = 0.
            W = upper + upper.T
            gamma = (0., .25, 1., 3.)[i % 4]
            op = propagation.Operator(W, gamma)
            degree = W.sum(axis=1)
            transition = np.divide(W, degree[:, None], out=np.eye(n), where=degree[:, None] > 0.)
            matrix = (1. + gamma) * np.eye(n) - gamma * transition
            x, y = rng.normal(size=(2, n))
            forward, transpose = op.forward(x), op.transpose(y)
            np.testing.assert_allclose(forward, np.linalg.solve(matrix, x), atol=2e-11, rtol=0.)
            np.testing.assert_allclose(transpose, np.linalg.solve(matrix.T, y), atol=2e-11, rtol=0.)
            self.assertAlmostEqual(x @ transpose, forward @ y, places=9)
            self.assertLessEqual(np.linalg.norm(matrix.T @ transpose-y, 1),
                                 1.01e-12 * max(1., np.linalg.norm(y, 1)))
            self.assertEqual(forward[-1], x[-1])
            self.assertEqual(transpose[-1], y[-1])

    def test_ordinary_anchor(self):
        rng = np.random.default_rng(9)
        n = 21
        B = ft.sym(rng.normal(size=(9, 32, 32)))
        c = rng.normal(size=(n, 4752))
        t = ft.unit(rng.normal(size=(n, 4, 512))).reshape(n, -1)
        ids = np.arange(n, dtype=np.int64)
        base, delta = rng.normal(size=(2, n))
        op = propagation.build(ids, t, c, B, base)
        relation, _ = adapt.bridge(c, B)
        relation /= np.sqrt(1. + np.sum(relation ** 2, axis=1, keepdims=True))
        top = adapt.neighbors(ft.unit(np.hstack((t, relation))), ids)
        W = adapt.affinity(top, 10)
        degree = np.asarray(W.sum(axis=1)).ravel()
        ray = adapt.rayleigh(W, base, degree)
        gamma = np.clip(2 * ray / max(1. - .5 * ray, .25), 0., 3.)
        expected, _, _ = adapt.solve(W, degree, base, np.zeros((n, 1)), np.array([gamma]))
        np.testing.assert_array_equal(op.forward(base), expected[:, 0])
        np.testing.assert_allclose(op.forward(base + delta) - op.forward(base), op.forward(delta),
                                   rtol=0., atol=5e-11)
        self.assertEqual(op.gamma, gamma)
        self.assertEqual(propagation.build(ids, t, c, B, np.zeros(n)).gamma, 0.)
        self.assertLessEqual(op.diagnostics()['residual'], 1e-12)
        self.assertRaises(ValueError, op.forward, np.full(n, np.nan))


class SourceSolver(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(47)
        n = 39
        self.J = rng.normal(size=(n, 15, 6))
        self.J[:, 2] = 0.  # unobserved role pair
        self.C = rng.normal(size=(n, 6, 8))
        self.H = self.J @ self.C
        self.active = rng.integers(1, 10, size=n)
        self.phi = rng.normal(size=(n, 4098)) / 8.
        self.f0 = rng.normal(size=n)
        self.y = np.arange(n) % 2
        upper = np.triu(rng.uniform(size=(n, n)), 1)
        upper[upper < .88] = 0.
        self.op = propagation.Operator(upper + upper.T, 2.)

    def test_scale_directions_and_delivery(self):
        for direction in (0., .5):
            for fitting in (0., .5):
                Q, weights, info = solver.fit(
                    self.J, self.C, self.active, self.phi, self.f0, self.y, self.op,
                    direction_prop_weight=direction, fit_prop_weight=fitting)
                self.assertEqual(Q.shape, (15, 2))
                np.testing.assert_array_equal(Q[2], 0.)
                np.testing.assert_allclose(Q.T @ Q, np.eye(2), atol=1e-12)
                scale = np.median(self.active) / 2
                beta = scale * np.sqrt((1 + np.var(self.phi[:, :4096], axis=0).sum()/4) /
                                       (1 + np.var(self.H * scale, axis=0).sum()))
                self.assertAlmostEqual(beta, info['beta'], places=12)
                error = (1. - direction) * (self.y - expit(self.f0))
                error += direction * self.op.transpose(self.y - expit(self.op.forward(self.f0)))
                signal = np.einsum('n,npd->pd', error, self.H)
                vectors, _, _ = np.linalg.svd(signal, full_matrices=False)
                reference = vectors[:, :2]
                np.testing.assert_allclose(Q @ Q.T, reference @ reference.T, atol=1e-11)
                pred = solver.correction(self.J, self.C, Q, weights)
                reference = np.einsum('pd,npd->n', Q @ weights, self.H)
                np.testing.assert_allclose(pred, reference, atol=1e-11)
                f = self.f0 + pred
                error = (1. - fitting) * (expit(f) - self.y)
                error += fitting * self.op.transpose(expit(self.op.forward(f)) - self.y)
                gradient = beta * Q.T @ np.einsum('n,npd->pd', error, self.H) + 4. * weights / beta
                self.assertLessEqual(np.max(np.abs(gradient)), info['grad_tol'] + 1e-11)
                self.assertLess(info['objective'], info['objective_initial'])

    def test_full_rank_adjoint_gradient_and_hessian(self):
        rng = np.random.default_rng(8)
        design = solver.Design(self.J, self.C, np.eye(15), .4)
        self.assertIsNone(design.matrix)
        objective = solver.Objective(design, self.op, self.f0, self.y, 4., .5)
        u, v = rng.normal(size=(2, design.width)) * .1
        np.testing.assert_allclose(design.apply(u), .4 * self.H.reshape(len(self.y), -1) @ u,
                                   atol=1e-12)
        self.assertAlmostEqual(self.f0 @ design.apply(u), design.transpose(self.f0) @ u, places=11)
        step = 1e-5
        _, gradient = objective(u)
        plus, gp = objective(u + step*v)
        minus, gm = objective(u - step*v)
        self.assertAlmostEqual((plus - minus) / (2*step), gradient @ v, delta=1e-7)
        np.testing.assert_allclose(objective.hessian(u) @ v, (gp - gm) / (2*step),
                                   atol=2e-7, rtol=1e-7)
        self.assertGreaterEqual(v @ (objective.hessian(u) @ v), 4. * (v @ v) - 1e-10)

    def test_controls_ties_and_zero_support(self):
        tied = solver._leading(np.array([3., 3., 3.]), np.eye(3)[:, ::-1], 2)
        np.testing.assert_array_equal(tied, np.eye(3)[:, :2])
        for variant in ('gradient', 'variance_Q'):
            Q, u, log = solver.fit(np.zeros_like(self.J), self.C, self.active, self.phi,
                                   self.f0, self.y, self.op, feature=variant)
            self.assertEqual(Q.shape, (15, 0))
            self.assertEqual(log['method'], 'rank_zero')
            np.testing.assert_array_equal(solver.correction(self.J, self.C, Q, u), 0.)
        _, signal, scatter = solver._statistics(self.J, self.C, self.f0, True)
        centered = self.H - self.H.mean(axis=0)
        np.testing.assert_allclose(scatter, np.einsum('npd,nqd->pq', centered, centered), atol=1e-10)
        variance = solver._basis(signal, scatter, 'variance_Q', 2, 1)
        np.testing.assert_array_equal(variance[2], 0.)
        random = solver._basis(signal, None, 'random_Q', 2, 1)
        np.testing.assert_array_equal(random, solver._basis(signal, None, 'random_Q', 2, 1))
        np.testing.assert_allclose(random.T @ random, np.eye(2), atol=1e-12)
        np.testing.assert_array_equal(solver._basis(signal, None, 'full_I15', 2, 1), np.eye(15))

    def test_verified_newton_recovery(self):
        design = solver.Design(self.J, self.C, np.eye(15)[:, :1], .2)
        objective = solver.Objective(design, self.op, self.f0, self.y, 4., .5)
        with patch.object(solver, 'minimize') as initial:
            initial.return_value.x = np.zeros(design.width)
            initial.return_value.nit = 1
            u, evidence = solver._minimize(objective)
        self.assertEqual(evidence['method'], 'lbfgs+newton_cg')
        self.assertGreater(evidence['newton_iterations'], 0)
        self.assertLessEqual(np.max(np.abs(objective(u)[1])), evidence['grad_tol'])
        with patch.object(solver, 'cg', return_value=(np.zeros_like(u), -1)):
            self.assertRaises(ArithmeticError, solver._newton, objective, np.zeros_like(u), 1e-7)

    @staticmethod
    def _scalar(column, W, f0, y, weight=.5):
        design = solver.Design(np.ones((len(column), 1, 1)), np.array(column)[:, None, None],
                               np.eye(1), 1.)
        return solver.Objective(design, propagation.Operator(W, 3.), np.array(f0),
                                np.array(y), 1., weight)

    def test_logistic_change_across_tails_and_tiny_steps(self):
        tiny = 2. ** -60
        z = np.array([0., 2., -2., 1e16, 1000., -1000., -1000., 1., 2.])
        d = np.array([tiny, -tiny, tiny, 1., -1500., 1100., -1000., .5, -.5])
        expected = np.array([tiny / 2., -tiny * expit(2.), tiny * expit(-2.), 1.,
                             -1000., 100., 0., np.logaddexp(0., 1.5) - np.logaddexp(0., 1.),
                             np.logaddexp(0., 1.5) - np.logaddexp(0., 2.)])
        np.testing.assert_allclose(solver._logistic_change(z, d), expected, atol=0., rtol=1e-14)

    def test_tiny_direction_against_dense_diffusion(self):
        W = np.array([[0., 1., 0., 0.], [1., 0., 1., 0.],
                      [0., 1., 0., 0.], [0., 0., 0., 0.]])
        column = np.array([0., 1., 0., -.2])
        T = np.divide(W, W.sum(1)[:, None], out=np.eye(4), where=W.sum(1)[:, None] > 0.)
        diffused = np.linalg.solve(4. * np.eye(4) - 3. * T, column)
        sign = np.array([1., -1., 1., -1.])
        u, step = np.zeros(1), np.array([2. ** -60])
        for weight in (0., .5):
            obj = self._scalar(column, W, np.zeros(4), [0, 1, 0, 1], weight)
            slope = .5 * sign @ ((1. - weight) * column + weight * diffused)
            hessian = 1. + .25 * ((1. - weight) * (column @ column)
                                    + weight * (diffused @ diffused))
            self.assertEqual(obj(u + step)[0], obj(u)[0])
            np.testing.assert_allclose(obj.loss_change(u, step), slope * step[0],
                                       atol=0., rtol=2e-11)
            np.testing.assert_allclose(obj.hessian(u) @ step, hessian * step,
                                       atol=0., rtol=2e-11)

    def test_newton_crosses_jacobi_stopping_boundary(self):
        # Alternating scores put the initial Jacobi update immediately below
        # 1e-12. Even the last halved trial crosses this stopping boundary.
        c = (1. - 1e-12) * 1e-12 / 1.5
        obj = self._scalar([3e-7, -3e-7], [[0., 1.], [1., 0.]], [c, -c], [1, 0])
        start = np.zeros(1)
        initial, gradient = obj(start)
        self.assertGreater(abs(gradient[0]), 1e-7)
        with patch.object(solver, 'minimize') as lbfgs:
            lbfgs.return_value.x = start
            lbfgs.return_value.nit = 1
            u, evidence = solver._minimize(obj)
        for halving in range(31):
            trial = u * 2. ** -halving
            self.assertGreater(obj(trial)[0] - initial, 32 * np.finfo(float).eps * initial)
            self.assertLess(obj.loss_change(start, trial), 0.)
        self.assertEqual(evidence['newton_iterations'], 1)
        self.assertLessEqual(abs(obj(u)[1][0]), evidence['grad_tol'])
        self.assertLessEqual(obj(u)[0], initial + 1e-12 * initial)

    def test_newton_rejects_rounded_uphill_trial(self):
        # All three totals round to the same value. A threefold overshoot
        # increases loss, whereas one halving gives genuine sufficient descent.
        obj = self._scalar([8., 8., 0.], np.zeros((3, 3)), [0., 0., 1e6], [0, 1, 0])
        start = np.array([4e-9])
        self.assertEqual(obj(start)[0], obj(-2. * start)[0])
        self.assertEqual(obj(start)[0], obj(-.5 * start)[0])
        self.assertGreater(obj.loss_change(start, -3. * start), 0.)
        with patch.object(solver, 'cg', return_value=(-3. * start, 0)):
            u, steps = solver._newton(obj, start, 1e-7)
        self.assertEqual(steps, 1)
        np.testing.assert_allclose(u, -.5 * start, rtol=1e-14, atol=0.)
        self.assertLessEqual(abs(obj(u)[1][0]), 1e-7)

    def test_exhausted_search_and_gradient_budget_fail_closed(self):
        obj = self._scalar([1., -1.], np.zeros((2, 2)), np.zeros(2), [1, 0], 0.)
        with patch.object(obj, 'loss_change', return_value=1.) as difference:
            with self.assertRaisesRegex(ArithmeticError, 'Armijo.*grad_inf=.*grad_tol=.*'
                                        'halvings=30 change=.*bound='):
                solver._newton(obj, np.zeros(1), 1e-7)
            self.assertEqual(difference.call_count, 31)
        with patch.object(solver, 'cg', return_value=(np.array([1e-8]), 0)) as cg:
            with self.assertRaisesRegex(ArithmeticError, 'gradient tolerance.*newton=30'):
                solver._newton(obj, np.zeros(1), 1e-7)
            self.assertEqual(cg.call_count, 30)
            self.assertEqual(cg.call_args.kwargs['maxiter'], 200)


if __name__ == '__main__':
    unittest.main(verbosity=2)
