"""Analytical residuals, independent integrations and physical limits."""

import unittest

import numpy as np
from numpy.testing import assert_allclose
import sympy as sp

from qmb.model import (
    bloch_exact, bloch_numeric, echo_exact, echo_numeric,
    protocol_probability, ramsey_e_fold,
)


def density(state):
    x, y, z = state
    return np.array([[1 + z, x - 1j * y], [x + 1j * y, 1 - z]]) / 2


class BlochTests(unittest.TestCase):
    def setUp(self):
        self.g1 = 1 / 200e-6
        self.g2 = 1 / 150e-6
        self.delta = 2 * np.pi * 20e3
        self.rates = self.g1, self.g2, self.delta

    def test_symbolic_residual_and_initial_conditions(self):
        t, g1, g2, d, x0, y0, z0 = sp.symbols("t g1 g2 d x0 y0 z0", real=True)
        x = sp.exp(-g2*t) * (x0*sp.cos(d*t) - y0*sp.sin(d*t))
        y = sp.exp(-g2*t) * (x0*sp.sin(d*t) + y0*sp.cos(d*t))
        z = 1 + (z0-1)*sp.exp(-g1*t)
        residuals = [x.diff(t) + g2*x + d*y, y.diff(t) - d*x + g2*y, z.diff(t) - g1*(1-z)]
        self.assertTrue(all(sp.simplify(err) == 0 for err in residuals))
        self.assertEqual([val.subs(t, 0) for val in (x, y, z)], [x0, y0, z0])

    def test_ode_echo_and_free_for_general_initial_state(self):
        t = np.array([1, 120, 0, 21, 60, 120, 400]) * 1e-6
        state = [-.4, .3, -.8]
        for exact, numerical in [(bloch_exact, bloch_numeric), (echo_exact, echo_numeric)]:
            assert_allclose(exact(t, state, *self.rates), numerical(t, state, *self.rates),
                            rtol=0, atol=3e-11)

    def test_echo_conjugates_transverse_state_and_adds_pulse_energy(self):
        state = [.3, -.1, .7]
        t = 52e-6
        first = bloch_exact(t / 2, state, *self.rates)[0]
        jumped = first * [1, -1, -1]
        # Dimensionless energy in units of the excitation energy.
        self.assertAlmostEqual((1-jumped[2])/2 - (1-first[2])/2, first[2])
        second = bloch_exact(t / 2, jumped, *self.rates)
        assert_allclose(second, echo_exact(t, state, *self.rates), atol=2e-15)
        assert_allclose(echo_exact(0, state, *self.rates)[0], np.array(state)*[1,-1,-1])

    def test_trace_eigenvalues_and_observables(self):
        rng = np.random.default_rng(991)
        t = np.linspace(0, 800e-6, 13)
        for _ in range(25):
            state = rng.normal(size=3)
            state /= np.linalg.norm(state)
            for evolution in [bloch_exact, echo_exact]:
                for r in evolution(t, state, *self.rates):
                    rho = density(r)
                    assert_allclose(rho, rho.conj().T)
                    self.assertAlmostEqual(rho.trace(), 1)
                    self.assertGreaterEqual(np.linalg.eigvalsh(rho).min(), -1e-14)
                    np.testing.assert_allclose(rho[0, 0] + rho[1, 1], 1)
        for protocol in ["t1", "ramsey", "echo"]:
            p = protocol_probability(protocol,t,1/self.g1,1/self.g2,self.delta,12500,10000)
            self.assertAlmostEqual(p[0], 1)
            self.assertTrue(np.all((0 <= p) & (p <= 1)))

    def test_noiseless_rotations_and_zero_detuning(self):
        t = np.linspace(0, 240e-6, 17)
        r0 = [.3, .1, -.8]
        rotations = bloch_exact(t, r0, 0, 0, self.delta)
        assert_allclose(np.linalg.norm(rotations,axis=1), np.linalg.norm(r0))
        unrotated = bloch_exact(t,r0,self.g1,self.g2,0)
        assert_allclose(unrotated[:,:2], np.exp(-self.g2*t[:,None])*r0[:2])
        assert_allclose(bloch_exact([0, 10], [0,0,1], *self.rates), [[0,0,1],[0,0,1]])
        assert_allclose(bloch_exact([0, 10], [0,0,-1], *self.rates), [[0,0,-1],[0,0,1]])
        assert_allclose(bloch_exact(0,r0,*self.rates), [r0])

    def test_ramsey_analysis_phase_by_independent_matrix_readout(self):
        t, f_ref = 29e-6, 5800
        phase = 2*np.pi*f_ref*t
        h = np.array([[1, 1], [1, -1]])/np.sqrt(2)
        rz = np.diag(np.exp(1j * np.array([-1, 1]) * phase/2))
        r = bloch_numeric(t,[1,0,0],*self.rates)[0]
        read = h @ rz
        p0 = (read @ density(r) @ read.conj().T)[0, 0].real
        predicted = protocol_probability("ramsey",t,1/self.g1,1/self.g2,self.delta,0,f_ref)
        assert_allclose(predicted,p0,rtol=0,atol=1e-12)

    def test_ensemble_quasistatic_phase_and_e_fold_time(self):
        # Direct quadrature over shot-to-shot Gaussian detuning.
        nodes, weights = np.polynomial.hermite.hermgauss(28)
        sigma, t = 2*np.pi*2000, 100e-6
        detunings = self.delta + np.sqrt(2)*sigma*nodes
        for protocol, evolve in [("echo",echo_exact),("ramsey",bloch_exact)]:
            ensemble = np.array([evolve(t,[1,0,0],self.g1,self.g2,d)[0,0] for d in detunings])
            p0 = (1 + np.dot(weights, ensemble)/np.sqrt(np.pi))/2
            prediction = protocol_probability(protocol,t,1/self.g1,1/self.g2,self.delta,sigma)
            assert_allclose(prediction,p0,atol=2e-14)
        star = ramsey_e_fold(1/self.g2,sigma)
        self.assertAlmostEqual(self.g2*star + .5*(sigma*star)**2, 1.)
        self.assertAlmostEqual(ramsey_e_fold(1/self.g2,0), 1/self.g2)
        self.assertLess(star, 1/self.g2)
        assert_allclose(protocol_probability("ramsey",t,1/self.g1,1/self.g2),
                        protocol_probability("echo",t,1/self.g1,1/self.g2))

    def test_invalid_rates_inputs_and_units(self):
        for rates in [(-1,1,0), (4,1,0), (1,2,np.inf)]:
            with self.assertRaises(ValueError):
                bloch_exact(1,[0,0,1],*rates)
        for state in ([2,0,0],[0,0],[np.nan,0,1]):
            with self.assertRaises(ValueError):
                bloch_numeric(0,state,*self.rates)
        for t in ([-1],[0,np.inf],[[0]]):
            with self.assertRaises(ValueError):
                echo_exact(t,[0,0,1],*self.rates)
        for t1,t2,sigma in [(1,2.01,0), (0,2,0), (1,1,-2)]:
            with self.assertRaises(ValueError):
                protocol_probability("ramsey",0,t1,t2,0,sigma)
        # After half a reference period, the projection lies below 1/2.
        p = protocol_probability("ramsey",50e-6,200e-6,150e-6,reference_hz=10e3)
        assert_allclose(p, (1-np.exp(-1/3))/2)
