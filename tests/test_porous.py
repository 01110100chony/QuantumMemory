"""Checks for the slab model, discoverable by pytest and the standard library."""

import unittest

import numpy as np
from numpy.polynomial import Polynomial

from qmb.porous import power_series_coefficients, reference_profile, surface_normalized_polynomial


class TestPorousSlab(unittest.TestCase):
    def test_boundary_conditions_and_quartic_residual(self):
        polynomial = surface_normalized_polynomial(0.5, 1.0, 4)
        np.testing.assert_allclose(polynomial.coef, np.array([48, 0, 24, -8, 5]) / 69)
        self.assertEqual(polynomial.deriv()(0), 0)
        self.assertAlmostEqual(polynomial(1), 1)
        residual = Polynomial([1, 0.5]) * polynomial.deriv(2) + 0.5 * polynomial.deriv() - polynomial
        np.testing.assert_allclose(residual.coef, np.array([0, 0, 0, 48, -5]) / 69, atol=1e-14)

    def test_recurrence_matches_independent_flux_integration(self):
        xi = np.linspace(0, 1, 101)
        for alpha, phi in [(0.25, 0.5), (0.5, 1), (0.75, 2)]:
            with self.subTest(alpha=alpha, phi=phi):
                values, slopes = reference_profile(alpha, phi, xi)
                self.assertEqual(slopes[0], 0)
                self.assertAlmostEqual(values[-1], 1)
                self.assertTrue(np.all(np.diff(values) > 0))
                self.assertTrue(np.all((values > 0) & (values <= 1 + 1e-13)))
                np.testing.assert_allclose(surface_normalized_polynomial(alpha, phi, 100)(xi),
                                           values, atol=1e-10, rtol=0)

    def test_constant_diffusivity_and_no_reaction_limits(self):
        xi = np.linspace(0, 1, 17)
        for alpha, phi in [(0, 2), (0.5, 0)]:
            with self.subTest(alpha=alpha, phi=phi):
                expected = np.cosh(phi * xi) / np.cosh(phi)
                np.testing.assert_allclose(reference_profile(alpha, phi, xi)[0], expected, atol=1e-10, rtol=0)
                np.testing.assert_allclose(surface_normalized_polynomial(alpha, phi, 40)(xi), expected,
                                           atol=1e-12, rtol=0)

    def test_high_order_series_residual_cancelled_below_truncated_orders(self):
        polynomial = Polynomial(power_series_coefficients(0.4, 1.8, 12))
        residual = Polynomial([1, 0.4]) * polynomial.deriv(2) + 0.4 * polynomial.deriv() - 1.8**2 * polynomial
        np.testing.assert_allclose(residual.coef[:11], 0, atol=1e-13)
