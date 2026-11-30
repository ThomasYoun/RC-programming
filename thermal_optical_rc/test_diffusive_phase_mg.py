"""Checks of finite-domain diffusion, matched optics and forecast causality."""
import unittest

import numpy as np
from scipy.fft import dctn, idctn

from diffusive_phase_mg import (
    FixedOpticalReadout, InsulatedPhaseSample, area_projection_matrix,
    free_forecast, project_area, reference_source_rate,
)
from diffusive_phase_verification import expand_slm_phase, field_for_slm_phase
from thermal_diffusion_2d import diffusivity_from_gaussian_diameter


ALPHA = diffusivity_from_gaussian_diameter(5.5, 63., 10., '1/e')


def small_sample():
    return InsulatedPhaseSample(128, 1000., 32, 600., ALPHA, workers=1)


class ProjectionTests(unittest.TestCase):
    def test_area_average_and_bounds(self):
        m = area_projection_matrix(np.arange(5.), np.array([0., 1.5, 4.]))
        self.assertTrue(np.allclose(m.dot(np.ones(4)), 1.))
        self.assertTrue(np.allclose(m.dot(np.array([0., 1., 2., 3.])), [1/3, 2.2]))
        self.assertTrue(np.allclose(project_area(m, np.ones((4, 4))), 1.))
        with self.assertRaises(ValueError):
            area_projection_matrix(np.arange(5.), [-1., 1.])

    def test_analytic_source_calibration(self):
        rate = reference_source_rate(ALPHA, 5.5, 20.)
        d = ALPHA*1e12
        peak = rate*(5.5**2)/(4*d)*np.log1p(4*d*.02/(5.5**2))
        self.assertAlmostEqual(peak, 2*np.pi, places=12)


class DiffusionTests(unittest.TestCase):
    def test_neumann_eigenmode_and_mean(self):
        sample = small_sample()
        n = sample.grid_size
        x = (np.arange(n)+.5)/n
        initial = 3. + np.cos(np.pi*2*x)[:, None]*np.cos(np.pi*3*x)[None, :]
        sample.restore(dctn(initial.astype(np.float32), type=2, norm='ortho'))
        sample.advance(0.)
        actual = idctn(sample.state, type=2, norm='ortho')
        factor = np.exp(-ALPHA*1e12*(np.pi/sample.sample_side_um)**2*(2**2+3**2)*.02)
        expected = 3.+factor*(initial-3.)
        self.assertTrue(np.allclose(actual, expected, atol=2e-6))
        self.assertAlmostEqual(float(actual.mean()), 3., places=5)

    def test_source_integral_and_encoder(self):
        sample = small_sample()
        integrals = sample.spots.sum(axis=(1, 2))*sample.dx_um**2
        expected = sample.source_rate*np.pi*sample.radius_um**2
        self.assertTrue(np.allclose(integrals, expected, rtol=2e-6))
        for u in [0., .25, .65, 1.]:
            phase, powers = sample.encoder.encode(u)
            self.assertTrue(np.array_equal(sample.logical_pattern(sample.rank(u)), phase/np.pi))
            self.assertTrue(np.allclose(powers, u*sample.logical_pattern(sample.rank(u)), atol=1e-7))

    def test_instant_matches_isolated_step_and_resets_history(self):
        sample = small_sample()
        sample.precompute_instant()
        rank, first = sample.advance(.65)
        rank2, instant = sample.instant(.65)
        self.assertEqual(rank, rank2)
        self.assertTrue(np.allclose(first, instant, atol=2e-5, rtol=2e-5))
        _, evolved = sample.advance(.65)
        _, still_instant = sample.instant(.65)
        self.assertTrue(np.array_equal(instant, still_instant))
        self.assertGreater(np.linalg.norm(evolved-first), 1.)


class OpticsAndForecastTests(unittest.TestCase):
    def test_fixed_scattering_matches_original_path(self):
        import torch
        torch.set_num_threads(1)
        sample = small_sample()
        optics = FixedOpticalReadout(sample, camera_shape=(8, 8))
        rank = sample.rank(.65)
        rng = np.random.default_rng(44)
        delta = rng.normal(size=(32, 32)).astype(np.float32)
        slm = expand_slm_phase(np.pi*sample.logical_pattern(rank), (32, 32))
        reference = abs(field_for_slm_phase(optics.optics, optics.background+delta, slm))**2
        self.assertTrue(np.allclose(optics.intensity(rank, delta), reference, atol=2e-6, rtol=1e-5))
        self.assertTrue(np.allclose(optics.intensity(rank, np.zeros((32, 32))),
                                    optics.intensity(rank), atol=2e-6, rtol=1e-5))
        checkpoint = optics.rng_checkpoint()
        a = optics.camera('diffusion', reference)
        optics.restore_rng(checkpoint)
        self.assertTrue(np.array_equal(a, optics.camera('diffusion', reference)))

    def test_free_rollout_clips_only_feedback_and_is_causal(self):
        used = []
        def predict(x):
            return x[:, 0]+.6
        def advance(u):
            used.append(u)
            return np.array([u])
        result = free_forecast(np.array([0.]), predict, advance, 4)
        self.assertTrue(np.allclose(result['predictions'], [.6, 1.2, 1.6, 1.6]))
        self.assertTrue(np.allclose(used, [.6, 1., 1.]))
        self.assertAlmostEqual(result['clipping_fraction'], 2/3)


if __name__ == '__main__':
    unittest.main()
