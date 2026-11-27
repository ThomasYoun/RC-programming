"""Physical and numerical checks for the 2-D heat-diffusion example."""
import unittest

import numpy as np

from thermal_diffusion_2d import (
    HeatDiffusion2D, diffusivity_from_gaussian_diameter, gaussian_diameter,
    continuous_source_diameter, continuous_source_profile_ratio,
    diffusivity_from_continuous_source,
    patch_shape, pattern_geometry,
)


class HeatDiffusionTests(unittest.TestCase):
    def setUp(self):
        self.radius = 5.5
        self.alpha = diffusivity_from_gaussian_diameter(self.radius, 63., 10.)

    def test_calibrated_width_uses_diameter_not_radius(self):
        self.assertAlmostEqual(self.alpha, 2.405e-8, places=15)
        self.assertAlmostEqual(gaussian_diameter(self.radius, self.alpha, 10.), 63.)
        self.assertAlmostEqual(gaussian_diameter(self.radius, self.alpha, 30.),
                               2*np.sqrt(5.5**2 + 3*(31.5**2-5.5**2)))
        fwhm_alpha = diffusivity_from_gaussian_diameter(self.radius, 63., 10., definition='FWHM')
        self.assertAlmostEqual(gaussian_diameter(self.radius, fwhm_alpha, 10., 'FWHM'), 63.)
        self.assertGreater(fwhm_alpha, self.alpha)

    def test_single_pulse_matches_gaussian_heat_kernel(self):
        sim = HeatDiffusion2D((400, 400), dx_um=1.5, diffusivity_m2_s=self.alpha)
        initial = sim.gaussian_pulse(self.radius)
        result = sim.advance(initial, 10.)
        width = gaussian_diameter(self.radius, self.alpha, 10.)/2
        expected = (self.radius/width)**2 * np.exp(
            -(sim.y_um[:, None]**2+sim.x_um[None, :]**2)/width**2)
        self.assertLess(np.linalg.norm(result-expected)/np.linalg.norm(expected), 2e-5)
        self.assertAlmostEqual(result.sum(), initial.sum(), places=9)
        self.assertLess(sim.boundary_fraction(result), 1e-8)

    def test_continuous_heating_calibration_matches_held_source_solver(self):
        alpha = diffusivity_from_continuous_source(self.radius, 63., 10.)
        self.assertAlmostEqual(alpha, 4.3012527e-7, delta=1e-13)
        self.assertAlmostEqual(continuous_source_diameter(self.radius, alpha, 10.), 63., places=6)
        self.assertAlmostEqual(continuous_source_profile_ratio(31.5, self.radius, alpha, 10.),
                               np.exp(-1.), places=6)
        # Check the independent Fourier held-source integrator against the
        # continuous-profile quadrature at the specified diameter.
        sim = HeatDiffusion2D((640, 640), 2., alpha)
        source = sim.heater_source(np.ones((1, 1)), 20., self.radius, peak_rate=1000.)
        image = sim.advance(np.zeros(sim.shape), 10., source)
        centre = sim.shape[0]//2
        profile = image[centre, centre:]/image[centre, centre]
        measured_ratio = np.interp(31.5, sim.x_um[centre:], profile)
        self.assertAlmostEqual(measured_ratio, np.exp(-1.), delta=1e-3)

    def test_free_pulse_and_held_source_are_distinct_calibrations(self):
        pulse_width = gaussian_diameter(self.radius, self.alpha, 10.)
        continuous_width = continuous_source_diameter(self.radius, self.alpha, 10.)
        self.assertAlmostEqual(pulse_width, 63.)
        self.assertAlmostEqual(continuous_width, 27.14, delta=.05)
        alpha_fwhm = diffusivity_from_continuous_source(self.radius, 63., 10., 'FWHM')
        self.assertAlmostEqual(continuous_source_diameter(self.radius, alpha_fwhm, 10., 'FWHM'),
                               63., places=6)
        self.assertAlmostEqual(continuous_source_diameter(self.radius, 0., 10.), 11., places=6)

    def test_uniform_held_source_and_optional_loss_have_exact_updates(self):
        for tau_ms in (None, 50.):
            with self.subTest(tau_ms=tau_ms):
                sim = HeatDiffusion2D((32, 32), 2., self.alpha, loss_tau_ms=tau_ms)
                temp, source = np.full(sim.shape, 2.), np.full(sim.shape, 3.)
                measured = sim.advance(temp, 10., source)
                if tau_ms is None:
                    expected = 2. + 3.*.01
                else:
                    tau_s = tau_ms/1000
                    expected = 2.*np.exp(-.01/tau_s) + 3.*tau_s*(1-np.exp(-.01/tau_s))
                np.testing.assert_allclose(measured, expected, atol=1e-12)

    def test_heater_pattern_maps_to_centres_and_adds_linearly(self):
        sim = HeatDiffusion2D((128, 128), 2., self.alpha)
        middle = sim.heater_source(np.array([[1.]]), 20., self.radius, peak_rate=7.)
        self.assertAlmostEqual(middle[64, 64], 7., places=12)
        self.assertTrue(np.all(middle >= 0))
        combined = sim.heater_source(np.array([[1., 1.]]), 20., self.radius)
        left = sim.heater_source(np.array([[1., 0.]]), 20., self.radius)
        right = sim.heater_source(np.array([[0., 1.]]), 20., self.radius)
        np.testing.assert_allclose(combined, left+right, atol=5e-15)

    def test_same_current_pattern_retains_different_input_histories(self):
        sim = HeatDiffusion2D((80, 80), 2., self.alpha)
        left = sim.heater_source(np.array([[1., 0.]]), 20., self.radius, peak_rate=100.)
        right = sim.heater_source(np.array([[0., 1.]]), 20., self.radius, peak_rate=100.)
        shared = sim.heater_source(np.array([[1., 1.]]), 20., self.radius, peak_rate=100.)
        initial = np.zeros(sim.shape)
        a = sim.advance(sim.advance(initial, 10., left), 10., shared)
        b = sim.advance(sim.advance(initial, 10., right), 10., shared)
        self.assertGreater(np.linalg.norm(a-b), 0.)

    def test_pattern_fov_distinguishes_cell_edges_from_spot_centres(self):
        info = pattern_geometry((8, 8), 63., 20.)
        self.assertEqual(info['cell_fov_um'], (504., 504.))
        self.assertEqual(info['center_span_um'], (441., 441.))
        self.assertTrue(info['cell_fov_fits_sample'])
        shape = patch_shape((8, 8), 63., 100., 2.)
        self.assertTrue(all(n % 2 == 0 for n in shape))
        self.assertTrue(all(n*2 > 441+200 for n in shape))

    def test_invalid_measurement_and_source_rejected(self):
        with self.assertRaises(ValueError):
            diffusivity_from_gaussian_diameter(5.5, 10., 10.)
        with self.assertRaises(ValueError):
            diffusivity_from_gaussian_diameter(5.5, 63., 10., definition='unknown')
        sim = HeatDiffusion2D((32, 32), 2., self.alpha)
        with self.assertRaises(ValueError):
            sim.heater_source(np.array([[-1.]]), 10., 5.5)
        with self.assertRaises(ValueError):
            sim.advance(np.zeros((31, 32)), 10.)


if __name__ == '__main__':
    unittest.main()
