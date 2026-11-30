"""Tests for input-driven phase diffusion and fixed optical propagation."""
import unittest

import numpy as np
import torch

from diffusive_phase_verification import (
    ThresholdHeaterEncoder, camera_frame, expand_slm_phase,
    field_for_slm_phase, source_rate_for_reference_phase,
)
from phase_only_optics import PhaseOnlyOptics
from thermal_diffusion_2d import HeatDiffusion2D, diffusivity_from_gaussian_diameter


class DiffusivePhaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_scalar_inputs_change_pattern_and_heat_strength(self):
        encoder = ThresholdHeaterEncoder((8, 8), seed=271)
        phase0, heat0 = encoder.encode(0.)
        phase1, heat1 = encoder.encode(1.)
        low_phase, low_heat = encoder.encode(.3)
        high_phase, high_heat = encoder.encode(.8)
        np.testing.assert_array_equal(phase0, 0.)
        np.testing.assert_array_equal(heat0, 0.)
        np.testing.assert_allclose(phase1, np.pi)
        np.testing.assert_array_equal(heat1, 1.)
        self.assertGreater(np.count_nonzero(high_phase), np.count_nonzero(low_phase))
        self.assertGreater(high_heat.sum(), low_heat.sum())
        np.testing.assert_array_equal(low_heat, encoder.encode(.3)[1])

    def test_spatial_input_and_block_expansion(self):
        encoder = ThresholdHeaterEncoder((2, 2), seed=1)
        image = np.array([[0., 1.], [1., 0.]])
        phase, heat = encoder.encode(image)
        np.testing.assert_array_equal(heat, image)
        expanded = expand_slm_phase(phase, (8, 8))
        np.testing.assert_allclose(expanded[:4, 4:], np.pi)
        np.testing.assert_allclose(expanded[4:, :4], np.pi)
        np.testing.assert_allclose(expanded[:4, :4], 0.)
        with self.assertRaises(ValueError):
            encoder.encode(np.full((2, 2), 1.1))

    def test_reference_phase_gain_and_memory_are_distinct(self):
        alpha = diffusivity_from_gaussian_diameter(5.5, 63., 10.)
        heat = HeatDiffusion2D((256, 256), 2., alpha)
        rate = source_rate_for_reference_phase(heat, 5.5, 20.)
        source = heat.heater_source(np.ones((1, 1)), 63., 5.5, rate)
        zero = np.zeros(heat.shape)
        first = heat.advance(zero, 20., source)
        self.assertAlmostEqual(first.max(), 2*np.pi, places=9)
        remembered = heat.advance(first, 20., source)
        instant = heat.advance(zero, 20., source)
        self.assertGreater(np.linalg.norm(remembered-instant), 0.)
        np.testing.assert_allclose(remembered-instant, heat.advance(first, 20.),
                                   atol=1e-12)

    def test_optical_propagation_matches_existing_fixed_probe(self):
        optics = PhaseOnlyOptics(seed=42, optical_shape=(64, 64), pupil_radius=(.25, .25))
        phase = np.random.default_rng(2).uniform(-2, 2, optics.optical_shape)
        slm_phase = np.angle(optics.slm_field.cpu().numpy())
        expected = optics.field(phase)
        actual = field_for_slm_phase(optics, phase, slm_phase)
        np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=1e-6)
        shifted = field_for_slm_phase(optics, phase+2*np.pi, slm_phase)
        np.testing.assert_allclose(np.abs(shifted)**2, np.abs(actual)**2, rtol=1e-4, atol=1e-7)

    def test_camera_noise_is_seeded_and_ideal_frame_has_expected_shape(self):
        intensity = np.linspace(.01, 1., 64).reshape(8, 8)
        a = camera_frame(intensity, (4, 4), np.random.default_rng(4), 1200., 8.)
        b = camera_frame(intensity, (4, 4), np.random.default_rng(4), 1200., 8.)
        np.testing.assert_array_equal(a, b)
        ideal = camera_frame(intensity, (4, 4), np.random.default_rng(4), None, 0.)
        self.assertEqual(ideal.shape, (4, 4))
        self.assertAlmostEqual(float(ideal.mean()), float(intensity.mean()), places=6)


if __name__ == '__main__':
    unittest.main()
