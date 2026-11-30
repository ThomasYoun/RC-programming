"""Helpers for input-driven, spatially diffusing effective phase screens.

The source-to-phase gain and the mapping from a logical SLM image to local
heating are illustrative assumptions, not calibrated material properties.
"""
import numpy as np
import torch
import torch.nn.functional as F


class ThresholdHeaterEncoder:
    """Map one scalar or a 2-D input to binary SLM phase and heater powers.

    Thresholds are drawn once and stay fixed. For pixel value v in [0, 1],
    the phase is pi*(v > threshold), and the local heater power is
    v*(v > threshold). The latter explicitly assumes an input-dependent
    absorbed-power path; a phase-only SLM does not imply such a path.
    """
    def __init__(self, shape=(8, 8), seed=271):
        if (len(shape) != 2 or any(isinstance(x, (bool, np.bool_)) or
                not isinstance(x, (int, np.integer)) or x < 1 for x in shape)):
            raise ValueError('shape must contain two positive integers')
        self.shape = tuple(int(x) for x in shape)
        self.thresholds = np.random.default_rng(seed).uniform(0, 1, self.shape)

    def encode(self, value):
        values = np.asarray(value, dtype=float)
        if values.ndim == 0:
            values = np.full(self.shape, float(values))
        if (values.shape != self.shape or not np.isfinite(values).all() or
                np.any(values < 0) or np.any(values > 1)):
            raise ValueError('input must be a scalar or shape-matched array in [0, 1]')
        active = values > self.thresholds
        return np.pi*active.astype(float), values*active


def expand_slm_phase(phase_pattern, optical_shape):
    """Copy each logical phase pixel to a block filling the optical plane."""
    phase = np.asarray(phase_pattern, dtype=float)
    if phase.ndim != 2 or not phase.size or not np.isfinite(phase).all():
        raise ValueError('phase_pattern must be a finite nonempty 2-D array')
    if (len(optical_shape) != 2 or any(isinstance(v, (bool, np.bool_)) or
            not isinstance(v, (int, np.integer)) or v < 1 for v in optical_shape)):
        raise ValueError('optical_shape must contain two positive integers')
    if any(n % p for n, p in zip(optical_shape, phase.shape)):
        raise ValueError('each optical dimension must be divisible by the corresponding pattern dimension')
    return np.repeat(np.repeat(phase, optical_shape[0]//phase.shape[0], axis=0),
                     optical_shape[1]//phase.shape[1], axis=1)


def source_rate_for_reference_phase(heat, radius_um, dt_ms, target_phase=2*np.pi):
    """Gain for one isolated unit-power heater to reach target phase in one step.

    The reference starts at zero phase, is held on for dt_ms, and uses the
    same diffusion, grid and optional loss as the main simulation. In a
    multi-heater or multi-step run phase values can exceed this target.
    """
    if not np.isfinite(target_phase) or target_phase <= 0:
        raise ValueError('target_phase must be positive and finite')
    source = heat.heater_source(np.ones((1, 1)), 1., radius_um, peak_rate=1.)
    response = heat.advance(np.zeros(heat.shape), dt_ms, source)
    peak = float(response.max())
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError('reference response has no positive finite peak')
    return float(target_phase/peak)


def field_for_slm_phase(optics, phase_screen, slm_phase):
    """Propagate exp(i*slm_phase) through the existing fixed optical model."""
    phase = np.asarray(phase_screen, dtype=np.float32)
    slm = np.asarray(slm_phase, dtype=np.float32)
    if (phase.shape != optics.optical_shape or slm.shape != optics.optical_shape or
            not np.isfinite(phase).all() or not np.isfinite(slm).all()):
        raise ValueError('screen and SLM phase must be finite and match optical_shape')
    m = optics.model
    with torch.no_grad():
        E = torch.exp(1j*torch.as_tensor(np.ascontiguousarray(slm), device=m.device))
        E = m._objective(E, m.pupil1)*m.scatter_pre
        E *= torch.exp(1j*torch.as_tensor(np.ascontiguousarray(phase), device=m.device))
        E = torch.fft.fft2(E, norm='ortho')
        E = m.optical_gain*torch.fft.ifft2(E*m.scatter_fourier, norm='ortho')
        E = m._objective(E, m.pupil2)
        return E.cpu().numpy().copy()


def camera_frame(intensity, camera_shape, rng, photon_scale=1200., read_noise_electrons=8.):
    """Shot noise + read noise at CCD pixels, then mean-pool to camera_shape.

    Noise settings use the earlier verification's illustrative units and are
    not calibrated. With photon_scale=None, an ideal noiseless frame is used.
    Negative readout counts are clipped before pooling, as in earlier code.
    """
    data = np.asarray(intensity, dtype=float)
    if data.ndim != 2 or not data.size or not np.isfinite(data).all() or np.any(data < 0):
        raise ValueError('intensity must be a nonempty finite nonnegative 2-D array')
    if (len(camera_shape) != 2 or any(isinstance(v, (bool, np.bool_)) or
            not isinstance(v, (int, np.integer)) or v < 1 for v in camera_shape) or
            any(c > d for c, d in zip(camera_shape, data.shape))):
        raise ValueError('camera_shape must contain two valid output dimensions')
    if not isinstance(rng, np.random.Generator):
        raise ValueError('rng must be a numpy Generator')
    if not np.isfinite(read_noise_electrons) or read_noise_electrons < 0:
        raise ValueError('read noise must be finite and nonnegative')
    if photon_scale is None:
        if read_noise_electrons:
            raise ValueError('read noise requires photon_scale')
        measured = data
    else:
        if not np.isfinite(photon_scale) or photon_scale <= 0:
            raise ValueError('photon_scale must be finite and positive')
        electrons = rng.poisson(data*photon_scale).astype(float)
        if read_noise_electrons:
            electrons += rng.normal(0., read_noise_electrons, data.shape)
        measured = np.maximum(electrons, 0)/photon_scale
    tensor = torch.as_tensor(np.ascontiguousarray(measured), dtype=torch.float32)
    return F.adaptive_avg_pool2d(tensor[None, None], tuple(camera_shape))[0, 0].numpy().copy()
