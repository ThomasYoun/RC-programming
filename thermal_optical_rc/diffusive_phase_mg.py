"""Input-driven diffusive phase and fixed-optics MG forecasting helpers.

The finite 10 mm sample uses a cosine spectral solver with insulated side
boundaries. There is no separate cooling term and no truncated thermal
history. Heater-to-phase gain, phase-screen FOV and optics are illustrative.
"""
import copy

import numpy as np
from scipy.fft import dctn, idctn
from scipy.special import erf
from scipy.sparse import csr_matrix
import torch

from diffusive_phase_verification import ThresholdHeaterEncoder, camera_frame, expand_slm_phase
from phase_only_optics import PhaseOnlyOptics


def area_projection_matrix(src_edges, target_edges):
    """Sparse conservative area-average from 1-D source cells to target cells."""
    source = np.asarray(src_edges, dtype=float)
    target = np.asarray(target_edges, dtype=float)
    if (source.ndim != 1 or target.ndim != 1 or len(source) < 2 or len(target) < 2 or
            not np.isfinite(source).all() or not np.isfinite(target).all() or
            np.any(np.diff(source) <= 0) or np.any(np.diff(target) <= 0)):
        raise ValueError('cell edges must be increasing finite 1-D arrays')
    tolerance = 1e-10*max(1., abs(source[0]), abs(source[-1]))
    if target[0] < source[0]-tolerance or target[-1] > source[-1]+tolerance:
        raise ValueError('target cells must be contained in the source domain')
    rows, cols, weights = [], [], []
    for j, (left, right) in enumerate(zip(target[:-1], target[1:])):
        start = max(0, int(np.searchsorted(source, left, side='right')-1))
        stop = min(len(source)-1, int(np.searchsorted(source, right, side='left')+1))
        for i in range(start, stop):
            overlap = max(0., min(right, source[i+1])-max(left, source[i]))
            if overlap:
                rows.append(j); cols.append(i); weights.append(overlap/(right-left))
    result = csr_matrix((np.asarray(weights, dtype=np.float32), (rows, cols)),
                        shape=(len(target)-1, len(source)-1))
    if not np.allclose(np.asarray(result.sum(axis=1)).ravel(), 1., atol=1e-6):
        raise ValueError('some target cells are not fully covered')
    return result


def project_area(matrix, image):
    """Average a square image onto the smaller square represented by matrix."""
    a = np.asarray(image)
    if a.ndim != 2 or a.shape != (matrix.shape[1], matrix.shape[1]):
        raise ValueError('image shape is incompatible with the projection')
    first = matrix.dot(a)
    return matrix.dot(first.T).T


def reference_source_rate(alpha_m2_s, radius_um, dt_ms, target_phase=2*np.pi):
    """Scale a Gaussian source so its infinite-plane 20 ms centre reaches 2pi.

    The source stays on for dt_ms and the initial state is zero. The formula
    is the analytical solution at the centre of an isotropic 2-D medium. The
    returned rad/s is a chosen effective phase gain, not a measured heat rate.
    """
    values = np.asarray([alpha_m2_s, radius_um, dt_ms, target_phase], dtype=float)
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError('alpha, radius, step and target must be finite and positive')
    D = float(alpha_m2_s)*1e12
    w2 = float(radius_um)**2
    dt = float(dt_ms)*1e-3
    unit_peak = w2/(4*D)*np.log1p(4*D*dt/w2)
    return float(target_phase/unit_peak)


class InsulatedPhaseSample:
    """2-D sample phase governed by diffusion with zero-flux side boundaries.

    The unwrapped phase obeys dpsi/dt = alpha*laplacian(psi) + q. Each source
    is held constant over dt_ms, and the Fourier-cosine update integrates the
    source and diffusion exactly in time. Heater Gaussians are integrated over
    numerical cells; spatial resolution is finite and must be checked.
    """
    def __init__(self, grid_size, sample_side_um, optical_pixels, optical_fov_um,
                 diffusivity_m2_s, dt_ms=20., heater_radius_um=5.5,
                 heater_pitch_um=63., encoder_seed=271, workers=4):
        ints = (grid_size, optical_pixels, workers)
        if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v < 1 for v in ints):
            raise ValueError('grid_size, optical_pixels and workers must be positive integers')
        if grid_size < 16 or optical_pixels < 8 or optical_pixels % 8:
            raise ValueError('grid_size must be >=16 and optical_pixels divisible by 8')
        vals = np.array([sample_side_um, optical_fov_um, diffusivity_m2_s, dt_ms,
                         heater_radius_um, heater_pitch_um], dtype=float)
        if not np.isfinite(vals).all() or np.any(vals <= 0) or optical_fov_um > sample_side_um:
            raise ValueError('sample, FOV and physical parameters must be finite and positive')
        self.grid_size, self.optical_pixels, self.workers = int(grid_size), int(optical_pixels), int(workers)
        self.sample_side_um, self.optical_fov_um = float(sample_side_um), float(optical_fov_um)
        self.alpha_m2_s, self.dt_ms = float(diffusivity_m2_s), float(dt_ms)
        self.radius_um, self.pitch_um = float(heater_radius_um), float(heater_pitch_um)
        if 7*self.pitch_um + 10*self.radius_um >= self.sample_side_um:
            raise ValueError('heater support does not fit inside the finite sample')
        self.dx_um = self.sample_side_um/self.grid_size
        self.edges = np.linspace(-self.sample_side_um/2, self.sample_side_um/2, self.grid_size+1)
        self.optical_edges = np.linspace(-self.optical_fov_um/2, self.optical_fov_um/2, self.optical_pixels+1)
        self.projection = area_projection_matrix(self.edges, self.optical_edges)
        self.encoder = ThresholdHeaterEncoder((8, 8), seed=encoder_seed)
        self.order = np.argsort(self.encoder.thresholds.ravel(), kind='stable')
        self.sorted_thresholds = self.encoder.thresholds.ravel()[self.order]
        self.source_rate = reference_source_rate(self.alpha_m2_s, self.radius_um, self.dt_ms)
        self._build_source_bank()
        k = np.pi*np.arange(self.grid_size, dtype=np.float64)/self.sample_side_um
        rate = (self.alpha_m2_s*1e12)*(k[:, None]**2+k[None, :]**2)
        dt = self.dt_ms*1e-3
        self.decay = np.exp(-rate*dt).astype(np.float32)
        gain = np.empty_like(rate)
        np.divide(-np.expm1(-rate*dt), rate, out=gain, where=rate > 0)
        gain[rate == 0] = dt
        self.gain = gain.astype(np.float32)
        self.state = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        self._source_grid = np.zeros_like(self.state)
        self.instant_phase = None

    def _build_source_bank(self):
        radius, dx, L, n = self.radius_um, self.dx_um, self.sample_side_um, self.grid_size
        centres = (np.arange(8)-3.5)*self.pitch_um
        reach = 5*radius
        lo = max(0, int(np.floor((centres.min()-reach+L/2)/dx)))
        hi = min(n, int(np.ceil((centres.max()+reach+L/2)/dx)))
        self.source_roi = (slice(lo, hi), slice(lo, hi))
        local_edges = self.edges[lo:hi+1]
        one_d = np.array([
            radius*np.sqrt(np.pi)/(2*dx)*(
                erf((local_edges[1:]-c)/radius)-erf((local_edges[:-1]-c)/radius)
            ) for c in centres
        ], dtype=np.float64)
        spots = np.empty((64, hi-lo, hi-lo), dtype=np.float32)
        for i in range(8):
            for j in range(8):
                spots[8*i+j] = self.source_rate*np.outer(one_d[i], one_d[j])
        self.spots = spots
        self.source_cumulative = np.zeros((65, hi-lo, hi-lo), dtype=np.float32)
        for rank, idx in enumerate(self.order):
            self.source_cumulative[rank+1] = self.source_cumulative[rank]+spots[idx]

    def rank(self, u):
        if np.asarray(u).ndim or not np.isfinite(u) or not 0 <= float(u) <= 1:
            raise ValueError('u must be a finite scalar in [0, 1]')
        return int(np.searchsorted(self.sorted_thresholds, float(u), side='left'))

    def logical_pattern(self, rank):
        if not isinstance(rank, (int, np.integer)) or not 0 <= rank <= 64:
            raise ValueError('rank must be an integer in [0, 64]')
        mask = np.zeros(64, dtype=np.float32)
        mask[self.order[:int(rank)]] = 1.
        return mask.reshape(8, 8)

    def _source_spectrum(self, source_roi):
        self._source_grid.fill(0.)
        self._source_grid[self.source_roi] = source_roi
        return dctn(self._source_grid, type=2, norm='ortho', workers=self.workers)

    def precompute_instant(self, progress=None):
        """Cache post-20ms phase for all 65 nested threshold patterns."""
        n = self.optical_pixels
        cumulative = np.zeros((65, n, n), dtype=np.float32)
        for rank, idx in enumerate(self.order):
            q = self._source_spectrum(self.spots[idx])
            field = idctn(q*self.gain, type=2, norm='ortho', workers=self.workers)
            cumulative[rank+1] = cumulative[rank]+project_area(self.projection, field)
            if progress is not None and (rank+1 in (16, 32, 48, 64)):
                progress(rank+1, 64)
        self.instant_phase = cumulative
        return cumulative

    def advance(self, u, diagnostics=False):
        """Write current u for one interval, returning its post-write phase."""
        rank = self.rank(u)
        self.state *= self.decay
        if rank and u:
            q = self._source_spectrum(self.source_cumulative[rank]*float(u))
            self.state += self.gain*q
        image = idctn(self.state, type=2, norm='ortho', workers=self.workers)
        optical_phase = project_area(self.projection, image)
        if not diagnostics:
            return rank, optical_phase
        peak = float(np.max(np.abs(image)))
        edge = max(float(np.max(np.abs(image[0]))), float(np.max(np.abs(image[-1]))),
                   float(np.max(np.abs(image[:, 0]))), float(np.max(np.abs(image[:, -1]))))
        return rank, optical_phase, {
            'mean_phase': float(self.state[0, 0]/self.grid_size),
            'peak_phase': peak,
            'boundary_over_peak': edge/peak if peak else 0.,
        }

    def instant(self, u):
        if self.instant_phase is None:
            raise RuntimeError('call precompute_instant first')
        rank = self.rank(u)
        return rank, self.instant_phase[rank]*float(u)

    def checkpoint(self):
        return self.state.copy()

    def restore(self, state):
        state = np.asarray(state, dtype=np.float32)
        if state.shape != self.state.shape or not np.isfinite(state).all():
            raise ValueError('checkpoint must match the thermal spectral grid')
        self.state[:] = state


class FixedOpticalReadout:
    """A single fixed scattering realization for phase and control conditions."""
    MODES = ('diffusion', 'instant', 'static')

    def __init__(self, sample, camera_shape=(16, 16), photon_scale=1200.,
                 read_noise_electrons=8., optical_seed=42, background_seed=2026,
                 noise_seed=123):
        self.sample = sample
        self.camera_shape = tuple(camera_shape)
        self.photon_scale = photon_scale
        self.read_noise_electrons = read_noise_electrons
        self.optics = PhaseOnlyOptics(seed=optical_seed,
                                      optical_shape=(sample.optical_pixels, sample.optical_pixels),
                                      pupil_radius=(.25, .25))
        self.background = np.random.default_rng(background_seed).uniform(
            0, 2*np.pi, self.optics.optical_shape).astype(np.float32)
        self.rngs = {mode: np.random.default_rng(noise_seed+i) for i, mode in enumerate(self.MODES)}
        m = self.optics.model
        bg = torch.exp(1j*torch.as_tensor(self.background, device=m.device))
        prefields, cold = [], []
        with torch.no_grad():
            for rank in range(65):
                logical = np.pi*sample.logical_pattern(rank)
                expanded = expand_slm_phase(logical, self.optics.optical_shape)
                slm = torch.exp(1j*torch.as_tensor(expanded, dtype=torch.float32, device=m.device))
                pre = m._objective(slm, m.pupil1)*m.scatter_pre*bg
                prefields.append(pre)
                cold.append(self._finish(pre))
        self.prefields = torch.stack(prefields)
        self.cold_intensity = np.stack(cold)

    def _finish(self, field):
        m = self.optics.model
        field = torch.fft.fft2(field, norm='ortho')
        field = m.optical_gain*torch.fft.ifft2(field*m.scatter_fourier, norm='ortho')
        field = m._objective(field, m.pupil2)
        return field.abs().square().cpu().numpy().copy()

    def intensity(self, rank, phase=None):
        if phase is None:
            return self.cold_intensity[int(rank)]
        phase = np.asarray(phase, dtype=np.float32)
        if phase.shape != self.optics.optical_shape or not np.isfinite(phase).all():
            raise ValueError('phase must match the optical plane')
        m = self.optics.model
        with torch.no_grad():
            field = self.prefields[int(rank)]*torch.exp(1j*torch.as_tensor(
                np.ascontiguousarray(phase), device=m.device))
            return self._finish(field)

    def camera(self, mode, intensity):
        if mode not in self.rngs:
            raise ValueError('unknown mode')
        return camera_frame(intensity, self.camera_shape, self.rngs[mode],
                            self.photon_scale, self.read_noise_electrons).ravel()

    def rng_checkpoint(self):
        return {mode: copy.deepcopy(rng.bit_generator.state) for mode, rng in self.rngs.items()}

    def restore_rng(self, states):
        for mode in self.MODES:
            self.rngs[mode].bit_generator.state = copy.deepcopy(states[mode])


def free_forecast(initial_feature, predict, advance, n_steps):
    """Iteratively forecast using only the seed feature and prior predictions.

    ``advance(u)`` updates the physical model after the clipped predicted
    input. No test truth is passed to this function. Returns raw predictions,
    clipped feedback values and their clipping fraction.
    """
    if isinstance(n_steps, (bool, np.bool_)) or not isinstance(n_steps, (int, np.integer)) or n_steps < 1:
        raise ValueError('n_steps must be a positive integer')
    feature = np.asarray(initial_feature, dtype=float)
    if feature.ndim != 1 or not feature.size or not np.isfinite(feature).all():
        raise ValueError('initial_feature must be finite and one-dimensional')
    predictions = np.empty(n_steps)
    feedback = np.empty(n_steps-1)

    def scalar_prediction(x):
        y = np.asarray(predict(np.asarray(x)[None, :]), dtype=float)
        if y.size != 1 or not np.isfinite(y).all():
            raise ValueError('readout must return one finite scalar')
        return float(y.ravel()[0])

    predictions[0] = scalar_prediction(feature)
    for i in range(1, n_steps):
        feedback[i-1] = np.clip(predictions[i-1], 0., 1.)
        feature = advance(float(feedback[i-1]))
        predictions[i] = scalar_prediction(feature)
    fraction = float(np.mean(feedback != predictions[:-1])) if n_steps > 1 else 0.
    return {'predictions': predictions, 'feedback_inputs': feedback, 'clipping_fraction': fraction}
