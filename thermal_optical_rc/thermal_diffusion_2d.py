"""A 2-D input-driven heat-diffusion model on a padded periodic patch.

Lengths supplied to the public interface are in micrometres, times are in
milliseconds, and thermal diffusivity is in m^2/s. Temperature and heat-source
amplitudes are relative units unless independently calibrated. The FFT
boundary is periodic: use a sufficiently large guard region and monitor the
temperature at the patch boundary. This is not a model of the actual sample
edges, out-of-plane diffusion, or material-specific cooling.
"""
from numbers import Integral, Real

import numpy as np

_QUAD_NODES, _QUAD_WEIGHTS = np.polynomial.legendre.leggauss(64)


def _positive_real(value, name, *, allow_zero=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    value = float(value)
    if not np.isfinite(value) or (value < 0 if allow_zero else value <= 0):
        raise ValueError(f"{name} must be {'nonnegative' if allow_zero else 'positive'} and finite")
    return value


def _shape_pair(shape, name="shape"):
    try:
        shape = tuple(shape)
    except TypeError as exc:
        raise ValueError(f"{name} must contain two positive integers") from exc
    if len(shape) != 2 or any(isinstance(n, (bool, np.bool_)) or
                              not isinstance(n, Integral) or n < 1 for n in shape):
        raise ValueError(f"{name} must contain two positive integers")
    return tuple(int(n) for n in shape)


def _length_pair(value, name):
    if isinstance(value, Real) and not isinstance(value, (bool, np.bool_)):
        v = _positive_real(value, name)
        return v, v
    try:
        value = tuple(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be one positive length or a (y, x) pair") from exc
    if len(value) != 2:
        raise ValueError(f"{name} must be one positive length or a (y, x) pair")
    return tuple(_positive_real(x, name) for x in value)


def _gaussian_diameter_factor(definition):
    if definition == "1/e":
        return 1.0
    if definition == "FWHM":
        return float(np.sqrt(np.log(2)))
    raise ValueError("diameter definition must be '1/e' or 'FWHM'")


def diffusivity_from_gaussian_diameter(initial_radius_um, diameter_um, elapsed_ms,
                                       definition="1/e"):
    """Infer alpha [m^2/s] from a free 2-D Gaussian's measured diameter.

    The initial profile is exp(-r^2 / radius^2). The observation must be the
    diameter at which temperature is 1/e of its instantaneous peak (default)
    or the full width at half maximum if definition='FWHM'. In both cases the
    initial heater radius is the 1/e radius.
    """
    initial = _positive_real(initial_radius_um, "initial_radius_um")
    final_radius = _positive_real(diameter_um, "diameter_um") / (2.0*_gaussian_diameter_factor(definition))
    elapsed = _positive_real(elapsed_ms, "elapsed_ms") * 1e-3
    if final_radius <= initial:
        raise ValueError("the measured 1/e radius must exceed the initial radius")
    return (final_radius**2 - initial**2) * 1e-12 / (4 * elapsed)


def gaussian_diameter(initial_radius_um, diffusivity_m2_s, elapsed_ms, definition="1/e"):
    """Specified Gaussian diameter [um] after elapsed_ms; initial radius is 1/e."""
    initial = _positive_real(initial_radius_um, "initial_radius_um")
    alpha = _positive_real(diffusivity_m2_s, "diffusivity_m2_s", allow_zero=True)
    t = _positive_real(elapsed_ms, "elapsed_ms", allow_zero=True) * 1e-3
    return 2.0 * _gaussian_diameter_factor(definition) * np.sqrt(initial**2 + 4.0 * alpha * 1e12 * t)


def continuous_source_profile_ratio(radius_um, initial_radius_um, diffusivity_m2_s, elapsed_ms):
    """T(radius)/T(0) for a Gaussian source held on continuously in 2-D.

    Assumes an infinite homogeneous plane, zero initial temperature and no
    loss. The normalized profile is evaluated by quadrature in log-width,
    which remains well resolved when very recent heat is sharply localized.
    At elapsed_ms=0 the initial-source profile is returned as a limiting shape;
    the actual temperature and its peak are then both zero.
    """
    radius = _positive_real(radius_um, "radius_um", allow_zero=True)
    initial = _positive_real(initial_radius_um, "initial_radius_um")
    alpha = _positive_real(diffusivity_m2_s, "diffusivity_m2_s", allow_zero=True)
    time_s = _positive_real(elapsed_ms, "elapsed_ms", allow_zero=True)*1e-3
    width_increase = 4*alpha*1e12*time_s/initial**2
    if not np.isfinite(width_increase):
        raise ValueError("time and diffusivity are too large")
    log_width_ratio = np.log1p(width_increase)
    log_width = (_QUAD_NODES+1)*log_width_ratio/2
    values = np.exp(-(radius/initial)**2*np.exp(-log_width))
    return float(np.dot(_QUAD_WEIGHTS, values)/2)


def continuous_source_diameter(initial_radius_um, diffusivity_m2_s, elapsed_ms,
                               definition="1/e"):
    """Diameter [um] while a Gaussian heater is held on from t=0.

    The profile is a superposition of Gaussian pulses, not one Gaussian. At
    elapsed_ms=0 this returns the limiting source-profile diameter, although
    the actual temperature is zero and its normalized diameter is undefined.
    """
    _gaussian_diameter_factor(definition)
    threshold = np.exp(-1.) if definition == '1/e' else .5
    initial = _positive_real(initial_radius_um, "initial_radius_um")
    alpha = _positive_real(diffusivity_m2_s, "diffusivity_m2_s", allow_zero=True)
    elapsed = _positive_real(elapsed_ms, "elapsed_ms", allow_zero=True)
    lower = 0.
    upper = gaussian_diameter(initial, alpha, elapsed, definition)/2
    for _ in range(60):
        middle = (lower+upper)/2
        ratio = continuous_source_profile_ratio(middle, initial, alpha, elapsed)
        if ratio > threshold:
            lower = middle
        else:
            upper = middle
    return lower+upper


def diffusivity_from_continuous_source(initial_radius_um, diameter_um, elapsed_ms,
                                       definition="1/e"):
    """Fit alpha [m^2/s] assuming a Gaussian source was on continuously.

    The assumed diameter is measured at the end of the heating period. This
    is a distinct inverse problem from a free-pulse diameter calibration.
    """
    factor = _gaussian_diameter_factor(definition)
    initial = _positive_real(initial_radius_um, "initial_radius_um")
    radius = _positive_real(diameter_um, "diameter_um")/2
    elapsed = _positive_real(elapsed_ms, "elapsed_ms")
    if radius <= initial*factor:
        raise ValueError("measured diameter must exceed the initial source diameter")
    threshold = np.exp(-1.) if definition == '1/e' else .5
    lower, upper = 0., 1e-12
    for _ in range(100):
        if continuous_source_profile_ratio(radius, initial, upper, elapsed) >= threshold:
            break
        upper *= 2
    else:
        raise ValueError("could not bracket a finite diffusivity")
    for _ in range(70):
        middle = (lower+upper)/2
        if continuous_source_profile_ratio(radius, initial, middle, elapsed) < threshold:
            lower = middle
        else:
            upper = middle
    return (lower+upper)/2


def pattern_geometry(pattern_shape, pitch_um, sample_side_mm=20.0):
    """Return sample-plane pattern geometry; pitch is centre-to-centre.

    Pixel-cell width is N*pitch, whereas the span of centre positions is
    (N-1)*pitch. Both are geometric and require a known sample-plane pitch.
    """
    shape = _shape_pair(pattern_shape, "pattern_shape")
    pitch = _length_pair(pitch_um, "pitch_um")
    sample = _positive_real(sample_side_mm, "sample_side_mm") * 1000.0
    cell_width = tuple(n*p for n, p in zip(shape, pitch))
    span = tuple((n-1)*p for n, p in zip(shape, pitch))
    return {"shape": shape, "pitch_um": pitch, "cell_fov_um": cell_width,
            "center_span_um": span, "sample_side_um": sample,
            "cell_fov_fits_sample": all(w <= sample for w in cell_width)}


def patch_shape(pattern_shape, pitch_um, guard_um, dx_um):
    """Even pixel grid covering all spot centres and a per-side guard zone."""
    shape = _shape_pair(pattern_shape, "pattern_shape")
    pitch = _length_pair(pitch_um, "pitch_um")
    guard = _positive_real(guard_um, "guard_um")
    dx = _positive_real(dx_um, "dx_um")
    # Leave at least one sample beyond the requested guard on each side.
    lengths = [(n-1)*p + 2*guard + 2*dx for n, p in zip(shape, pitch)]
    return tuple(max(4, 2*int(np.ceil(length/(2*dx)))) for length in lengths)


class HeatDiffusion2D:
    """Exact spectral update of a linear 2-D heat equation on a periodic grid.

    dT/dt = alpha*laplacian(T) - T/tau_loss + q(x,y,t).
    ``source`` is constant over a step and in relative temperature units per
    second. Time integration of both diffusion and that constant source is
    analytic in Fourier space; no unstable explicit-Euler step is used.
    """
    def __init__(self, shape, dx_um, diffusivity_m2_s, loss_tau_ms=None):
        self.shape = _shape_pair(shape)
        if any(n < 4 for n in self.shape):
            raise ValueError("both grid dimensions must be >= 4")
        self.dx_um = _positive_real(dx_um, "dx_um")
        self.diffusivity_m2_s = _positive_real(
            diffusivity_m2_s, "diffusivity_m2_s", allow_zero=True)
        self.loss_tau_ms = None if loss_tau_ms is None else _positive_real(loss_tau_ms, "loss_tau_ms")
        ny, nx = self.shape
        self.y_um = (np.arange(ny)-ny//2)*self.dx_um
        self.x_um = (np.arange(nx)-nx//2)*self.dx_um
        ky = 2*np.pi*np.fft.fftfreq(ny, d=self.dx_um)[:, None]
        kx = 2*np.pi*np.fft.rfftfreq(nx, d=self.dx_um)[None, :]
        loss_s = 0.0 if self.loss_tau_ms is None else 1000.0/self.loss_tau_ms
        self._rate = self.diffusivity_m2_s*1e12*(kx*kx + ky*ky) + loss_s
        self._factor_cache = {}

    def _factors(self, dt_ms):
        dt = _positive_real(dt_ms, "dt_ms") * 1e-3
        if dt not in self._factor_cache:
            decay = np.exp(-self._rate*dt)
            gain = np.empty_like(self._rate)
            np.divide(-np.expm1(-self._rate*dt), self._rate,
                      out=gain, where=self._rate > 0)
            gain[self._rate == 0] = dt
            self._factor_cache[dt] = decay, gain
        return self._factor_cache[dt]

    def advance(self, temperature, dt_ms, source=None):
        """Advance a temperature map by dt_ms under an optional held source."""
        T = np.asarray(temperature, dtype=float)
        if T.shape != self.shape or not np.isfinite(T).all():
            raise ValueError("temperature must be finite and match the grid")
        decay, gain = self._factors(dt_ms)
        evolved = decay*np.fft.rfft2(T)
        if source is not None:
            q = np.asarray(source, dtype=float)
            if q.shape != self.shape or not np.isfinite(q).all():
                raise ValueError("source must be finite and match the grid")
            evolved += gain*np.fft.rfft2(q)
        return np.fft.irfft2(evolved, s=self.shape, axes=(-2, -1))

    def gaussian_pulse(self, radius_um, amplitude=1.0):
        """A Gaussian temperature increment at the grid centre."""
        radius = _positive_real(radius_um, "radius_um")
        amplitude = _positive_real(amplitude, "amplitude", allow_zero=True)
        return amplitude*np.exp(-(self.y_um[:, None]**2+self.x_um[None, :]**2)/radius**2)

    def heater_source(self, pattern, pitch_um, radius_um, peak_rate=1.0):
        """Create a sum of Gaussian heaters centred on a pattern lattice.

        The image array specifies nonnegative heat powers, not necessarily SLM
        phase. The input-to-absorption coupling must be justified separately.
        The lattice is centred on the simulation grid; a subpixel heater is
        deposited bilinearly before convolution with the sampled Gaussian.
        """
        pattern = np.asarray(pattern, dtype=float)
        if pattern.ndim != 2 or not pattern.size or not np.isfinite(pattern).all() or np.any(pattern < 0):
            raise ValueError("pattern must be a finite nonnegative 2-D array")
        py, px = _length_pair(pitch_um, "pitch_um")
        radius = _positive_real(radius_um, "radius_um")
        peak_rate = _positive_real(peak_rate, "peak_rate", allow_zero=True)
        ry, rx = np.nonzero(pattern)
        impulse = np.zeros(self.shape, dtype=float)
        if ry.size:
            yy = (ry-(pattern.shape[0]-1)/2)*py/self.dx_um + self.shape[0]//2
            xx = (rx-(pattern.shape[1]-1)/2)*px/self.dx_um + self.shape[1]//2
            if (np.any(yy < 0) or np.any(xx < 0) or np.any(yy >= self.shape[0]-1)
                    or np.any(xx >= self.shape[1]-1)):
                raise ValueError("heater positions do not fit within the simulation grid")
            y0, x0 = np.floor(yy).astype(int), np.floor(xx).astype(int)
            fy, fx = yy-y0, xx-x0
            powers = pattern[ry, rx]*peak_rate
            for oy, wy in ((0, 1-fy), (1, fy)):
                for ox, wx in ((0, 1-fx), (1, fx)):
                    np.add.at(impulse, (y0+oy, x0+ox), powers*wy*wx)
        kernel = np.fft.ifftshift(self.gaussian_pulse(radius))
        spectrum = np.fft.rfft2(impulse)*np.fft.rfft2(kernel)
        source = np.fft.irfft2(spectrum, s=self.shape, axes=(-2, -1))
        # Remove only round-off-scale negative values from the nonnegative source.
        return np.maximum(source, 0.0)

    def boundary_fraction(self, temperature, strip_pixels=2):
        """Maximum boundary-strip magnitude divided by the whole-map maximum.

        A non-negligible value warns that the periodic boundary can matter; it
        is a diagnostic, not a rigorous bound on the wraparound error.
        """
        T = np.asarray(temperature, dtype=float)
        if T.shape != self.shape or not np.isfinite(T).all():
            raise ValueError("temperature must be finite and match the grid")
        if not isinstance(strip_pixels, Integral) or isinstance(strip_pixels, (bool, np.bool_)) or not 1 <= strip_pixels < min(self.shape)//2:
            raise ValueError("strip_pixels must be a positive integer less than half the grid")
        maximum = float(np.max(np.abs(T)))
        if maximum == 0:
            return 0.0
        edge = max(float(np.max(np.abs(T[:strip_pixels]))),
                   float(np.max(np.abs(T[-strip_pixels:]))),
                   float(np.max(np.abs(T[:, :strip_pixels]))),
                   float(np.max(np.abs(T[:, -strip_pixels:]))))
        return edge/maximum
