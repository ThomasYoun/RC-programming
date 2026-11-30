"""Generate the editable input-pattern heat-diffusion notebook."""
import json
from pathlib import Path
import sys
import textwrap


cells = []


def md(value):
    cells.append({'cell_type': 'markdown', 'metadata': {},
                  'source': textwrap.dedent(value).strip().splitlines(keepends=True)})


def code(value):
    cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None,
                  'outputs': [], 'source': textwrap.dedent(value).strip().splitlines(keepends=True)})


md(r'''
# Spatial heat diffusion driven by an 8×8 input pattern

This notebook models a provisional **10 mm × 10 mm sample** centred on a **25 mm × 25 mm platform**. It uses local Gaussian heaters with a 5.5 µm initial radius, a 63 µm diffusion **diameter at 10 ms**, and an editable 8×8 array of heater powers. It calculates illustrative input-pattern and heat-coverage fields of view (FOVs), evolves the spatial temperature, and compares two histories with the same current input. This standalone comparison retains its 10 ms heating intervals; the diffusion-driven phase verification uses 20 ms per input.

This is a two-dimensional, linear, phenomenological model. Neither the material, thickness, heating power, refractive index, camera magnification nor the measured definition of the 63 µm diameter has been supplied. Therefore all inferred diffusivities, heater pitches, temperatures and FOVs below are conditional examples, not calibrated measurements. **No camera-to-SLM feedback is used.**

Run the notebook in the `thermal_optical_rc` directory with `thermal_diffusion_2d.py`, NumPy and Matplotlib available. All lengths below are on the sample plane unless explicitly called platform or sensor dimensions.
''')

md(r'''
## 1. Sample geometry and the meaning of 63 µm

The 25 mm platform size is not a 25 µm pixel pitch. If the 10 mm sample is centred, its platform margin is 7.5 mm per side. Neither dimension determines the sample-plane pitch of the input pattern.

For a **free, instantaneous Gaussian temperature increment** in an infinite uniform 2-D medium, take the initial temperature profile as
\[
T(r,0)=T_0\exp(-r^2/w_0^2),\qquad
w(t)^2=w_0^2+4\alpha t.
\]
Here \(w_0=5.5\,\mu\mathrm m\) is the assumed **1/e temperature radius**, not a measured laser beam FWHM. The diameter at a later time depends on the temperature threshold: choose `"1/e"` or `"FWHM"` below. Since the user's 63 µm diameter was not assigned a threshold, `"1/e"` is a provisional assumption.

Inferring \(\alpha\) from one width and time depends strongly on the heating protocol. The notebook calculates **both** a free-pulse calibration and a calibration for a Gaussian heater that stays on continuously for 10 ms, and lets you select either. The latter integrates contributions from different heat ages and does not produce a single Gaussian profile. Multilayer structure, 3-D diffusion, heat loss or a differently defined experimental diameter would require further fitting. Neither inferred \(\alpha\) is an independent material measurement.
''')

code('''
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from thermal_diffusion_2d import (
    HeatDiffusion2D, diffusivity_from_gaussian_diameter, gaussian_diameter,
    diffusivity_from_continuous_source, continuous_source_diameter,
    continuous_source_profile_ratio,
    pattern_geometry, patch_shape,
)

plt.rcParams['figure.dpi'] = 110
SAMPLE_SIDE_MM = 10.0
PLATFORM_SIDE_MM = 25.0
INITIAL_HEAT_RADIUS_UM = 5.5    # assumed 1/e temperature radius; try 5–6 um
DIAMETER_AT_10MS_UM = 63.0     # measured/assumed temperature diameter
DIAMETER_DEFINITION = '1/e'    # '1/e' or 'FWHM'; ask how 63 um was measured
CALIBRATION_TIME_MS = 10.0
CALIBRATION_MODE = 'free_pulse' # 'free_pulse' or 'continuous_source'
alpha_pulse = diffusivity_from_gaussian_diameter(
    INITIAL_HEAT_RADIUS_UM, DIAMETER_AT_10MS_UM, CALIBRATION_TIME_MS,
    definition=DIAMETER_DEFINITION,
)
alpha_held = diffusivity_from_continuous_source(
    INITIAL_HEAT_RADIUS_UM, DIAMETER_AT_10MS_UM, CALIBRATION_TIME_MS,
    definition=DIAMETER_DEFINITION,
)
if CALIBRATION_MODE not in ['free_pulse', 'continuous_source']:
    raise ValueError('Unknown calibration mode')
alpha = alpha_pulse if CALIBRATION_MODE == 'free_pulse' else alpha_held
protocol_diameter = gaussian_diameter if CALIBRATION_MODE == 'free_pulse' else continuous_source_diameter
print(f'Sample: {SAMPLE_SIDE_MM:g} × {SAMPLE_SIDE_MM:g} mm')
print(f'Platform: {PLATFORM_SIDE_MM:g} × {PLATFORM_SIDE_MM:g} mm')
print(f'Margin per side, if centred: {(PLATFORM_SIDE_MM-SAMPLE_SIDE_MM)/2:g} mm')
print(f'Assumed initial 1/e radius: {INITIAL_HEAT_RADIUS_UM:g} µm')
print(f'Free-pulse fitted alpha:       {alpha_pulse:.5e} m²/s')
print(f'Continuous-heating fitted alpha: {alpha_held:.5e} m²/s')
print(f'Selected {CALIBRATION_MODE} alpha: {alpha:.5e} m²/s')
print(f"{'Elapsed time':>14} {'Free-pulse diameter':>22} {'Continuously heated diameter':>31}")
for ms in [0., 10., 20., 30.]:
    pulse = gaussian_diameter(INITIAL_HEAT_RADIUS_UM, alpha, ms, DIAMETER_DEFINITION)
    held = continuous_source_diameter(INITIAL_HEAT_RADIUS_UM, alpha, ms, DIAMETER_DEFINITION)
    held_text = 'undefined at t=0' if ms == 0 else f'{held:.2f} µm'
    print(f'{ms:>11.0f} ms {pulse:>19.2f} µm {held_text:>31}')
print('Both columns use the selected alpha; the held-source diameter is measured while heating remains on.')
print('There is no sharp outer edge; all diameters depend on their stated threshold.')
''')

md(r'''
For a free pulse, the diameter grows approximately as \(\sqrt{t}\) once the initial spot is small compared with the broadened spot. A continuously heated spot has a different profile because recent and older heat coexist. Multiplying 63 µm by three is not supported by either of these models. “The whole sample is affected in 30 ms” also cannot be concluded: the 10 mm sample width is much larger than these estimated diameters. Heat-kernel tails do not have a strict cutoff. See the [heat-equation Gaussian kernel](https://math.nyu.edu/~tabak/PDEs/The_Heat_Equation.pdf).
''')

code('''
times = np.linspace(0, 30, 151)
diameters = [gaussian_diameter(INITIAL_HEAT_RADIUS_UM, alpha, t, DIAMETER_DEFINITION) for t in times]
held_times = times[1:]  # at t=0 the continuously heated temperature is zero
held_diameters = [continuous_source_diameter(INITIAL_HEAT_RADIUS_UM, alpha, t, DIAMETER_DEFINITION) for t in held_times]
fig, ax = plt.subplots(figsize=(7, 3.5), constrained_layout=True)
ax.plot(times, diameters, label=f'Free pulse, {DIAMETER_DEFINITION} diameter')
ax.plot(held_times, held_diameters, label=f'Continuous heating, {DIAMETER_DEFINITION} diameter')
ax.scatter([10, 30], [63, 3*63], marker='x', s=70, color='tab:red',
           label='63 µm; linear ×3 comparison')
ax.set(xlabel='time since pulse / heating start (ms)', ylabel='temperature-profile diameter (µm)',
       title='Thermal spreading is not linear in time')
ax.grid(alpha=.25); ax.legend(); plt.show()
''')

md(r'''
## 2. Verify a single pulse in the numerical solver

The numerical grid solves the 2-D diffusion equation by a Fourier spectral update. This section starts with one Gaussian temperature pulse, then lets it diffuse freely. Colour maps are normalized **individually** so the changing spatial width is visible; each title separately reports the remaining peak. The peak decreases even without heat loss because heat spreads across a larger area.

The solver uses a padded, periodic computational patch; it does not simulate the actual 10 mm sample edge. The printed boundary ratio is a warning indicator, not a rigorous boundary-error bound.
''')

code('''
single_dx = 2.
max_single_radius = gaussian_diameter(INITIAL_HEAT_RADIUS_UM, alpha, 30., '1/e')/2
single_half_width = max(400., 4.25*max_single_radius)
single_n = 2*int(np.ceil(single_half_width/single_dx))
single = HeatDiffusion2D((single_n, single_n), dx_um=single_dx, diffusivity_m2_s=alpha)
single_T = single.gaussian_pulse(INITIAL_HEAT_RADIUS_UM)
single_frames = [single_T.copy()]
for _ in range(3):
    single_T = single.advance(single_T, 10.)
    single_frames.append(single_T.copy())
print(f"{'Time':>9} {'Peak / initial':>17} {'Integrated heat / initial':>27} {'Boundary / max':>18}")
for t, T in zip([0, 10, 20, 30], single_frames):
    print(f'{t:>6} ms {T.max()/single_frames[0].max():>17.4f}'
          f'{T.sum()/single_frames[0].sum():>27.6f}{single.boundary_fraction(T):>18.2e}')
fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), constrained_layout=True)
display_half_width = max(150., 1.35*max_single_radius)
window = np.abs(single.x_um) <= display_half_width
for ax, t, T in zip(axes, [0, 10, 20, 30], single_frames):
    view = T[np.ix_(window, window)]
    im = ax.imshow(view/T.max(), origin='lower', extent=(-display_half_width, display_half_width, -display_half_width, display_half_width),
                   cmap='inferno', vmin=0, vmax=1)
    radius = gaussian_diameter(INITIAL_HEAT_RADIUS_UM, alpha, t, '1/e')/2
    ax.add_patch(Circle((0, 0), radius, fill=False, edgecolor='cyan', lw=.8))
    ax.set(title=f'{t} ms, peak={T.max():.3f}', xlabel='x (µm)', ylabel='y (µm)')
fig.colorbar(im, ax=axes, label='temperature / each frame peak', shrink=.7)
plt.show()
''')

md(r'''
## 3. Determine an illustrative 8×8 pitch and FOV

The input image controls which of the 64 heater positions are active. A binary image and the 63 µm width **do not uniquely determine** the physical distance between positions; imaging magnification or a measured sample-plane scale is still needed. The default below is a **design choice**, not a measured pitch: make the adjacent heater-centre spacing equal to the 63 µm diameter at 10 ms.

For a regular \(N_y\times N_x\) lattice of pitch \(p\), the centre span is \((N-1)p\); the cell-layout FOV is \(Np\). To estimate a region containing the individual **free-pulse 1/e contours** at 30 ms, add the 30 ms 1/e diameter to the centre span. This geometrical envelope is not a sharp boundary, and overlapping or continuously heated spots can change the combined temperature profile.

The **camera FOV** additionally requires camera sensor dimensions and sample-to-camera magnification. Input-layout FOV, simulated heat extent and actual camera FOV are different quantities. See [Teledyne: camera field of view](https://www.teledynevisionsolutions.com/en-ca/learn/learning-center/imaging-fundamentals/camera-field-of-view/).
''')

code('''
PATTERN_SHAPE = (8, 8)
SPACING_CHOICE = 'diameter_10ms'  # 'radius_10ms', 'diameter_10ms', 'diameter_30ms', 'custom'
CUSTOM_SPACING_UM = 80.0         # used only when SPACING_CHOICE == 'custom'
d10 = protocol_diameter(INITIAL_HEAT_RADIUS_UM, alpha, 10., DIAMETER_DEFINITION)
d30 = protocol_diameter(INITIAL_HEAT_RADIUS_UM, alpha, 30., DIAMETER_DEFINITION)
d10_one_e = gaussian_diameter(INITIAL_HEAT_RADIUS_UM, alpha, 10., '1/e')
d30_one_e = gaussian_diameter(INITIAL_HEAT_RADIUS_UM, alpha, 30., '1/e')
spacing_options = {'radius_10ms': d10/2, 'diameter_10ms': d10,
                   'diameter_30ms': d30, 'custom': CUSTOM_SPACING_UM}
if SPACING_CHOICE not in spacing_options: raise ValueError('Unknown spacing choice')
pitch_um = float(spacing_options[SPACING_CHOICE])
print(f"{'Spacing design':<23}{'pitch (µm)':>13}{'8×8 cells (µm)':>20}{'pulse neighbour':>20}{'held neighbour':>19}")
for name in ['radius_10ms', 'diameter_10ms', 'diameter_30ms']:
    pitch = spacing_options[name]
    geo = pattern_geometry(PATTERN_SHAPE, pitch, SAMPLE_SIDE_MM)
    # Ratio from ONE free pulse at an adjacent centre, not a multi-spot temperature.
    ratio = np.exp(-(pitch/(d10_one_e/2))**2)
    held_ratio = continuous_source_profile_ratio(pitch, INITIAL_HEAT_RADIUS_UM, alpha, 10.)
    print(f'{name:<23}{pitch:>13.2f}{geo["cell_fov_um"][1]:>20.2f}{ratio:>20.4f}{held_ratio:>19.4f}')
layout = pattern_geometry(PATTERN_SHAPE, pitch_um, SAMPLE_SIDE_MM)
if not layout['cell_fov_fits_sample']:
    raise ValueError('The assumed 8×8 layout exceeds the sample: change the spacing or sample size.')
single_pulse_envelope = tuple(span+d30_one_e for span in layout['center_span_um'])
one_percent_envelope = tuple(span+d30_one_e*np.sqrt(np.log(100)) for span in layout['center_span_um'])
print(f'\\nChosen design pitch: {pitch_um:.2f} µm (illustrative, not an optical calibration)')
print(f'Centre span, y × x: {layout["center_span_um"][0]:.2f} × {layout["center_span_um"][1]:.2f} µm')
print(f'Input cell-layout FOV, y × x: {layout["cell_fov_um"][0]:.2f} × {layout["cell_fov_um"][1]:.2f} µm')
print(f'30 ms single-pulse 1/e contour envelope, y × x: {single_pulse_envelope[0]:.2f} × {single_pulse_envelope[1]:.2f} µm')
print(f'30 ms single-pulse 1% contour envelope, y × x: {one_percent_envelope[0]:.2f} × {one_percent_envelope[1]:.2f} µm')

# Supply actual sensor shape, sensor pixel pitch, and sensor-size/sample-size magnification if known.
CAMERA_SHAPE = None             # example format: (ny, nx), sensor pixels
CAMERA_PIXEL_PITCH_UM = None    # camera sensor pitch, not sample or SLM pitch
CAMERA_MAGNIFICATION = None     # image size on sensor / size on sample
if any(v is None for v in [CAMERA_SHAPE, CAMERA_PIXEL_PITCH_UM, CAMERA_MAGNIFICATION]):
    print('Actual camera FOV: undetermined (sensor shape, pixel pitch and magnification are needed).')
else:
    camera_fov = tuple(n*CAMERA_PIXEL_PITCH_UM/CAMERA_MAGNIFICATION for n in CAMERA_SHAPE)
    print(f'Camera FOV on sample, y × x: {camera_fov[0]:.2f} × {camera_fov[1]:.2f} µm')
    print('Covers 30 ms single-pulse 1/e envelope:', all(a >= b for a, b in zip(camera_fov, single_pulse_envelope)))

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
axes[0].add_patch(Rectangle((-PLATFORM_SIDE_MM/2, -PLATFORM_SIDE_MM/2), PLATFORM_SIDE_MM, PLATFORM_SIDE_MM,
                            facecolor='lightgray', edgecolor='gray', label='25 mm platform'))
axes[0].add_patch(Rectangle((-SAMPLE_SIDE_MM/2, -SAMPLE_SIDE_MM/2), SAMPLE_SIDE_MM, SAMPLE_SIDE_MM,
                            facecolor='#deebf7', edgecolor='steelblue', label=f'{SAMPLE_SIDE_MM:g} mm sample'))
cell_y, cell_x = layout['cell_fov_um']
axes[0].add_patch(Rectangle((-cell_x/2000, -cell_y/2000), cell_x/1000, cell_y/1000,
                            facecolor='tomato', edgecolor='darkred', label='input layout'))
axes[0].annotate('input layout', xy=(0, 0), xytext=(3, -5),
                 arrowprops=dict(arrowstyle='->', color='darkred'), color='darkred')
global_limit = max(SAMPLE_SIDE_MM, PLATFORM_SIDE_MM)*.54
axes[0].set(xlim=(-global_limit, global_limit), ylim=(-global_limit, global_limit), title='Centred sample and platform',
            xlabel='sample x (mm)', ylabel='sample y (mm)'); axes[0].set_aspect('equal')
axes[0].legend(fontsize=8, loc='upper right')
positions = (np.arange(PATTERN_SHAPE[0])-(PATTERN_SHAPE[0]-1)/2)*pitch_um
X, Y = np.meshgrid(positions, positions)
axes[1].scatter(X, Y, s=12, color='black', label='possible heater centres')
for size, style, label in [
    (layout['cell_fov_um'], '-', 'input cell-layout FOV'),
    (single_pulse_envelope, '--', '30 ms 1/e pulse envelope'),
    (one_percent_envelope, ':', '30 ms 1% pulse envelope'),
]:
    sy, sx = size
    axes[1].add_patch(Rectangle((-sx/2, -sy/2), sx, sy, fill=False, linestyle=style, lw=1.5, label=label))
limit = max(one_percent_envelope)*.58
axes[1].set(xlim=(-limit, limit), ylim=(-limit, limit), title='Illustrative 8×8 layout',
            xlabel='sample x (µm)', ylabel='sample y (µm)'); axes[1].set_aspect('equal')
axes[1].legend(fontsize=7, loc='upper right'); plt.show()
''')

md(r'''
## 4. Map an input pattern to heating positions

The 8×8 patterns below are editable examples of **relative absorbed heating power**. Replace `input_patterns` with an 8×8 array or a sequence of 8×8 arrays (values between 0 and 1), or load them from a `.npy` file. Nonzero values place a Gaussian heating source at the corresponding sample-plane lattice position. The actual pitch must ultimately be measured or set by the optical imaging system.

**Physical assumption:** a phase-only SLM with phase 0 or \(\pi\) does not, by itself, make a corresponding 0/1 absorbed-power map. The example assumes a separately patterned pump or a known/calibrated mapping from the optical input to local absorption. No such coupling has yet been established here.
''')

code('''
rows, cols = np.indices(PATTERN_SHAPE)
# Example 8×8 input powers. Replace with measured/derived sample-plane absorption patterns.
pattern_A = ((cols == 1) | (cols == 6)).astype(float)
pattern_B = ((rows == 1) | (rows == 6)).astype(float)
pattern_C = ((rows == 3) | (cols == 3)).astype(float)
input_patterns = np.stack([pattern_A, pattern_B, pattern_C])
PATTERN_FILE = None  # optional: a .npy array with shape (8, 8) or (time, 8, 8)
if PATTERN_FILE is not None:
    input_patterns = np.load(PATTERN_FILE, allow_pickle=False)
input_patterns = np.asarray(input_patterns, dtype=float)
if input_patterns.ndim == 2:
    input_patterns = input_patterns[None, ...]
if input_patterns.ndim != 3 or input_patterns.shape[1:] != PATTERN_SHAPE or not len(input_patterns) or not np.isfinite(input_patterns).all():
    raise ValueError('input_patterns must be finite with shape (time, 8, 8), time >= 1')
if np.any((input_patterns < 0) | (input_patterns > 1)):
    raise ValueError('heater power values must be between 0 and 1')
# The A/B/C history comparison uses the first three patterns, cycling if fewer are supplied.
demo_patterns = input_patterns[np.arange(3) % len(input_patterns)]
pattern_A, pattern_B, pattern_C = demo_patterns
active_union = np.any(input_patterns > 0, axis=0)
if active_union.any():
    active_y, active_x = np.nonzero(active_union)
    active_span = ((active_y.max()-active_y.min())*pitch_um, (active_x.max()-active_x.min())*pitch_um)
    active_envelope = tuple(span+d30_one_e for span in active_span)
    print(f'Active positions across the supplied sequence: {int(active_union.sum())} / {active_union.size}')
    print(f'Active-centre span, y × x: {active_span[0]:.2f} × {active_span[1]:.2f} µm')
    print(f'Active-position 30 ms free-pulse 1/e envelope, y × x: {active_envelope[0]:.2f} × {active_envelope[1]:.2f} µm')
else:
    print('The supplied sequence has no active heaters.')

DX_UM = 1.5                   # numerical grid, not camera or SLM pixel pitch
STEP_MS = 10.0               # each input pattern drives the heaters for 10 ms
PEAK_HEAT_RATE = 1000.0       # relative temperature units per second; not kelvin/s
LOSS_TAU_MS = None            # set a calibrated positive value to include uniform heat loss
TOTAL_DURATION_MS = max(6, len(input_patterns)+3)*STEP_MS
rmax = gaussian_diameter(INITIAL_HEAT_RADIUS_UM, alpha, TOTAL_DURATION_MS, '1/e')/2
guard_um = rmax*np.sqrt(np.log(1e4))
grid_shape = patch_shape(PATTERN_SHAPE, pitch_um, guard_um, DX_UM)
if any(n*DX_UM > SAMPLE_SIDE_MM*1000 for n in grid_shape):
    raise ValueError('The padded computational patch exceeds the sample; a different boundary model is needed.')
if np.prod(grid_shape) > 4_000_000:
    raise ValueError('The requested duration/grid would exceed 4 million pixels; shorten the sequence or explicitly choose a coarser DX_UM and validate convergence.')
sim = HeatDiffusion2D(grid_shape, DX_UM, alpha, loss_tau_ms=LOSS_TAU_MS)
sources = [sim.heater_source(p, pitch_um, INITIAL_HEAT_RADIUS_UM, PEAK_HEAT_RATE)
           for p in demo_patterns]
print(f'Input sequence: {len(input_patterns)} pattern(s); A/B/C demo uses the first three, cycling if necessary.')
print(f'Numerical patch shape: {sim.shape}; spacing: {DX_UM:g} µm / numerical pixel')
print(f'Numerical patch FOV: {sim.shape[0]*DX_UM:.1f} × {sim.shape[1]*DX_UM:.1f} µm')
print(f'Source on-time per pattern: {STEP_MS:g} ms; losses: {LOSS_TAU_MS}')
''')

code('''
fig, axes = plt.subplots(1, 4, figsize=(14, 3.5), constrained_layout=True)
layout_width = np.array(layout['cell_fov_um'])
extent_pattern = (-layout_width[1]/2, layout_width[1]/2, -layout_width[0]/2, layout_width[0]/2)
for ax, p, label in zip(axes[:3], demo_patterns, ['A', 'B', 'C']):
    im = ax.imshow(p, origin='lower', cmap='gray', vmin=0, vmax=1, extent=extent_pattern)
    ax.set(title=f'Input power {label}', xlabel='sample x (µm)', ylabel='sample y (µm)')
extent_grid = (sim.x_um[0], sim.x_um[-1], sim.y_um[0], sim.y_um[-1])
source_im = axes[3].imshow(sources[0], origin='lower', cmap='inferno', extent=extent_grid)
axes[3].set(title='Heater source A', xlabel='sample x (µm)', ylabel='sample y (µm)')
fig.colorbar(source_im, ax=axes[3], label='relative heat rate / s', shrink=.7)
plt.show()
''')

md(r'''
## 5. Evolve the temperature with two input histories

On the padded sample-plane patch the model solves
\[
\partial_t T=\alpha\nabla^2T - T/\tau_{\rm loss}+q_k(x,y),
\]
with each \(q_k\) held constant over one 10 ms input step. The Fourier update integrates the diffusion and held source over that step, rather than treating an entire 10 ms heating interval as an instantaneous pulse. `LOSS_TAU_MS=None` removes the last term. With no loss, total heat in this periodic 2-D patch is conserved after the heaters turn off; local temperature can still fall as heat spreads. The eventual globally uniform mode in this model is not an experimental prediction for the whole sample.

The diameter calibrations above assume no heat loss. Enabling a loss term changes the continuously heated profile, so a measured diameter must be fitted again with that loss included.

The two runs below use **A → B → C** and **B → A → C**, followed by three unheated steps. They share the same current input C at 20–30 ms. A difference in the 30 ms temperature maps shows dependence on the prior heat inputs in this model; it does not by itself establish measurable optical memory in the real material.
''')

code('''
def evolve_sources(source_order):
    T = np.zeros(sim.shape)
    fields = [T.copy()]
    for source in source_order:
        T = sim.advance(T, STEP_MS, source)
        fields.append(T.copy())
    return fields

qA, qB, qC = sources
history_ABC = evolve_sources([qA, qB, qC, None, None, None])
history_BAC = evolve_sources([qB, qA, qC, None, None, None])
times_ms = np.arange(len(history_ABC))*STEP_MS
print(f"{'Time':>9}{'peak ABC':>15}{'heat sum ABC':>18}{'boundary / peak':>19}")
for t, T in zip(times_ms, history_ABC):
    print(f'{t:>6.0f} ms{T.max():>15.5f}{T.sum()*DX_UM**2:>18.5f}{sim.boundary_fraction(T):>19.3e}')
history_norm = np.linalg.norm(history_ABC[3])
relative_history_difference = np.linalg.norm(history_ABC[3]-history_BAC[3]) / history_norm if history_norm else 0.
print(f'Relative temperature difference at 30 ms with the same current input C: {relative_history_difference:.4f}')
temperature_30 = history_ABC[3]
if temperature_30.max() > 0:
    threshold_fraction = .01  # illustrative; use a measured detection threshold when available
    hot_y, hot_x = np.nonzero(temperature_30 >= threshold_fraction*temperature_30.max())
    bounds = (sim.y_um[hot_y.min()]-DX_UM/2, sim.y_um[hot_y.max()]+DX_UM/2,
              sim.x_um[hot_x.min()]-DX_UM/2, sim.x_um[hot_x.max()]+DX_UM/2)
    print(f'Combined 30 ms temperature ≥1% of its peak spans {(bounds[1]-bounds[0]):.2f} × {(bounds[3]-bounds[2]):.2f} µm (y × x).')
    print(f'Bounding coordinates: y=[{bounds[0]:.2f}, {bounds[1]:.2f}], x=[{bounds[2]:.2f}, {bounds[3]:.2f}] µm.')
    print('This 1% FOV uses an illustrative relative threshold, not a calibrated camera sensitivity.')
if max(sim.boundary_fraction(T) for T in history_ABC+history_BAC) > .01:
    print('WARNING: boundary temperature exceeds 1% of the map peak; increase guard and repeat.')
else:
    print('Boundary temperature remains below 1% of each map peak in this example; periodic wrap still needs convergence checks.')
''')

code('''
selected = [1, 2, 3, 6]
vmax = max(history_ABC[i].max() for i in selected)
fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), constrained_layout=True)
for ax, i in zip(axes, selected):
    im = ax.imshow(history_ABC[i], origin='lower', cmap='inferno', vmin=0, vmax=vmax, extent=extent_grid)
    ax.set(title=f'{times_ms[i]:.0f} ms', xlabel='sample x (µm)', ylabel='sample y (µm)')
fig.colorbar(im, ax=axes, label='relative temperature', shrink=.7)
fig.suptitle('Pattern history A → B → C, then heaters off'); plt.show()

Ta, Tb = history_ABC[3], history_BAC[3]
delta = Ta-Tb
common_max = max(Ta.max(), Tb.max(), 1e-12)
diff_max = max(np.max(np.abs(delta)), 1e-12)
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
for ax, T, title in zip(axes[:2], [Ta, Tb], ['A → B → C', 'B → A → C']):
    common = ax.imshow(T, origin='lower', cmap='inferno', vmin=0, vmax=common_max, extent=extent_grid)
    ax.set(title=title, xlabel='sample x (µm)', ylabel='sample y (µm)')
fig.colorbar(common, ax=axes[:2], label='relative temperature', shrink=.7)
diff = axes[2].imshow(delta, origin='lower', cmap='RdBu_r', vmin=-diff_max, vmax=diff_max, extent=extent_grid)
axes[2].set(title='Difference at 30 ms', xlabel='sample x (µm)', ylabel='sample y (µm)')
fig.colorbar(diff, ax=axes[2], label='relative temperature difference', shrink=.7)
plt.show()
''')

md(r'''
## 6. Run the complete input-pattern sequence

Unlike the A/B/C comparison, this cell applies **every** supplied input pattern in order. It stores only a few selected temperature maps, not every full image. A single input image is also accepted. The final three steps have no applied heat; for a long sequence, memory use and runtime grow because a larger padded domain is required.
''')

code('''
selected_inputs = sorted({0, len(input_patterns)//2, len(input_patterns)-1})
sequence_snapshots, sequence_titles = [], []
sequence_T = np.zeros(sim.shape)
peak_trace, boundary_trace = [], []
for i, pattern in enumerate(input_patterns):
    source = sources[i] if i < 3 and np.array_equal(pattern, demo_patterns[i]) else sim.heater_source(
        pattern, pitch_um, INITIAL_HEAT_RADIUS_UM, PEAK_HEAT_RATE)
    sequence_T = sim.advance(sequence_T, STEP_MS, source)
    peak_trace.append(float(sequence_T.max()))
    boundary_trace.append(sim.boundary_fraction(sequence_T))
    if i in selected_inputs:
        sequence_snapshots.append(sequence_T.copy())
        sequence_titles.append(f'after input {i+1}\\n{(i+1)*STEP_MS:g} ms')
for _ in range(3):
    sequence_T = sim.advance(sequence_T, STEP_MS)
    peak_trace.append(float(sequence_T.max()))
    boundary_trace.append(sim.boundary_fraction(sequence_T))
sequence_snapshots.append(sequence_T.copy())
sequence_titles.append(f'after cooling\\n{(len(input_patterns)+3)*STEP_MS:g} ms')
print(f'Applied {len(input_patterns)} input pattern(s); max boundary/peak = {max(boundary_trace):.3e}')
if max(boundary_trace) > .01:
    print('WARNING: increase the spatial guard and check convergence.')
vmax = max(max(T.max() for T in sequence_snapshots), 1e-12)
fig, axes = plt.subplots(1, len(sequence_snapshots), figsize=(3.5*len(sequence_snapshots), 3.5),
                         squeeze=False, constrained_layout=True)
for ax, T, title in zip(axes.ravel(), sequence_snapshots, sequence_titles):
    im = ax.imshow(T, origin='lower', cmap='inferno', vmin=0, vmax=vmax, extent=extent_grid)
    ax.set(title=title, xlabel='sample x (µm)', ylabel='sample y (µm)')
fig.colorbar(im, ax=list(axes.ravel()), label='relative temperature', shrink=.7); plt.show()
''')

md(r'''
## 7. Optional numerical export

Set `SAVE_TEMPERATURE_MAPS=True` to save the example histories, final sequence temperature, coordinates, input patterns and assumptions in a NumPy archive. The values are relative temperatures and remain specific to this model; the archive is not an experimental temperature calibration.
''')

code('''
SAVE_TEMPERATURE_MAPS = False
if SAVE_TEMPERATURE_MAPS:
    np.savez_compressed(
        'spatial_heat_diffusion_results.npz',
        temperature_ABC=np.stack(history_ABC), temperature_BAC=np.stack(history_BAC),
        history_times_ms=times_ms, sequence_final_temperature=sequence_T,
        sequence_final_time_ms=(len(input_patterns)+3)*STEP_MS,
        input_patterns=input_patterns, sample_x_um=sim.x_um, sample_y_um=sim.y_um,
        diffusivity_m2_s=alpha, diameter_definition=DIAMETER_DEFINITION,
        calibration_mode=CALIBRATION_MODE, heater_1e_radius_um=INITIAL_HEAT_RADIUS_UM,
        pitch_um=pitch_um, source_rate_relative_per_s=PEAK_HEAT_RATE,
        source_step_ms=STEP_MS, loss_tau_ms=np.nan if LOSS_TAU_MS is None else LOSS_TAU_MS,
    )
    print('Saved spatial_heat_diffusion_results.npz (relative temperature units).')
else:
    print('Temperature archive not saved; set SAVE_TEMPERATURE_MAPS=True to export it.')
''')

md(r'''
## 8. What is still needed for an optical experiment?

* Measure the sample-plane heater pitch and the thermal-profile diameter definition, and confirm whether the 63 µm value refers to a free pulse or heating during a 10 ms exposure.
* Measure the camera sensor dimensions and sample-to-sensor magnification to calculate its actual FOV and compare it with the heated area.
* Specify material diffusivity or conductivity, density and heat capacity, absorption, sample thickness, contact with the platform, out-of-plane losses and boundary conditions. The present 2-D patch is a first model, not a 10 mm full-plate calculation.
* Establish how the input pattern creates spatial absorption. To translate temperature into optical phase, one also needs the thermo-optic coefficient, optical wavelength and temperature distribution through the optical path, or a measured temperature-to-phase calibration.

No prediction or trained RC readout is included in this heat-only notebook. It supplies a spatial, input-driven thermal state that could later be coupled to a separately specified optical transmission and camera model.
''')

notebook = {
    'cells': cells,
    'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                 'language_info': {'name': 'python', 'version': '3'}},
    'nbformat': 4, 'nbformat_minor': 4,
}
output = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('spatial_heat_diffusion.ipynb')
output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1)+'\n', encoding='utf-8')
