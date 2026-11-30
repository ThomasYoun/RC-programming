"""Generate the phase-only optical perturbation verification notebook."""
import json
from pathlib import Path
import sys
import textwrap

cells = []

def md(text):
    cells.append({'cell_type': 'markdown', 'metadata': {},
                  'source': textwrap.dedent(text).strip().splitlines(keepends=True)})

def code(text):
    cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None,
                  'outputs': [], 'source': textwrap.dedent(text).strip().splitlines(keepends=True)})

md(r'''
# Phase-only verification of a dynamic scattering medium

Sections 1–5 start directly from an initially random, fading optical phase map and an externally driven phase increment. Section 6 adds a separate input-driven spatially diffusing effective phase, a provisional 10 mm sample, and 20 ms input steps. Neither example uses a calibrated refractive-index change or electronic feedback. This is **not yet a reservoir-computing benchmark** and does not by itself validate a physical thermo-optic material.

Run with `phase_only_optics.py`, `optical_physical_memory.py`, `thermal_diffusion_2d.py` and `diffusive_phase_verification.py` in the same directory. Requirements: NumPy, PyTorch, Matplotlib, and Jupyter.
''')
md(r'''
## 1. Phase state and increments

At observation step \(k\), the entire unwrapped phase map \(\Phi_k(x,y)\) is observed. The external signal \(u_k\in[0,1]\) writes a direct increment \(\delta q_k=2\pi u_k\) **after** the observation:
\[
\Phi_{k+1}(x,y)=a\Phi_k(x,y)+2\pi u_kG(x,y),\qquad a=e^{-\Delta t/\tau}.
\]

Here \(\Phi_0(x,y)\) is sampled once, independently per pixel, from \(U[0,6\pi)\), interpreted as an **unwrapped initial perturbation relative to zero**. The maximum \(6\pi\) is an adjustable illustration, not a calibrated value. The corresponding wrapped phase alone would not determine its later decay: initial values differing by \(2\pi\) have the same optical phase initially but different later unwrapped states. This chosen distribution and exponential decay are assumptions, not a unique physical reconstruction.

We separate \(\Phi_k=a^k\Phi_0+q_kG\), with \(q_0=0\) and \(q_{k+1}=aq_k+2\pi u_k\). Both initial and driven components use the same \(\tau\) in this simple example. Time, phase gain, and \(\tau\) are uncalibrated. The increment spans \([0,2\pi]\) at the maximum of \(G\); the local increment is \(2\pi u_kG(x,y)\). State evolution remains unwrapped; wrapped maps display the phase modulo \(2\pi\). The optical screen is \(D_k=e^{i\Phi_k}\).
''')
code('''
import numpy as np
import matplotlib.pyplot as plt
import torch
from phase_only_optics import (PhaseOnlyOptics, radial_profile, phase_trace,
                               phase_map_trace, wrap_phase, intensity_correlation)

torch.set_num_threads(1)
plt.rcParams['figure.dpi'] = 110
n_steps, dt, tau = 80, 1.0, 12.0
shape = (128, 128)
core_radius, support_fraction = 0.12, 0.8
G = radial_profile(shape, core_radius=core_radius, support_fraction=support_fraction)
initial_phase_max = 6*np.pi  # adjustable upper limit of the unwrapped initial phase
initial_phase = np.random.default_rng(2026).uniform(0, initial_phase_max, size=shape)
u = np.zeros(n_steps)
rng = np.random.default_rng(7)
u[4:25] = rng.uniform(0, 1, 21)
u[35:55] = rng.uniform(0, 1, 20)
beta = 2*np.pi  # u=0 -> 0 rad; u=1 -> 2π rad at the peak of G
increments = beta*u
q, q_next = phase_trace(n_steps, tau, dt, initial_phase=0, increments=increments)
total_phase, initial_decay, driven_phase = phase_map_trace(initial_phase, increments, G, tau, dt)
t = np.arange(n_steps)*dt
pixel = (shape[0]//2, shape[1]//2)
fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
axes[0].step(t, u, where='post', label='external input u[k]')
axes[0].set(ylabel='u[k]', title='External input writes phase after the current observation')
axes[1].stem(t, increments/np.pi, basefmt=' ')
axes[1].set(ylabel='increment / π')
axes[2].plot(t, initial_decay[:, pixel[0], pixel[1]]/np.pi, label='decaying initial phase')
axes[2].plot(t, driven_phase[:, pixel[0], pixel[1]]/np.pi, label='input-driven phase')
axes[2].plot(t, total_phase[:, pixel[0], pixel[1]]/np.pi, label='total unwrapped phase')
axes[2].plot(t, wrap_phase(total_phase[:, pixel[0], pixel[1]])/np.pi, '--', label='total modulo 2π')
axes[2].set(xlabel='time step k', ylabel='phase / π', title='Example pixel near screen center')
for ax in axes: ax.grid(alpha=.25)
axes[0].legend(); axes[2].legend(ncol=2); plt.show()
print(f'Decay factor per step: {np.exp(-dt/tau):.5f}')
print(f'Initial phase range: {initial_phase.min():.4f} to {initial_phase.max():.4f} rad')
print(f'First nonzero input at k=4: q[4]={q[4]:.3f}, q[5]={q[5]:.3f} rad')
''')
md(r'''
## 2. An inverse-radius phase profile

Let \(r\) denote distance from the center of the phase-screen plane, **not** distance between a source and detector. We assume the normalized effective perturbation
\[
G(r)\propto\frac{1}{\sqrt{r^2+r_c^2}},\qquad \max G=1.
\]
The finite core \(r_c\) avoids a singularity. We retain the previous approximate **80% screen support**; outside it \(G=0\). The hard support edge is a modeling choice, not a prediction of heat diffusion. Coordinates and core size are dimensionless. Here \(1/r\) describes an assumed **projected phase perturbation**, not the absolute refractive index or an optical scattering Green function. Deriving a projected phase from a three-dimensional \(\Delta n\) requires integrating along the actual light paths.
''')
code('''
coords = np.linspace(-1, 1, shape[1])
fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
im = axes[0].imshow(G, origin='lower', extent=[-1, 1, -1, 1], cmap='inferno', vmin=0, vmax=1)
axes[0].set(title='Normalized inverse-radius profile G', xlabel='x', ylabel='y')
fig.colorbar(im, ax=axes[0], label='G')
axes[1].plot(coords, G[shape[0]//2])
axes[1].set(title='Central profile (hard support edge)', xlabel='x', ylabel='G')
axes[1].grid(alpha=.25); plt.show()
print(f'Actual discrete support: {np.count_nonzero(G)/G.size:.2%}')
''')
md(r'''
## 3. Spatial phase snapshots and the \(2\pi\) range

Each column is the same time step; rows separately show the fading random initial phase, the input-driven phase, and their total. First, unwrapped maps show the actual phase magnitudes decreasing or accumulating, on a shared scale with \(\pi\) ticks. The second figure shows the same maps modulo \(2\pi\), with a fixed \(0\) to \(2\pi\) color scale. Wrapping is only for display and never resets the underlying state. The initial random map extends across the plane, while the input-driven phase is limited to the chosen 80% support.
''')
code('''
snapshot_steps = [0, 10, 25, 45, 79]
components = [('initial decay', initial_decay), ('input-driven', driven_phase), ('total', total_phase)]
upper_pi = int(np.ceil(max(np.max(maps[snapshot_steps]) for _, maps in components)/np.pi))
tick_step = max(1, int(np.ceil(upper_pi/6)))
upper_pi = int(np.ceil(upper_pi/tick_step)*tick_step)
fig, axes = plt.subplots(3, len(snapshot_steps), figsize=(15, 8), constrained_layout=True)
for row, (label, maps) in enumerate(components):
    for col, k in enumerate(snapshot_steps):
        ax = axes[row, col]
        im = ax.imshow(maps[k], cmap='viridis', vmin=0, vmax=upper_pi*np.pi)
        ax.set_title(f'{label}, k={k}', fontsize=9); ax.axis('off')
pi_ticks = np.arange(0, upper_pi+1, tick_step)
cbar = fig.colorbar(im, ax=axes, ticks=pi_ticks*np.pi, label='unwrapped phase (rad)', shrink=.7)
cbar.ax.set_yticklabels([f'{v:g}π' for v in pi_ticks]); plt.show()

fig, axes = plt.subplots(3, len(snapshot_steps), figsize=(15, 8), constrained_layout=True)
for row, (label, maps) in enumerate(components):
    for col, k in enumerate(snapshot_steps):
        ax = axes[row, col]
        im = ax.imshow(wrap_phase(maps[k]), cmap='twilight', vmin=0, vmax=2*np.pi)
        ax.set_title(f'{label}, k={k}', fontsize=9); ax.axis('off')
cbar = fig.colorbar(im, ax=axes, ticks=np.arange(5)*np.pi/2, label='wrapped local phase (rad)', shrink=.7)
cbar.ax.set_yticklabels(['0', 'π/2', 'π', '3π/2', '2π']); plt.show()
print('Wrapped total phase range:', wrap_phase(total_phase).min(), 'to', wrap_phase(total_phase).max(), 'rad')
''')
md(r'''
## 4. Fixed scattering: phase to speckle

The same fixed SLM probe, objective pupils, and random scattering realization are used for every frame. The random initial phase is a separate, **decaying perturbation**; the underlying scattering operators remain fixed. Here the external input drives the phase increment directly, not the SLM probe. The optical path is the existing coherent effective model:
\[
E_{\rm CCD}=O_2\,B\,\mathrm{diag}(e^{i\Phi_k})\,A\,O_1E_{\rm SLM},\qquad I_k=|E_{\rm CCD}|^2.
\]
This is a fixed disordered propagation with one inserted phase screen, **not** an exact single-scattering or Maxwell solver. There is no electronic feedback. Noise is disabled so the effect of phase alone is visible. The CCD images share one raw intensity scale. A no-input control uses the same initial phase and optical operators but sets every increment to zero. Both controls share the exact same initial frame.
''')
code('''
optics = PhaseOnlyOptics(seed=42, optical_shape=shape, pupil_radius=(0.25, 0.25))
intensities = np.array([np.abs(optics.field(phase))**2 for phase in total_phase])
no_drive_intensities = np.array([np.abs(optics.field(phase))**2 for phase in initial_decay])
reference = intensities[0]
correlations = np.array([intensity_correlation(reference, image) for image in intensities])
control_correlations = np.array([intensity_correlation(reference, image) for image in no_drive_intensities])
drive_change = np.array([np.linalg.norm(image-control)/np.linalg.norm(control) for image, control in zip(intensities, no_drive_intensities)])
vmax = max(intensities[k].max() for k in snapshot_steps)
fig, axes = plt.subplots(1, len(snapshot_steps), figsize=(15, 3.3), constrained_layout=True)
for ax, k in zip(axes, snapshot_steps):
    im = ax.imshow(intensities[k], cmap='magma', vmin=0, vmax=vmax)
    ax.set_title(f'k={k}, corr={correlations[k]:.3f}'); ax.axis('off')
fig.colorbar(im, ax=axes, label='raw CCD intensity', shrink=.8); plt.show()
fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True, constrained_layout=True)
axes[0].plot(t, correlations, label='with input-driven increment')
axes[0].plot(t, control_correlations, '--', label='initial phase decay only')
axes[0].set(ylabel='Pearson correlation', title='Speckle response relative to the common initial frame')
axes[0].legend()
axes[1].plot(t, drive_change); axes[1].set(xlabel='time step k', ylabel='relative change vs no-input')
for ax in axes: ax.grid(alpha=.25)
plt.show()
''')
md(r'''
## 5. Sanity checks: periodic local phase versus peak amplitude

Adding \(2\pi\) to **every local phase** must preserve the complex field and intensity. A spatially uniform global phase also leaves intensity unchanged. By contrast, \(q=2\pi\) with a nonuniform \(G\) does **not** add \(2\pi\) to every pixel: \(2\pi G(x,y)\) is generally nonuniform, so its speckle need not match \(q=0\).
''')
code('''
phase = total_phase[10]
field = optics.field(phase)
field_2pi = optics.field(phase+2*np.pi)
zero = optics.field(np.zeros(shape))
global_phase = optics.field(np.ones(shape)*1.3)
peak_2pi = optics.field(2*np.pi*G)
print('Max |exp(iφ)| deviation from 1:', np.max(np.abs(np.abs(np.exp(1j*phase))-1)))
print('Relative field error after local +2π:', np.linalg.norm(field_2pi-field)/np.linalg.norm(field))
print('Relative intensity change for uniform phase:', np.linalg.norm(np.abs(global_phase)**2-np.abs(zero)**2)/np.linalg.norm(np.abs(zero)**2))
print('Relative intensity change for peak q=2π:', np.linalg.norm(np.abs(peak_2pi)**2-np.abs(zero)**2)/np.linalg.norm(np.abs(zero)**2))
assert np.allclose(np.exp(1j*(phase+2*np.pi)), np.exp(1j*phase), atol=1e-6)
assert np.allclose(np.abs(global_phase)**2, np.abs(zero)**2, rtol=1e-4, atol=1e-7)
''')
md(r'''
## Interpretation and limitations

Sections 1–5 verify numerical phase wrapping, a chosen fading random phase, an input-driven phase increment, and the resulting speckle response of a fixed optical model. Their prescribed \(1/r\) profile and scalar exponential decay do not establish real material behaviour. The separate diffusion-driven phase model below replaces that prescribed dynamic profile with spatial evolution. Neither approach includes a trained readout or a full Maxwell solver.
''')

md(r'''
## 6. Input-driven spatial diffusion as an effective phase screen

This **separate** example uses the preceding heat-diffusion model directly as an effective, unwrapped optical phase perturbation \(\psi(x,y,t)\), measured in radians. The provisional sample is **10 mm × 10 mm**, centred on a 25 mm × 25 mm platform. The sample-plane heater array contains 8×8 possible positions. Its illustrative 63 µm centre pitch is a design choice based on the previously assumed 63 µm diameter after 10 ms; it is not an optical calibration.

The 5.5 µm heater radius is defined as the initial 1/e radius. The definition and timing of the 63 µm diameter remain uncertain, so choose a free-pulse or continuously heated calibration. As in the heat notebook, neither fitted diffusivity is an independently measured material property. Each input is held for **20 ms**, then the phase screen and camera are observed:
\[
\partial_t\psi=\alpha\nabla^2\psi-\psi/\tau_{\rm loss}+S(u_k,x,y),
\qquad t\in[k\Delta t,(k+1)\Delta t),\quad\Delta t=20\,\mathrm{ms}.
\]

This treats projected phase as proportional to temperature with a uniform effective coefficient and a fixed optical path. In a physical sample the phase depends on the integrated thermo-optic response, thickness and possibly expansion; those are not calibrated here. See [photothermal phase imaging](https://pmc.ncbi.nlm.nih.gov/articles/PMC6904725/).

The random background phase \(\phi_{\rm bg}\) is fixed, while the diffusing perturbation starts at \(\psi_0=0\). The total optical screen is \(D=\exp[i(\phi_{\rm bg}+\psi)]\). This is distinct from Sections 1–5, where the entire initially random phase was an assumed exponentially decaying perturbation. The background and scattering operators are reused for all comparisons.
''')

code('''
from thermal_diffusion_2d import (
    HeatDiffusion2D, diffusivity_from_gaussian_diameter,
    diffusivity_from_continuous_source, gaussian_diameter, patch_shape, pattern_geometry,
)
from diffusive_phase_verification import (
    ThresholdHeaterEncoder, expand_slm_phase, source_rate_for_reference_phase,
    field_for_slm_phase, camera_frame,
)

DIFF_SAMPLE_MM = 10.0       # provisional sample size; change when measured
DIFF_PLATFORM_MM = 25.0
DIFF_PATTERN_SHAPE = (8, 8)
DIFF_HEATER_RADIUS_UM = 5.5 # assumed initial 1/e radius, not FWHM
DIFF_DIAMETER_10MS_UM = 63.0
DIFF_DIAMETER_DEFINITION = '1/e'  # '1/e' or 'FWHM'
DIFF_CALIBRATION_MODE = 'free_pulse'  # 'free_pulse' or 'continuous_source'
DIFF_PITCH_UM = 63.0        # illustrative sample-plane heater-centre spacing
DIFF_DT_MS = 20.0           # one input update and held-source interval
DIFF_DX_UM = 1.5            # numerical grid spacing, not SLM or CCD pixel pitch
DIFF_LOSS_TAU_MS = None    # optional calibrated positive heat-loss time
DIFF_NOISE = True           # illustrative shot + read noise on CCD frames
DIFF_PHOTON_SCALE = 1200.0
DIFF_READ_NOISE_ELECTRONS = 8.0
DIFF_CAMERA_SHAPE = (64, 64)

# Default scalar input sequence; repeated 0.35 allows a same-input history comparison.
diff_inputs = np.array([0.0, 0.35, 0.85, 0.35, 0.0, 0.65, 0.2, 0.65, 0.0, 0.0])
DIFF_INPUT_FILE = None  # optional .npy: shape (time,) or (time, 8, 8), values in [0, 1]
if DIFF_INPUT_FILE is not None:
    diff_inputs = np.load(DIFF_INPUT_FILE, allow_pickle=False)
diff_inputs = np.asarray(diff_inputs, dtype=float)
if diff_inputs.shape == DIFF_PATTERN_SHAPE:
    diff_inputs = diff_inputs[None, ...]
if not (diff_inputs.ndim == 1 or (diff_inputs.ndim == 3 and diff_inputs.shape[1:] == DIFF_PATTERN_SHAPE)):
    raise ValueError('Input must have shape (time,) or (time, 8, 8)')
if not len(diff_inputs) or not np.isfinite(diff_inputs).all() or np.any((diff_inputs < 0) | (diff_inputs > 1)):
    raise ValueError('Inputs must be finite and lie in [0, 1]')
if DIFF_CALIBRATION_MODE == 'free_pulse':
    diff_alpha = diffusivity_from_gaussian_diameter(DIFF_HEATER_RADIUS_UM, DIFF_DIAMETER_10MS_UM, 10., DIFF_DIAMETER_DEFINITION)
elif DIFF_CALIBRATION_MODE == 'continuous_source':
    diff_alpha = diffusivity_from_continuous_source(DIFF_HEATER_RADIUS_UM, DIFF_DIAMETER_10MS_UM, 10., DIFF_DIAMETER_DEFINITION)
else:
    raise ValueError('Unknown calibration mode')

diff_layout = pattern_geometry(DIFF_PATTERN_SHAPE, DIFF_PITCH_UM, DIFF_SAMPLE_MM)
if not diff_layout['cell_fov_fits_sample']:
    raise ValueError('The heater layout does not fit inside the sample')
diff_duration_ms = len(diff_inputs)*DIFF_DT_MS
diff_max_radius = gaussian_diameter(DIFF_HEATER_RADIUS_UM, diff_alpha, diff_duration_ms, '1/e')/2
diff_guard_um = diff_max_radius*np.sqrt(np.log(1e4))
diff_raw_shape = patch_shape(DIFF_PATTERN_SHAPE, DIFF_PITCH_UM, diff_guard_um, DIFF_DX_UM)
diff_side = 8*int(np.ceil(max(diff_raw_shape)/8))  # exactly divisible by 8 logical SLM pixels
diff_shape = (diff_side, diff_side)
if diff_side*DIFF_DX_UM > DIFF_SAMPLE_MM*1000:
    raise ValueError('The computational patch exceeds the sample; model the actual sample boundary.')
if diff_side**2 > 1_500_000:
    raise ValueError('Grid too large for the native-grid optical model: shorten the sequence or increase DIFF_DX_UM and validate convergence.')

diff_heat = HeatDiffusion2D(diff_shape, DIFF_DX_UM, diff_alpha, loss_tau_ms=DIFF_LOSS_TAU_MS)
diff_rate = source_rate_for_reference_phase(diff_heat, DIFF_HEATER_RADIUS_UM, DIFF_DT_MS, 2*np.pi)
diff_encoder = ThresholdHeaterEncoder(DIFF_PATTERN_SHAPE, seed=271)
diff_optics = PhaseOnlyOptics(seed=42, optical_shape=diff_shape, pupil_radius=(.25, .25))
diff_background = np.random.default_rng(2026).uniform(0, 2*np.pi, diff_shape).astype(np.float32)
diff_rng = np.random.default_rng(123)
print(f'Sample: {DIFF_SAMPLE_MM:g} × {DIFF_SAMPLE_MM:g} mm; platform: {DIFF_PLATFORM_MM:g} × {DIFF_PLATFORM_MM:g} mm')
print(f'Heater pitch: {DIFF_PITCH_UM:g} µm (assumed); input layout: {diff_layout["cell_fov_um"][0]:.1f} × {diff_layout["cell_fov_um"][1]:.1f} µm')
print(f'Thermal/optical patch: {diff_shape}, {diff_side*DIFF_DX_UM:.1f} × {diff_side*DIFF_DX_UM:.1f} µm; {DIFF_DX_UM:g} µm grid spacing')
print(f'Calibration: {DIFF_CALIBRATION_MODE}; alpha={diff_alpha:.5e} m²/s; input step={DIFF_DT_MS:g} ms')
print(f'Free-pulse 1/e diameter after one step: {gaussian_diameter(DIFF_HEATER_RADIUS_UM, diff_alpha, DIFF_DT_MS):.2f} µm')
print(f'Illustrative source rate: {diff_rate:.3f} rad/s per unit heater peak')
print(f'Reference scaling: one isolated unit heater for {DIFF_DT_MS:g} ms from zero reaches a 2π-rad peak.')
''')

md(r'''
### Input encoding and the 20 ms update

For a scalar input \(u_k\in[0,1]\), a fixed random threshold \(\xi_{ij}\) produces
\[
M_{ij,k}=\mathbf 1(u_k>\xi_{ij}),\quad
\phi^{\rm SLM}_{ij,k}=\pi M_{ij,k},\quad
P_{ij,k}=u_kM_{ij,k}.
\]
Thus the input changes both the active **positions** and their relative **power**. An 8×8 input image can be supplied instead; the same formula is applied pixel by pixel. The SLM pattern is block-expanded to cover the optical input plane. Heater centres use the assumed sample-plane pitch; matching the two paths physically requires an independently calibrated imaging/absorption geometry.

Crucially, \(|e^{i\phi^{\rm SLM}}|=1\): a phase-only SLM does not automatically create \(P_{ij,k}\). This example assumes an additional patterned heating path or a measured mapping from input to local absorbed power. The source-to-phase gain is illustrative: an isolated unit heater applied for one 20 ms step from zero reaches a \(2\pi\)-rad peak. Several heaters and accumulated states can exceed \(2\pi\); **only displays and the optical exponential are wrapped**.

For the same current input and fixed optics we also calculate: (i) a **no-memory** screen, reset to zero before each 20 ms heating interval, and (ii) an **unheated** screen with only the fixed background. This separates the effects of current input, retained phase history and heat-induced speckle changes.

The changing SLM phase and post-update phase screen enter the optical path together:
\[
I_k=\left|O_2B\,\operatorname{diag}\!\left(e^{i(\phi_{\rm bg}+\psi_{k+1})}\right)
A O_1e^{i\phi^{\rm SLM}_k}\right|^2.
\]
The detector is not fed back to the SLM or heat source.
''')

code('''
diff_repeat_pair = None
for i in range(len(diff_inputs)):
    for j in range(i+1, len(diff_inputs)):
        if np.any(np.asarray(diff_inputs[i]) > 0) and np.array_equal(diff_inputs[i], diff_inputs[j]):
            diff_repeat_pair = (i, j); break
    if diff_repeat_pair is not None: break
diff_show_steps = {0, len(diff_inputs)//2, len(diff_inputs)-1,
                   int(np.argmax([np.mean(x) for x in diff_inputs]))}
if diff_repeat_pair is not None: diff_show_steps.update(diff_repeat_pair)
diff_show_steps = sorted(diff_show_steps)
diff_save_steps = set(diff_show_steps)
if diff_repeat_pair is not None: diff_save_steps.update(diff_repeat_pair)

diff_phase = np.zeros(diff_shape)
diff_zero = np.zeros(diff_shape)
diff_records, diff_snapshots = [], {}
for k, value in enumerate(diff_inputs):
    logical_slm, heater_power = diff_encoder.encode(value)
    slm_phase = expand_slm_phase(logical_slm, diff_shape)
    q_phase = diff_heat.heater_source(heater_power, DIFF_PITCH_UM, DIFF_HEATER_RADIUS_UM, diff_rate)
    diff_phase = diff_heat.advance(diff_phase, DIFF_DT_MS, q_phase)
    no_memory_phase = diff_heat.advance(diff_zero, DIFF_DT_MS, q_phase)
    I_memory = np.abs(field_for_slm_phase(diff_optics, diff_background+diff_phase, slm_phase))**2
    I_instant = np.abs(field_for_slm_phase(diff_optics, diff_background+no_memory_phase, slm_phase))**2
    I_cold = np.abs(field_for_slm_phase(diff_optics, diff_background, slm_phase))**2
    measured_camera = camera_frame(
        I_memory, DIFF_CAMERA_SHAPE, diff_rng,
        DIFF_PHOTON_SCALE if DIFF_NOISE else None,
        DIFF_READ_NOISE_ELECTRONS if DIFF_NOISE else 0.,
    )
    phase_norm = np.linalg.norm(diff_phase)
    instant_intensity_norm = np.linalg.norm(I_instant)
    cold_norm = np.linalg.norm(I_cold)
    diff_records.append({
        'time_ms': (k+1)*DIFF_DT_MS,
        'mean_u': float(np.mean(value)), 'active': int(np.count_nonzero(heater_power)),
        'heater_power_sum': float(heater_power.sum()), 'phase_peak': float(diff_phase.max()),
        'phase_history_ratio': float(np.linalg.norm(diff_phase-no_memory_phase)/phase_norm) if phase_norm else 0.,
        'speckle_history_ratio': float(np.linalg.norm(I_memory-I_instant)/instant_intensity_norm) if instant_intensity_norm else 0.,
        'speckle_heat_ratio': float(np.linalg.norm(I_memory-I_cold)/cold_norm) if cold_norm else 0.,
        'edge_ratio': diff_heat.boundary_fraction(diff_phase),
    })
    if k in diff_save_steps:
        diff_snapshots[k] = {
            'logical_slm': logical_slm.copy(), 'heater_power': heater_power.copy(),
            'phase': diff_phase.astype(np.float32).copy(),
            'instant_phase': no_memory_phase.astype(np.float32).copy(),
            'intensity': I_memory.astype(np.float32).copy(),
            'instant_intensity': I_instant.astype(np.float32).copy(),
            'camera': measured_camera,
        }

print(f"{'k':>3}{'t (ms)':>9}{'mean u':>10}{'active':>9}{'power sum':>12}{'peak / π':>12}{'phase history':>16}{'speckle history':>18}")
for k, row in enumerate(diff_records):
    print(f'{k:>3}{row["time_ms"]:>9.0f}{row["mean_u"]:>10.3f}{row["active"]:>9}'
          f'{row["heater_power_sum"]:>12.3f}{row["phase_peak"]/np.pi:>12.3f}'
          f'{row["phase_history_ratio"]:>16.3f}{row["speckle_history_ratio"]:>18.3f}')
print(f'Maximum relative boundary magnitude: {max(x["edge_ratio"] for x in diff_records):.3e}')
print('The boundary ratio is only a warning indicator; check convergence for a new setup.')
if max(x['edge_ratio'] for x in diff_records) > .01:
    print('WARNING: phase at the computational boundary exceeds 1% of the peak; enlarge the guard and repeat.')
print('Maximum deviation of |exp(i * SLM phase)| from 1:', max(
    np.max(np.abs(np.abs(np.exp(1j*s["logical_slm"]))-1)) for s in diff_snapshots.values()))
''')

md(r'''
### Phase, input pattern and intensity over time

The maps below show the input's 0/\(\pi\) SLM phase, the assumed absorbed-power pattern, and the diffusing phase before and after wrapping. Each column is observed at the **end** of its 20 ms input interval. Colour scales are shared across time. The full simulation uses the same native thermal and optical grid; plotted maps are spatially reduced only for display.
''')

code('''
diff_times = np.array([r['time_ms'] for r in diff_records])
fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
diff_edges = np.arange(len(diff_records)+1)*DIFF_DT_MS
axes[0].stairs([r['mean_u'] for r in diff_records], diff_edges, label='mean input')
axes[0].stairs([r['active']/np.prod(DIFF_PATTERN_SHAPE) for r in diff_records], diff_edges, label='active heater fraction')
axes[0].set(ylabel='input / active fraction', title='Input and 20 ms phase evolution'); axes[0].legend()
axes[1].plot(diff_times, [r['phase_peak']/np.pi for r in diff_records], 'o-', label='peak unwrapped diffusing phase')
axes[1].axhline(2., color='gray', ls='--', lw=.8, label='2π reference')
axes[1].set(ylabel='phase / π'); axes[1].legend()
axes[2].plot(diff_times, [r['phase_history_ratio'] for r in diff_records], 'o-', label='phase: memory vs reset')
axes[2].plot(diff_times, [r['speckle_history_ratio'] for r in diff_records], 's-', label='ideal speckle: memory vs reset')
axes[2].set(xlabel='observation time (ms)', ylabel='relative difference'); axes[2].legend()
for ax in axes: ax.grid(alpha=.25)
plt.show()

diff_stride = max(1, int(np.ceil(diff_side/320)))
diff_extent = [-diff_side*DIFF_DX_UM/2, diff_side*DIFF_DX_UM/2,
               -diff_side*DIFF_DX_UM/2, diff_side*DIFF_DX_UM/2]
phase_max = max(max(diff_snapshots[k]['phase'].max() for k in diff_show_steps), 1e-8)
fig, axes = plt.subplots(4, len(diff_show_steps), figsize=(2.5*len(diff_show_steps), 8.3),
                         squeeze=False, constrained_layout=True)
for col, k in enumerate(diff_show_steps):
    snap = diff_snapshots[k]
    slm_im = axes[0, col].imshow(snap['logical_slm'], origin='lower', cmap='gray', vmin=0, vmax=np.pi)
    axes[0, col].set_title(f'k={k}, t={(k+1)*DIFF_DT_MS:g} ms')
    heat_im = axes[1, col].imshow(snap['heater_power'], origin='lower', cmap='inferno', vmin=0, vmax=1)
    raw_im = axes[2, col].imshow(snap['phase'][::diff_stride, ::diff_stride]/np.pi,
                                 origin='lower', cmap='viridis', vmin=0, vmax=phase_max/np.pi, extent=diff_extent)
    wrapped_im = axes[3, col].imshow(np.mod(snap['phase'][::diff_stride, ::diff_stride], 2*np.pi),
                                     origin='lower', cmap='twilight', vmin=0, vmax=2*np.pi, extent=diff_extent)
    for row in range(4):
        axes[row, col].set_xticks([]); axes[row, col].set_yticks([])
for row, title in enumerate(['SLM phase (0 / π)', 'heater power (relative)', 'diffusing phase / π', 'phase modulo 2π']):
    axes[row, 0].set_ylabel(title, fontsize=9)
fig.colorbar(heat_im, ax=axes[1, :], label='relative heater power', shrink=.65)
fig.colorbar(raw_im, ax=axes[2, :], label='unwrapped phase / π', shrink=.65)
bar = fig.colorbar(wrapped_im, ax=axes[3, :], ticks=np.arange(5)*np.pi/2, label='wrapped phase (rad)', shrink=.65)
bar.ax.set_yticklabels(['0', 'π/2', 'π', '3π/2', '2π']); plt.show()

zoom_k = diff_show_steps[-1]
half_zoom = min(80, diff_side//2)
centre = diff_side//2
crop = np.s_[centre-half_zoom:centre+half_zoom, centre-half_zoom:centre+half_zoom]
bg_zoom = diff_background[crop]
dynamic_zoom = diff_snapshots[zoom_k]['phase'][crop]
fig, axes = plt.subplots(1, 3, figsize=(9, 3.1), constrained_layout=True)
for ax, data, title in zip(axes, [bg_zoom, bg_zoom+dynamic_zoom, dynamic_zoom],
                           ['initial random background', f'total phase, k={zoom_k}', 'diffusing phase contribution']):
    im = ax.imshow(np.mod(data, 2*np.pi), cmap='twilight', vmin=0, vmax=2*np.pi)
    ax.set_title(title, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
bar = fig.colorbar(im, ax=axes, ticks=np.arange(5)*np.pi/2, label='wrapped phase (rad)', shrink=.7)
bar.ax.set_yticklabels(['0', 'π/2', 'π', '3π/2', '2π'])
fig.suptitle('Same central region: static background plus changing phase', fontsize=10); plt.show()
''')

md(r'''
### Speckle and a repeated-input history comparison

The phase screen acts on the same fixed scattering operators and pupils used in this new comparison. The upper row shows ideal CCD intensity on one shared display scale, clipped for display at the joint 99.7th percentile; the lower row shows the camera model after shot/read noise and downsampling. The camera samples a post-update snapshot: finite exposure and readout timing are not modeled. CCD noise parameters are illustrative, and clipping negative counts biases low-light measurements.

When the input sequence contains the same nonzero input twice, compare those two phases and ideal speckles. Their SLM patterns and current heater powers are identical, while the accumulated thermal phase can differ because of the earlier inputs. A difference is an internal-model check, not evidence that a real camera can resolve it.
''')

code('''
display_values = np.concatenate([diff_snapshots[k]['intensity'][::diff_stride, ::diff_stride].ravel() for k in diff_show_steps])
ccd_vmax = max(float(np.quantile(display_values, .997)), 1e-12)
camera_vmax = max(float(np.max(diff_snapshots[k]['camera'])) for k in diff_show_steps)
camera_vmax = max(camera_vmax, 1e-12)
fig, axes = plt.subplots(2, len(diff_show_steps), figsize=(2.6*len(diff_show_steps), 5.3),
                         squeeze=False, constrained_layout=True)
for col, k in enumerate(diff_show_steps):
    snap = diff_snapshots[k]
    raw = axes[0, col].imshow(snap['intensity'][::diff_stride, ::diff_stride], cmap='magma', vmin=0, vmax=ccd_vmax)
    axes[0, col].set_title(f'k={k}, t={(k+1)*DIFF_DT_MS:g} ms')
    noisy = axes[1, col].imshow(snap['camera'], cmap='magma', vmin=0, vmax=camera_vmax)
    for row in range(2): axes[row, col].axis('off')
axes[0, 0].set_title(f'Ideal CCD, k={diff_show_steps[0]}')
axes[1, 0].set_title('Camera output')
fig.colorbar(raw, ax=axes[0, :], label='ideal intensity', shrink=.7)
fig.colorbar(noisy, ax=axes[1, :], label='camera intensity', shrink=.7)
plt.show()

if diff_repeat_pair is None:
    print('No repeated nonzero input in this sequence; supply one to compare histories at identical input.')
else:
    a, b = diff_repeat_pair
    first, second = diff_snapshots[a], diff_snapshots[b]
    phase_delta = second['phase']-first['phase']
    intensity_delta = second['intensity']-first['intensity']
    phase_relative = np.linalg.norm(phase_delta)/max(np.linalg.norm(first['phase']), 1e-12)
    intensity_relative = np.linalg.norm(intensity_delta)/max(np.linalg.norm(first['intensity']), 1e-12)
    print(f'Identical current input at k={a} and k={b}: phase difference={phase_relative:.4f}; ideal speckle difference={intensity_relative:.4f}.')
    pmax = max(float(first['phase'].max()), float(second['phase'].max()), 1e-12)/np.pi
    dpmax = max(float(np.max(np.abs(phase_delta)))/np.pi, 1e-12)
    iscale = max(float(np.quantile(np.concatenate([first['intensity'][::diff_stride, ::diff_stride].ravel(),
                                                   second['intensity'][::diff_stride, ::diff_stride].ravel()]), .997)), 1e-12)
    dismax = max(float(np.max(np.abs(intensity_delta))), 1e-12)
    fig, axes = plt.subplots(2, 3, figsize=(10, 6), constrained_layout=True)
    for col, (snap, label) in enumerate([(first, f'k={a}'), (second, f'k={b}')]):
        p = axes[0, col].imshow(snap['phase'][::diff_stride, ::diff_stride]/np.pi, origin='lower', cmap='viridis', vmin=0, vmax=pmax, extent=diff_extent)
        axes[0, col].set_title(f'phase, {label}')
        v = axes[1, col].imshow(snap['intensity'][::diff_stride, ::diff_stride], cmap='magma', vmin=0, vmax=iscale)
        axes[1, col].set_title(f'ideal speckle, {label}')
    dp = axes[0, 2].imshow(phase_delta[::diff_stride, ::diff_stride]/np.pi, origin='lower', cmap='RdBu_r', vmin=-dpmax, vmax=dpmax, extent=diff_extent)
    di = axes[1, 2].imshow(intensity_delta[::diff_stride, ::diff_stride], cmap='RdBu_r', vmin=-dismax, vmax=dismax)
    axes[0, 2].set_title('phase difference'); axes[1, 2].set_title('speckle difference')
    for ax in axes.ravel(): ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(p, ax=axes[0, :2], label='phase / π', shrink=.65)
    fig.colorbar(dp, ax=axes[0, 2], label='difference / π', shrink=.65)
    fig.colorbar(v, ax=axes[1, :2], label='ideal intensity', shrink=.65)
    fig.colorbar(di, ax=axes[1, 2], label='intensity difference', shrink=.65)
    plt.show()
''')

md(r'''
### Scope and optional export

The phase source, input-to-absorption map, pitch and camera noise are illustrative. The periodic padded patch is not a full 10 mm simulation, and the camera FOV cannot be determined without the sensor dimensions and sample-to-sensor magnification. Thermal and optical maps share the native numerical grid, but the random FFT scattering operators and dimensionless pupils are not calibrated to a wavelength, numerical aperture or propagation distance. The new grid has its own fixed scattering realization, shared across all its controls, and is not numerically identical to the earlier 128×128 realization. The default has no separate heat-loss term: local phase variations diffuse, but the spatially uniform mode does not decay in this model. Set `DIFF_LOSS_TAU_MS` only when a physical loss time is specified; the continuous-heating diameter calibration above would then need to be refitted.

The current notebook verifies evolving phase and speckle; it does not train \(W_{\rm out}\) or demonstrate reservoir-computing performance. To use a realistic physical phase scale, measure the response or specify material absorption, thickness, thermal boundary conditions, thermo-optic coefficient and wavelength.
''')

code('''
SAVE_DIFFUSIVE_PHASE = False
if SAVE_DIFFUSIVE_PHASE:
    ordered_steps = sorted(diff_snapshots)
    np.savez_compressed(
        'diffusive_phase_verification_results.npz',
        input_sequence=diff_inputs, snapshot_steps=np.array(ordered_steps),
        phase_snapshots_rad=np.stack([diff_snapshots[k]['phase'] for k in ordered_steps]),
        instant_phase_snapshots_rad=np.stack([diff_snapshots[k]['instant_phase'] for k in ordered_steps]),
        camera_snapshots=np.stack([diff_snapshots[k]['camera'] for k in ordered_steps]),
        sample_x_um=diff_heat.x_um, sample_y_um=diff_heat.y_um,
        diffusivity_m2_s=diff_alpha, sample_side_mm=DIFF_SAMPLE_MM,
        heater_pitch_um=DIFF_PITCH_UM, heater_radius_um=DIFF_HEATER_RADIUS_UM,
        dt_ms=DIFF_DT_MS, source_rate_rad_per_s=diff_rate,
        calibration_mode=DIFF_CALIBRATION_MODE, diameter_definition=DIFF_DIAMETER_DEFINITION,
    )
    print('Saved diffusive_phase_verification_results.npz (phase in unwrapped radians).')
else:
    print('Phase archive not saved; set SAVE_DIFFUSIVE_PHASE=True to export selected maps.')
''')

notebook = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3',
    'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python', 'version': '3'}},
    'nbformat': 4, 'nbformat_minor': 4}
output = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('phase_only_verification.ipynb')
output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1)+'\n', encoding='utf-8')
