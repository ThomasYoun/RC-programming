"""Generate the spatial diffusion / optical Mackey–Glass notebook.

Usage: python make_diffusive_phase_mg_notebook.py [output.ipynb]
"""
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
# Spatially diffusing phase screen: Mackey–Glass prediction

This notebook extends `phase_only_verification.ipynb` to a complete optical reservoir computing experiment. A scalar Mackey–Glass input drives both a full-plane phase-only SLM and an illustrative 8 × 8 array of local Gaussian heat sources. The source pattern and source strength change with the input. The spatially diffusing, unwrapped phase is the internal state; a noisy CCD image of the fixed scattering system provides the features for a trained linear readout.

**Comparisons:** input-driven diffusion, an instant response with no phase retained between steps, a fixed random phase screen with input-dependent SLM, and a persistence baseline. We run one-step teacher-forced prediction and a separate free-running forecast. This is an illustrative simulation, not a calibrated experimental result.

Run from the `thermal_optical_rc` directory after `python -m pip install -r requirements.txt`. Defaults use a 2048 × 2048 CPU diffusion grid and 3,000 input steps; allow several minutes and enough RAM. Set `HEAT_GRID` and `HEAT_WORKERS` below if necessary, and check the grid diagnostic if reducing resolution. Run all cells in order.
''')

md(r'''
## 1. Input-driven phase and optical path

The model sample is a 10 mm × 10 mm plane on a 25 mm × 25 mm platform. The **sample's four edges are assumed insulated** (zero normal heat flux). There is **no extra heat-loss or cooling term**, and the 2-D model ignores heat exchange through the plate faces, thermal contacts, and 3-D effects. In particular its spatially uniform mode never cools: the full state is not guaranteed to have strict fading memory or the echo-state property. This boundary condition is a modeling assumption, not a measurement of the real platform.

We use effective unwrapped phase \(\psi\), in radians, as a linear proxy for the diffusing temperature-induced phase; the phase-to-temperature conversion and material coefficients are not calibrated:
\[
\partial_t\psi=\alpha\nabla^2\psi+q_k(x,y),\quad
q_k=q_0\sum_{i,j}u_k\,\mathbf1[u_k>T_{ij}]\,
e^{-\lVert(x,y)-c_{ij}\rVert^2/w_0^2},\quad t\in[k\Delta t,(k+1)\Delta t).
\]
Here \(w_0=5.5\,\mu\mathrm m\) is the Gaussian 1/e **radius**, \(\Delta t=20\) ms and the provisional center spacing is 63 µm. The 8 × 8 lattice covers 504 µm if counted as eight 63 µm cells; its outermost centers are 441 µm apart. The physical pitch and field of view still need measurement.

The diffusivity below is **conditional** on interpreting the stated 63 µm diameter at 10 ms as the 1/e diameter of a freely diffusing Gaussian initially 5.5 µm in radius. A continuously heated source, a different diameter definition, or 3-D heat flow would imply a different value. \(q_0\) is chosen so one isolated, unit-strength heater starting from zero reaches \(2\pi\) rad at its center after 20 ms on an infinite plane; it is an illustrative effective phase gain. Multiple heaters or repeated writes can produce an unwrapped phase above \(2\pi\); only the optical complex field is periodic.

The thresholds \(T_{ij}\) are drawn once. The SLM phase is \(\phi_{ij}=\pi\mathbf1[u_k>T_{ij}]\), with each logical pixel expanded over the full 128 × 128 optical plane. **A phase-only SLM alone does not establish the assumed heater powers.** A separately patterned pump or a calibrated phase-to-absorption mechanism is required to realize this coupling. In the default geometry, an SLM block spans 150 µm of the assumed 1.2 mm optical plane, whereas heater centers are 63 µm apart. The model associates the same logical indices, not coincident physical pixels; realizing both scales requires an appropriately demagnified pump relay or a separately calibrated mapping.

With a fixed random background phase \(\phi_0\), fixed scattering operators \(A,B\), and pupils \(O_1,O_2\), we apply the input for one interval and then observe
\[
r_k=\operatorname{camera}\!\left(\left|O_2 B\,\operatorname{diag}(e^{i(\phi_0+\psi_{k+1})})\,A O_1 e^{i\phi_{\rm SLM}(u_k)}\right|^2\right),
\quad \hat u_{k+1}=W_{\rm out}r_k.
\]
The CCD has shot noise and read noise before 16 × 16 pooling. Optical pixels are an **effective coarse phase-screen model**: the simulated 1.2 mm central FOV is area-averaged onto 128 × 128 pixels before exponentiation. This ignores unresolved coherent phase variation; the model's pupils and scattering are not calibrated to wavelength, numerical aperture, sample plane or magnification. The full heat state extends across the 10 mm sample, beyond the optical FOV. The camera records the end-of-step frame, not a 20 ms exposure integral.
''')

code('''
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch

from diffusive_phase_mg import (InsulatedPhaseSample, FixedOpticalReadout,
    area_projection_matrix, project_area, free_forecast)
from thermal_diffusion_2d import HeatDiffusion2D, diffusivity_from_gaussian_diameter, gaussian_diameter
from phase_only_rc import chronological_indices, r2_score
from optical_physical_memory import RidgeReadout, nrmse

torch.set_num_threads(1)
plt.rcParams['figure.dpi'] = 110
TRAIN, WASHOUT, VALID, TEST, HORIZON = 2000, 200, 400, 1000, 1
HEAT_GRID, HEAT_WORKERS = 2048, 4
SAMPLE_UM, OPTICAL_FOV_UM, OPTICAL_PIXELS = 10000., 1200., 128
PITCH_UM, RADIUS_UM, STEP_MS = 63., 5.5, 20.
PHOTON_SCALE, READ_NOISE = 1200., 8.  # illustrative, not measured
alpha = diffusivity_from_gaussian_diameter(RADIUS_UM, 63., 10., '1/e')

sample = InsulatedPhaseSample(HEAT_GRID, SAMPLE_UM, OPTICAL_PIXELS,
    OPTICAL_FOV_UM, alpha, dt_ms=STEP_MS, heater_radius_um=RADIUS_UM,
    heater_pitch_um=PITCH_UM, encoder_seed=271, workers=HEAT_WORKERS)
sample.precompute_instant()
optics = FixedOpticalReadout(sample, camera_shape=(16, 16),
    photon_scale=PHOTON_SCALE, read_noise_electrons=READ_NOISE)

print(f'alpha = {alpha:.6g} m²/s (conditional free-pulse calibration)')
print(f'Sample = {SAMPLE_UM/1000:g} mm; heat grid = {HEAT_GRID}²; dx = {sample.dx_um:.3f} µm')
print(f'Logical heating FOV = {8*PITCH_UM:g} µm; optical phase FOV = {OPTICAL_FOV_UM:g} µm')
print(f'Step = {STEP_MS:g} ms; effective heater peak gain = {sample.source_rate:.1f} rad/s')
print('Free-pulse 1/e diameters at 20 and 30 ms: '
      f'{gaussian_diameter(RADIUS_UM, alpha, 20.):.1f}, '
      f'{gaussian_diameter(RADIUS_UM, alpha, 30.):.1f} µm (not a continuously heated profile)')
print(f'CCD features = {np.prod(optics.camera_shape)}; photon scale = {PHOTON_SCALE:g}; read noise = {READ_NOISE:g} e⁻')
''')

md(r'''
## 2. Short-time spatial resolution check

For five held inputs, compare the 10 mm insulated model with the existing independently discretized local FFT model at 1.5 µm spacing. For this short 100 ms test the local periodic boundary is far from the heaters; its boundary-to-peak value is printed. Both models use the same input, diffusivity and continuous-source rate. The relative error compares the 1.2 mm optical-FOV **area-averaged unwrapped phase**, not the entire sample. This is a short-time diagnostic, not a proof of convergence at 60 s.

We also compare \(\langle e^{i\psi}\rangle\) with \(e^{i\langle\psi\rangle}\) on the fine grid; their difference indicates the effect of averaging phase before optical exponentiation, while excluding unresolved optical-field weighting.
''')

code('''
fine = HeatDiffusion2D((864, 864), dx_um=1.5, diffusivity_m2_s=alpha)
fine_edges = (np.arange(865)-432.5)*fine.dx_um
fine_projection = area_projection_matrix(fine_edges, sample.optical_edges)
fine_phase = np.zeros(fine.shape)
checkpoint_zero = sample.checkpoint()
errors, optical_averaging_errors = [], []
for value in [0., .35, .85, .35, 0.]:
    _, powers = sample.encoder.encode(value)
    source = fine.heater_source(powers, PITCH_UM, RADIUS_UM, peak_rate=sample.source_rate)
    fine_phase = fine.advance(fine_phase, STEP_MS, source)
    _, coarse_phase = sample.advance(value)
    reference = project_area(fine_projection, fine_phase)
    denominator = np.linalg.norm(reference)
    errors.append(np.linalg.norm(coarse_phase-reference)/denominator if denominator else 0.)
    coherent = project_area(fine_projection, np.exp(1j*fine_phase))
    mean_phase_approx = np.exp(1j*reference)
    optical_averaging_errors.append(np.linalg.norm(coherent-mean_phase_approx)/np.linalg.norm(coherent))
sample.restore(checkpoint_zero)
print('Time (ms):                     ', np.arange(1, 6)*STEP_MS)
print('Relative phase projection error:', np.round(errors, 4))
print('Coherent averaging discrepancy:', np.round(optical_averaging_errors, 4))
print(f'Fine periodic boundary / peak at 100 ms: {fine.boundary_fraction(fine_phase):.3g}')
if max(errors) > .05:
    print('WARNING: short-time projected-phase error exceeds 5%; increase HEAT_GRID.')
del fine, fine_phase, source, reference, coherent, mean_phase_approx
''')

md(r'''
## 3. MG input and chronological split

The first 2,000 input steps form the training segment, including 200 washout steps. The last 1,000 form the test segment. Ridge strength is selected only on a validation block inside training; then \(W_{\rm out}\) is refitted on all eligible post-washout training pairs. Scaling uses only the first fit block. At each step the current input is clipped to [0, 1] for the physical encoding, while targets retain their original normalized value. Test targets are never used for fitting or scaling.

The response indexed by input \(u_k\) is observed after that input's 20 ms write and predicts \(u_{k+1}\), so the teacher-forced horizon is **one input step = 20 ms**. The thermal and camera-noise streams continue across the training/test boundary. There is no speckle-to-SLM electronic feedback in this experiment.
''')

code('''
raw_series = np.loadtxt(Path('MackeyGlass_t17.txt')).reshape(-1)
needed = TRAIN + TEST + HORIZON
if len(raw_series) < needed:
    raise ValueError(f'MG file needs at least {needed} samples')
split = chronological_indices(TRAIN, WASHOUT, VALID, TEST, HORIZON)
fit_end = TRAIN-VALID
low, high = raw_series[:fit_end].min(), raw_series[:fit_end].max()
normalized = (raw_series[:needed]-low)/(high-low)
inputs = np.clip(normalized[:TRAIN+TEST], 0., 1.)
target = normalized[HORIZON:TRAIN+TEST+HORIZON]
print(f'Input samples: {len(inputs)}; elapsed time: {len(inputs)*STEP_MS/1000:g} s')
print(f'Fit / validation / refit / test pairs: '
      f"{len(split['fit'])} / {len(split['valid'])} / {len(split['refit'])} / {len(split['test'])}")
print(f'Train/test input clipping: {np.mean(inputs[:TRAIN] != normalized[:TRAIN]):.2%} / '
      f'{np.mean(inputs[TRAIN:] != normalized[TRAIN:TRAIN+TEST]):.2%}')
fig, ax = plt.subplots(figsize=(12, 2.7), constrained_layout=True)
ax.plot(np.arange(len(inputs)), inputs, lw=.8)
ax.axvline(TRAIN, color='k', ls='--', lw=1, label='train / test boundary')
ax.set(xlabel='Input step', ylabel='Normalized input', title='Mackey–Glass drive'); ax.legend()
plt.show()
''')

md(r'''
## 4. Generate matched optical states

* **Diffusion:** the phase state evolves continuously under the input-driven 2-D diffusion equation.
* **Instant:** start each 20 ms interval from zero phase and write the same current heat pattern; the camera records its end-of-interval phase. It has an immediate current-input optical effect but no cross-step residual.
* **Static:** the random background phase remains fixed; no input-driven heat phase is added. The SLM still carries the current input.

All three use the same fixed optical path, SLM thresholds, background phase and nominal camera-noise parameters. Noise realizations use reproducible independent streams. Strong static or instant performance can reflect the temporal autocorrelation of MG and does not establish reservoir memory.
''')

code('''
modes = ('diffusion', 'instant', 'static')
features = {m: np.empty((len(inputs), np.prod(optics.camera_shape)), np.float32) for m in modes}
phase_mean = np.empty(len(inputs))
phase_rms = np.empty(len(inputs))
snapshot_steps = sorted({TRAIN, TRAIN+TEST//2, TRAIN+TEST-1})
snapshots, boundaries = {}, {}
diagnostic_steps = set(snapshot_steps + [TRAIN-1])
for k, uk in enumerate(inputs):
    if k in diagnostic_steps:
        rank, phase, info = sample.advance(uk, diagnostics=True)
        boundaries[k] = info
    else:
        rank, phase = sample.advance(uk)
    _, phase_instant = sample.instant(uk)
    phase_mean[k] = sample.state[0, 0]/sample.grid_size
    phase_rms[k] = np.std(phase)
    for mode, screen in [('diffusion', phase), ('instant', phase_instant), ('static', None)]:
        intensity = optics.intensity(rank, screen)
        camera = optics.camera(mode, intensity)
        features[mode][k] = camera
        if k in snapshot_steps and mode == 'diffusion':
            snapshots[k] = {'pattern': sample.logical_pattern(rank).copy(),
                            'phase': phase.copy(), 'intensity': intensity.copy(),
                            'camera': camera.reshape(optics.camera_shape).copy()}
    if k == TRAIN-1:
        train_phase_checkpoint = sample.checkpoint()
        train_noise_checkpoint = optics.rng_checkpoint()
    if (k+1) % 500 == 0 or k+1 == len(inputs):
        print(f'Processed {k+1}/{len(inputs)} input steps')
for k, info in boundaries.items():
    print(f"step {k}: mean phase {info['mean_phase']:.3f} rad; "
          f"sample-boundary / peak {info['boundary_over_peak']:.3g}")
''')

code('''
fig, axes = plt.subplots(len(snapshot_steps), 5, figsize=(15, 3.2*len(snapshot_steps)),
                         constrained_layout=True, squeeze=False)
phase_min = min(float(snapshots[k]['phase'].min()) for k in snapshot_steps)
phase_max = max(float(snapshots[k]['phase'].max()) for k in snapshot_steps)
for row, k in enumerate(snapshot_steps):
    snap = snapshots[k]
    im0 = axes[row, 0].imshow(snap['pattern']*np.pi, cmap='gray', vmin=0, vmax=np.pi)
    axes[row, 0].set_title(f'Input pattern, test {k-TRAIN}')
    driven = axes[row, 1].imshow(snap['phase'], cmap='inferno', vmin=phase_min, vmax=phase_max,
        extent=[-OPTICAL_FOV_UM/2, OPTICAL_FOV_UM/2, -OPTICAL_FOV_UM/2, OPTICAL_FOV_UM/2])
    axes[row, 1].set_title('Diffused phase ψ (rad)')
    axes[row, 1].set_xlabel('µm'); axes[row, 1].set_ylabel('µm')
    fig.colorbar(driven, ax=axes[row, 1], fraction=.047, pad=.03)
    wrapped = np.mod(optics.background+snap['phase'], 2*np.pi)
    im = axes[row, 2].imshow(wrapped, cmap='twilight_shifted', vmin=0, vmax=2*np.pi,
        extent=[-OPTICAL_FOV_UM/2, OPTICAL_FOV_UM/2, -OPTICAL_FOV_UM/2, OPTICAL_FOV_UM/2])
    axes[row, 2].set_title('Total phase modulo 2π')
    axes[row, 2].set_xlabel('µm'); axes[row, 2].set_ylabel('µm')
    axes[row, 3].imshow(snap['intensity'], cmap='magma'); axes[row, 3].set_title('Ideal CCD intensity')
    axes[row, 4].imshow(snap['camera'], cmap='magma'); axes[row, 4].set_title('Noisy pooled features')
    for col in (0, 3, 4): axes[row, col].set_xticks([]); axes[row, col].set_yticks([])
    bar = fig.colorbar(im, ax=axes[row, 2], fraction=.047, pad=.03, ticks=[0, np.pi, 2*np.pi])
    bar.ax.set_yticklabels(['0', 'π', '2π'])
plt.show()

fig, ax = plt.subplots(figsize=(11, 2.8), constrained_layout=True)
ax.plot(phase_mean, label='Whole-sample mean unwrapped phase')
ax.plot(phase_rms, label='Optical-FOV phase spatial standard deviation')
ax.axvline(TRAIN, color='k', ls='--', lw=.8)
ax.set(xlabel='Input step', ylabel='Phase (rad)', title='Diffusion state across the sequence')
ax.legend(); plt.show()
''')

md(r'''
## 5. One-step teacher-forced prediction

Only the linear readout is trained, using ridge regression as in an echo-state network. The physical system is **not** an electronically recurrent ESN: the fixed optical propagation maps the current input and internal diffusion state to speckle, and no observed feature is fed back during this test. Camera feature standardization is fitted within each training subset; its bias is unpenalized. Validation chooses from ridge strengths 0.1, 1, 10, 100 and 1000.

Reported NRMSE uses the standard deviation of the test target; \(R^2<0\) is worse than the test-mean reference. Persistence predicts \(u_{k+1}=u_k\) and is an important baseline for smooth MG data. The horizontal axis starts at **test step 0** and extends to 1,000 by default.
''')

code('''
alphas = [.1, 1., 10., 100., 1000.]
models, teacher_predictions, chosen_alpha = {}, {}, {}
test_idx = split['test']
teacher_truth = target[test_idx]
print('Teacher-forced one-step test (target u[k+1]):')
print(f"{'Condition':12s} {'alpha':>7s} {'NRMSE':>10s} {'R²':>10s}")
for mode in modes:
    validation = []
    for ridge_alpha in alphas:
        readout = RidgeReadout(ridge_alpha).fit(features[mode][split['fit']], target[split['fit']])
        validation.append(r2_score(target[split['valid']], readout.predict(features[mode][split['valid']])))
    chosen_alpha[mode] = alphas[int(np.nanargmax(validation))]
    models[mode] = RidgeReadout(chosen_alpha[mode]).fit(features[mode][split['refit']], target[split['refit']])
    prediction = models[mode].predict(features[mode][test_idx])
    teacher_predictions[mode] = prediction
    print(f'{mode:12s} {chosen_alpha[mode]:7g} {nrmse(teacher_truth, prediction):10.4f} '
          f'{r2_score(teacher_truth, prediction):10.4f}')
persistence = inputs[test_idx]
print(f"{'persistence':12s} {'—':>7s} {nrmse(teacher_truth, persistence):10.4f} "
      f'{r2_score(teacher_truth, persistence):10.4f}')

fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True, constrained_layout=True)
for ax, mode in zip(axes, modes):
    ax.plot(np.arange(TEST), teacher_truth, color='k', lw=1., label='Target')
    ax.plot(np.arange(TEST), teacher_predictions[mode], lw=.8, alpha=.85, label=mode)
    ax.set_ylabel('MG value'); ax.legend(loc='upper right', ncol=2)
axes[-1].set_xlabel('Test time step'); axes[-1].set_xlim(0, TEST)
fig.suptitle('Teacher-forced prediction: one-step horizon'); plt.show()

fig, ax = plt.subplots(figsize=(12, 2.8), constrained_layout=True)
for mode in modes:
    ax.plot(np.arange(TEST), teacher_predictions[mode]-teacher_truth, lw=.65, label=mode)
ax.axhline(0, color='k', lw=.6); ax.set_xlim(0, TEST)
ax.set(xlabel='Test time step', ylabel='Prediction error', title='Teacher-forced test error')
ax.legend(ncol=3); plt.show()
''')

md(r'''
## 6. Free-running MG forecast

This separate experiment intentionally adds an **external digital feedback loop**: use the last training camera frame to predict the first test input, then feed each predicted value back as the next optical and heater drive. The physical reservoir itself still has no speckle-to-SLM state feedback. The diffusion field and camera random stream are restored to their exact training-boundary checkpoints before each rollout. Only the seed frame and past predictions are passed to the forecast; no test truth is used during generation. Feedback is clipped to [0, 1], but reported predictions are not clipped.

The first free target is \(u_{2000}\), whereas the teacher-forced plot above starts at \(u_{2001}\). Scores below report each full test segment, followed by scores on the common target steps \(u_{2001}\ldots u_{2999}\). Free forecasts compound error and are not expected to reproduce a chaotic trajectory forever.
''')

code('''
free_truth = normalized[TRAIN:TRAIN+TEST]
free_results = {}
for mode in modes:
    sample.restore(train_phase_checkpoint)
    optics.restore_rng(train_noise_checkpoint)
    def drive_forecast(value):
        if mode == 'diffusion':
            rank, screen = sample.advance(value)
        elif mode == 'instant':
            rank, screen = sample.instant(value)
        else:
            rank, screen = sample.rank(value), None
        return optics.camera(mode, optics.intensity(rank, screen))
    free_results[mode] = free_forecast(features[mode][TRAIN-1], models[mode].predict,
                                      drive_forecast, TEST)
    prediction = free_results[mode]['predictions']
    print(f"{mode:12s} full NRMSE={nrmse(free_truth, prediction):.4f}, "
          f"R²={r2_score(free_truth, prediction):.4f}; "
          f"feedback clipped={free_results[mode]['clipping_fraction']:.1%}")
    print(f"{'':12s} common u[{TRAIN+1}:{TRAIN+TEST}] NRMSE: "
          f"free={nrmse(free_truth[1:], prediction[1:]):.4f}, "
          f"teacher={nrmse(free_truth[1:], teacher_predictions[mode][:-1]):.4f}")
constant = np.full(TEST, inputs[TRAIN-1])
print(f"{'constant':12s} full NRMSE={nrmse(free_truth, constant):.4f}, "
      f'R²={r2_score(free_truth, constant):.4f}')

fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True, constrained_layout=True)
for ax, mode in zip(axes, modes):
    ax.plot(np.arange(TEST), free_truth, color='k', lw=1, label='Target')
    ax.plot(np.arange(TEST), free_results[mode]['predictions'], lw=.8, label=mode)
    ax.set_ylabel('MG value'); ax.legend(loc='upper right', ncol=2)
axes[-1].set(xlabel='Test time step', xlim=(0, TEST))
fig.suptitle('Free-running forecast: digital prediction feedback'); plt.show()

fig, ax = plt.subplots(figsize=(12, 2.8), constrained_layout=True)
early = min(200, TEST)
ax.plot(np.arange(early), free_truth[:early], color='k', lw=1.3, label='Target')
for mode in modes:
    ax.plot(np.arange(early), free_results[mode]['predictions'][:early], lw=1, label=mode)
ax.set(xlabel='Test time step', ylabel='MG value', title='Free forecast: first 200 test steps')
ax.legend(ncol=4); plt.show()
''')

md(r'''
## 7. Interpretation and next measurements

This single fixed seed and parameter setting is an illustration. Compare both memory-free controls and persistence before attributing prediction to diffusion. Better teacher-forced MG error alone does not prove fading-memory capacity; repeat seeds and use independent random-input history reconstruction for a direct memory measurement.

No extra cooling was used as requested. The 10 mm zero-flux sample boundary, 2-D dynamics, input-to-absorption mapping, 63 µm pitch, 1.2 mm optical FOV, phase gain and noise are assumptions. Measure the time-dependent spot profile and its definition, heater-power response, camera exposure, plate contact and sample-plane magnification before assigning physical meaning to the numerical scores. The no-loss uniform mode can accumulate indefinitely; local diffusion does not guarantee that all internal modes fade.
''')

code('''
# Set to True to save the numerical outputs and trained readouts next to this notebook.
SAVE_RESULTS = False
if SAVE_RESULTS:
    payload = {'inputs': inputs, 'teacher_truth': teacher_truth, 'free_truth': free_truth,
               'phase_mean': phase_mean, 'phase_rms_fov': phase_rms}
    for mode in modes:
        payload[f'{mode}_teacher'] = teacher_predictions[mode]
        payload[f'{mode}_free'] = free_results[mode]['predictions']
        payload[f'{mode}_weights'] = models[mode].weights_
        payload[f'{mode}_feature_mean'] = models[mode].mean_
        payload[f'{mode}_feature_scale'] = models[mode].scale_
        payload[f'{mode}_alpha'] = chosen_alpha[mode]
    np.savez_compressed('diffusive_phase_mg_results.npz', **payload)
    print('Saved diffusive_phase_mg_results.npz')
''')

output = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('diffusive_phase_mg_prediction.ipynb')
notebook = {'cells': cells, 'metadata': {
    'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
    'language_info': {'name': 'python', 'version': '3'}}, 'nbformat': 4, 'nbformat_minor': 4}
output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1)+'\n', encoding='utf-8')
print('Generated', output)
