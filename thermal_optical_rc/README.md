# Thermally Perturbed Scattering Media for Optical Reservoir Computing

This directory contains runnable Jupyter notebooks, model code, and Mackey–Glass data. The main experiment is `optical_physical_memory_rc.ipynb`: the entire SLM encodes only the current input, with no concatenation or electronic feedback. The input drives the material's thermal state, a local thermal phase perturbation modifies the fixed optical propagation, and the CCD speckle provides readout features.

## Running the experiment

Python 3.10 or later is recommended. Run the following commands after cloning the repository (on Windows, replace the virtual environment activation command with `.venv\Scripts\activate`):

```bash
cd thermal_optical_rc
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m notebook
```

Open `optical_physical_memory_rc.ipynb` in the browser and select **Kernel → Restart Kernel and Run All Cells**. Start Jupyter from this directory because the notebook uses relative paths to read `optical_physical_memory.py` and `MackeyGlass_t17.txt` from the same directory. No GPU or externally downloaded data is required.

Installing PyTorch may involve downloading large packages. The original example was run on a CPU; the locally verified versions are Python 3.14.4, NumPy 2.4.4, PyTorch 2.11.0, and Matplotlib 3.10.8.

## File descriptions

- `spatial_heat_diffusion.ipynb`: input-driven 2-D heat diffusion for editable 8×8 heating patterns on a provisional 10 mm sample and 25 mm platform. A 5.5 µm initial radius and a 63 µm diameter at 10 ms calibrate either an illustrative free-pulse model or a continuously heated model; sample-plane pitch, heat amplitude, diameter definition, source timing and camera magnification require experimental calibration. The notebook compares candidate pitch/FOV values and input histories with 10 ms source intervals; it does not simulate the full sample or an optical readout.
- `thermal_diffusion_2d.py`, `test_thermal_diffusion_2d.py`, and `make_spatial_heat_diffusion_notebook.py`: FFT diffusion with held spatial heat sources, physical/numerical checks, and a notebook generator. Run `python -m unittest -v test_thermal_diffusion_2d`. The generator writes its given path (or overwrites `spatial_heat_diffusion.ipynb` if no path is given).
- `phase_noise_region_rc.ipynb`: a separate phase-only MG experiment comparing the original ~80% support with smaller ~40% and ~20% supports, steeper center-to-edge profiles, stronger camera noise, static/instant controls, and fading τ = 2, 5, 10, 50. It includes teacher-forced and free MG prediction, independent-input history reconstruction, and a finite-exposure single-pulse diagnostic. All phase, noise and timing values are illustrative rather than calibrated. Free MG prediction explicitly feeds the digital prediction back to the input; teacher-forced operation has no electronic feedback.
- `phase_exposure.py`, `test_phase_exposure.py`, `test_phase_noise_region.py`, and `make_phase_noise_region_notebook.py`: finite-exposure intensity integration, camera-noise diagnostics, tests, and the generator for the notebook above. Run `python -m unittest -v test_phase_exposure test_phase_noise_region`. The generator writes the notebook at its given path (or overwrites `phase_noise_region_rc.ipynb` if no path is given).
- `ks_phase_memory_rc.ipynb`: full-field KS teacher-forced prediction using all 64 current spatial values. The input is thresholded on an ordered-column 64×64 plane, then each pixel is copied into a 4×4 block on a 256×256 SLM. Binary SLM phase is 0/π; phase-memory τ = 2, 5, 10, 50, 100. The 1,000-step test visualizes ground truth, predictions and signed spatial–temporal error maps for all conditions. A fixed weighted scalar input-to-phase drive is a phenomenological assumption, not an optical absorption model. The data are generated at runtime; no external KS data download is required.
- `ks_random_layout_128_legacy.ipynb`: the earlier shuffled 128×128 KS run (saved outputs locally; source-only on GitHub). To reproduce its shuffled component map under the current encoder, explicitly use `layout='shuffled'` with `block_size=1`.
- `ks_single_sensor_observer.ipynb`: the earlier single-sensor KS observer experiment, preserved separately. It uses a fixed SLM probe and predicts the remaining 63 positions, a different information regime from the full-field task.
- `ks_data.py`, `test_ks_data.py`, `make_ks_vector_field_notebook.py`, and `make_ks_phase_rc_notebook.py`: de-aliased Fourier ETDRK4 KS data generator, numerical tests, and full-field and single-sensor notebook generators. Run `python -m unittest -v test_ks_data`.
- `spatial_input_optics.py`, `test_spatial_input_optics.py`: fixed random threshold encoder for scalar MG and ordered-column full-vector KS, optical propagation, and corresponding tests; the original shuffled layout remains an explicit comparison option.
- `phase_only_verification.ipynb`: sections 1–5 retain the earlier direct phase/exponential-decay verification. The appended section models an input-driven, spatially diffusing effective phase on a provisional 10 mm sample with 20 ms steps. A fixed-threshold 8×8 input controls both the SLM phase and an explicitly assumed heater-power map; plots compare history-dependent and reset-per-step phase and speckle. The positive phase gain, heater pitch, input-to-absorption mapping and detector noise are illustrative, not measured material parameters; no RC readout is fitted.
- `phase_only_optics.py`, `diffusive_phase_verification.py`, `make_phase_only_notebook.py`, `test_phase_only.py`, and `test_diffusive_phase_verification.py`: phase models, fixed-optics propagation, notebook generator, and tests. Run `python -m unittest -v test_phase_only test_diffusive_phase_verification test_thermal_diffusion_2d`.
- `phase_only_rc_tests.ipynb`: Mackey–Glass teacher-forced and free-running prediction, independent-input delay reconstruction and nonlinear tasks for the input-driven phase-only model, including τ = 2, 5, 10, 50, 100 and instant, static, persistence, noisy, and ideal controls. The current scalar input is mapped to a full 2-D SLM phase image using a fixed random threshold mask. Free prediction explicitly feeds the digital readout back as input, clips feedback to [0, 1], and does not use true test inputs. With a fixed 2π per-unit input increment, changing τ also changes the steady-state phase magnitude. The notebook reports initial-state retention and phase drift: the 200-step washout is insufficient for τ=100. The first 2,000 input steps include 200 washout steps; the remaining 1,000 are the test segment.
- `phase_fixed_probe_legacy.ipynb`: the earlier MG phase-only results with a fixed SLM probe, preserved for comparison; it is not the current threshold-encoded input model.
- `phase_only_rc.py`, `make_phase_only_rc_notebook.py`, `test_phase_only_rc.py`, `test_phase_free_rollout.py`, and `test_phase_tau_sweep.py`: streaming RC simulation, free rollout, notebook generator, and tests. Run `python -m unittest -v test_phase_only_rc test_phase_free_rollout test_phase_tau_sweep`.
- `optical_physical_memory_rc.ipynb`: the main notebook, covering purely physical thermal memory, full-SLM input, objective pupils, noise, and multiple RC comparisons. The GitHub version does not contain saved execution outputs.
- `optical_physical_memory.py`: optical propagation without electronic feedback, an explicit thermal state, configurable noise, and ridge readout.
- `make_physical_memory_notebook.py`: optional script that generates the notebook above and overwrites the notebook of the same name.
- `optical_feedback_thermal_rc.ipynb`: an earlier electronic-feedback comparison, distinct from the current main experiment.
- `optical_feedback_thermal.py`: optical propagation, configurable noise, and ridge readout for the feedback version.
- `make_feedback_notebook.py`: optional script that generates the notebook above and overwrites the notebook of the same name.
- `thermal_free_decay_comparison.ipynb`: an earlier notebook without electronic feedback, using a different model from the current main experiment.
- `thermal_free_decay.py`: shared fixed propagation operators, thermal phase screen, camera features, and ridge readout.
- `MackeyGlass_t17.txt`: local input data used by the notebooks.
- `thermal_disorder_rc.py`, `run_thermal_rc_demo.py`, and `THERMAL_RC_MODEL.md`: an earlier input-driven thermal model and demonstration, with assumptions different from the main notebook.
- `make_thermal_notebook.py` and `execute_thermal_notebook.py`: optional notebook generation and execution scripts. The generation script overwrites the notebook of the same name in the current directory.
- `output/thermal_rc_diagnostics.png`: diagnostic results for the earlier input-driven model.
- `references/`: some original notebooks and the project PDF used as modeling references. The main experiment does not depend on these files.

## Model scope

The optical path in the main experiment is `O2 B D[k] A O1`: `A` and `B` are two stages of fixed random scattering, `O1` and `O2` are circular pupils, and `D[k]` is a Gaussian thermal phase screen on an effective plane inside the scattering medium, with a support covering approximately 80% of that plane. The default `thermal_gain=1.3` increases the thermal input gain. The Gaussian profile does not represent uniform heating within the support. The entire SLM encodes only the current input, with the default `phase = π u (0.5 + 0.5 M)`. The fixed random spatial mask `M` makes every SLM pixel respond continuously to the input. Downsampled CCD intensity provides the observed features and is not fed back to the SLM. This simplified model has not been calibrated to a specific material.

The input-driven condition evolves according to `a = exp(-dt/tau)` and `theta[k+1] = a*theta[k] + beta*u[k]`, with readout features `r[k] = H(theta[k], u[k])` and no electronic feedback. By default, `beta=(1-a)*thermal_gain`; `beta` can also be set explicitly. The assumption that the same input controls heating power requires experimental support. Pupils provide deterministic filtering; the model also includes static pupil wavefront error, SLM phase jitter, CCD photon shot noise, and electronic readout noise. This version increases the example noise and compares it with the previous version; these values have not been experimentally calibrated. `W_out` is fitted using ridge regression, as commonly done in ESNs. Teacher-forced one-step Mackey–Glass predictions should be interpreted alongside persistence, random-input delay reconstruction, and second-order tasks.

The time-series experiments consistently use the first 2,000 steps as the training segment, with the first 200 steps used only for washout, followed by 1,000 test steps. Mackey–Glass ridge hyperparameters are validated within the training segment, and test targets are excluded from the final fit. The thermal state evolves continuously across the boundary.
