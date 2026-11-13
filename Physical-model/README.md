# Hard-Boundary Modal Optical Neural-Chip Model

This directory contains a MATLAB implementation of a one-dimensional, scalar optical-chip model for four-class MNIST classification. The model encodes resized image pixels into an array of Gaussian input fields, propagates the optical field through a hard-wall slab by explicit modal decomposition, optionally applies static random scattering phase screens, applies trainable thermo-optic phase screens, and reads the result through fundamental-mode overlaps at eight output ports.

The main experiment compares the same trainable device **with** and **without** the random scattering region. Both cases are trained with a two-sided random-perturbation update followed by Adam-style moment normalization. Ten independent repeats are run by default.

> **Research-code status:** the implementation is intended for reproducing numerical experiments, not as a general-purpose photonics simulator. Read [Current test status and known issues](#current-test-status-and-known-issues) before relying on the results.

## Model at a glance

```mermaid
flowchart LR
    A[MNIST digits 0, 1, 5, 8] --> B[Resize to 8 x 8]
    B --> C[64 Gaussian input channels]
    C --> D[Hard-wall modal propagation]
    D --> E[Three static scattering phase screens]
    E --> F[Eight-by-N trainable thermal controls]
    F --> G[Eight output waveguide blocks]
    G --> H[Fundamental-mode energy]
    H --> I[Class ports 3-6]
    I --> J[Softmax cross-entropy]
```

The no-scattering comparison follows the same pipeline, but each scattering phase screen is identically zero, so its complex transmission is one.

## Default experiment

| Item | Current setting |
|---|---:|
| Wavelength | 1.55 um |
| Slab effective index | 2.8478 |
| Cladding refractive index | 1.44 |
| Effective device width | 336 um |
| Hard-wall simulation width | 340 um |
| Interior transverse samples | 8,191 |
| Input channels | 64 |
| Training samples | 200: 50 per class |
| Test samples | 160: 40 per class |
| Scattering layers | 3 |
| Scattering period | 0.5 um |
| Thermal rows | 8 |
| Thermal columns used by `main.m` | 10 |
| Trainable thermal controls | 80 |
| Output ports | 8 |
| Classification ports | 3, 4, 5, and 6 |
| Training epochs | 1,000 |
| Independent repeats | 10 |
| Test interval | Every 5 epochs, plus epoch 1 |
| Numeric precision | Single by default |
| Preferred backend | GPU, with optional CPU fallback |

All lengths in the configuration are expressed in SI units (metres), and all phases are expressed in radians.

## Physical and numerical formulation

### 1. Dataset encoding

`loadData.m` selects MNIST classes `0`, `1`, `5`, and `8`. The labels are remapped to the one-based classifier indices `1`, `2`, `3`, and `4`. For each class, the script takes the first 50 training images and the first 40 test images found in the MAT file. No random sampling or shuffling is performed.

Each 28 x 28 image is:

1. resized to 8 x 8 by bilinear interpolation;
2. flattened to 64 values using MATLAB's column-major reshape order; and
3. normalized independently by its maximum pixel value, if nonzero.

The 64 values modulate 64 equally spaced Gaussian input channels. For sample \(s\), the input field is

\[
E_s(x,0)=\sum_{q=1}^{64} a_{s,q}
\exp\!\left[-\left(\frac{x-x_q}{w_0}\right)^2\right],
\]

where \(a_{s,q}\) is the normalized pixel value, \(x_q\) is the centre of input channel \(q\), and the default Gaussian waist is \(w_0=0.4\,\mu\mathrm{m}\).

### 2. Hard-boundary modal basis

Only interior transverse samples are stored. The omitted samples at the two walls satisfy the Dirichlet condition \(E=0\). `build_hard_boundary_modes.m` constructs discrete, normalized sine modes and follows the reference implementation's effective-width correction:

\[
W_e = W + \frac{\lambda}{\pi\sqrt{n_{\mathrm{eff}}^2-n_{\mathrm{clad}}^2}}.
\]

The retained mode count is derived from

\[
N_{\mathrm{ref}}=\left\lfloor
\frac{2W_e n_{\mathrm{eff}}}{\lambda}-1
\right\rfloor,
\]

after which indices \(m=1,\ldots,N_{\mathrm{ref}}+1\) are retained. Their transverse and longitudinal wavenumbers are

\[
k_{x,m}=\frac{m\pi}{W_e}, \qquad
\beta_m=\sqrt{\left(\frac{2\pi n_{\mathrm{eff}}}{\lambda}\right)^2-k_{x,m}^2}.
\]

One convention is intentionally inherited from the reference code: the propagation constants use the corrected width \(W_e\), while the sampled transverse sine fields use the physical hard-wall width \(W\).

### 3. Modal propagation

For a propagation distance \(d\), `hard_boundary_modal_propagate.m` explicitly performs projection, phase accumulation, and reconstruction:

\[
a_m=\int E(x)\phi_m^*(x)\,dx,
\]

\[
E(x,d)=\sum_m a_m\exp(i\beta_m d)\phi_m(x).
\]

The integrals are evaluated by matrix multiplication with the uniform grid spacing `dx`. `prepare_simulation.m` caches modal phase factors for all distinct distances used in the chip, avoiding repeated operator construction during training.

### 4. Static scattering phase screens

Each scattering layer is a thin phase-only screen. Across the 336-um active width, the default 0.5-um period creates 672 elements. Their unwrapped phases follow a random walk:

\[
\theta_j=\theta_{j-1}+\Delta\theta_j,
\qquad
\Delta\theta_j\sim\mathcal{U}(-\Delta\theta_{\max},\Delta\theta_{\max}),
\]

with \(\Delta\theta_{\max}=\pi\) by default. The complete staircase is convolved with a truncated Gaussian response with default standard deviation 0.07 um and truncation radius four standard deviations.

The left background is fixed to zero phase. The right background is set to the multiple of \(2\pi\) nearest to the final unwrapped plateau, so both external backgrounds have unit complex transmission. The resulting optical screen is `exp(1i * phase_profile)`.

The scattering realization is static during optimization. It is rebuilt from `cfg.random_seed` at the start of each comparison case.

### 5. Thermo-optic modulation

The trainable region contains eight transverse heater rows and a configurable number of longitudinal columns. `main.m` currently overrides the default and uses ten columns, giving 80 control values.

Each heater row contributes a Gaussian spatial response with standard deviation 5 um. For column \(c\), the phase is

\[
\Phi_c(x)=\Phi_{\max}\sum_{r=1}^{8}T_{r,c}G_r(x),
\]

where \(\Phi_{\max}=2\pi\), \(T_{r,c}\) is a trainable control, and \(G_r(x)\) is the cached Gaussian basis of heater row \(r\). The field is multiplied by \(\exp[i\Phi_c(x)]\) at each thermal column.

The initial controls are sampled uniformly from `[0.4, 0.6]`. The optimizer does not clamp them afterward.

### 6. Output measurement and classification

The active width is divided into eight equal output blocks. Each block is treated as a hard-wall single-mode output waveguide. `prepare_simulation.m` builds a normalized positive sine half-wave for the fundamental mode of each block, including trapezoidal quadrature weights at the sampled block endpoints.

`collect_output_energy.m` returns three measurements:

- `output_fundamental_energy`: squared magnitude of the fundamental-mode overlap;
- `output_block_intensity_sum`: unweighted pointwise sum `sum(abs(E).^2)` inside each block; and
- `output_perturbed_fundamental_energy`: fundamental-mode energy multiplied by independent output noise.

Only the perturbed fundamental-mode energies at ports 3 through 6 enter the four-class loss. The current implementation uses a multiplicative factor uniformly distributed between `0.975` and `1.025`, i.e. +/-2.5%. The selected port energies are divided by a softmax temperature, passed through `softmax`, and evaluated with mean cross-entropy. Classification accuracy is the fraction of maximum-probability predictions matching the remapped labels.

The with-scattering case uses a temperature of `1e-9`; `main.m` changes the no-scattering case to `1e-8`.

## Optimization procedure

For every epoch, `main.m` samples an independent perturbation matrix

\[
\Delta T\sim\mathcal{U}(-0.008,0.008)
\]

and evaluates the training loss at \(T+\Delta T\) and \(T-\Delta T\). The implemented gradient-like signal is

\[
g = 2\,[L(T+\Delta T)-L(T-\Delta T)]\,\Delta T.
\]

This is the exact update in the source; it should not be interpreted as the canonical SPSA formula, which normally includes a perturbation-dependent normalization. The signal is passed through Adam-style first- and second-moment updates with default parameters:

- learning rate: `0.01`;
- beta1: `0.9`;
- beta2: `0.999`; and
- epsilon: `1e-8`.

The plus and minus forward passes each generate new output-noise samples. Consequently, both the loss estimate and the perturbation update are stochastic.

## Repository contents

| Path | Purpose |
|---|---|
| `main.m` | Runs ten repeats for the with-scattering and without-scattering cases, trains the thermal controls, reports metrics, and saves histories. |
| `default_config.m` | Central definition of compute, geometry, scattering, thermal, output, training, and save settings. |
| `loadData.m` | Selects four MNIST classes and creates balanced 8 x 8 train/test batches. |
| `build_input_field.m` | Maps the 64 image values to a batch of 64-channel Gaussian optical fields. |
| `build_hard_boundary_modes.m` | Constructs normalized Dirichlet sine modes and their reference-model propagation constants. |
| `build_modal_propagation_operator.m` | Creates the modal phase factor `exp(1i * beta * distance)`. |
| `hard_boundary_modal_propagate.m` | Projects fields into modes, propagates the coefficients, and reconstructs the fields. |
| `build_scatter_phase.m` | Generates and smooths an unwrapped random-walk scattering phase screen. |
| `build_thermal_phase.m` | Combines trainable heater powers with cached Gaussian thermal basis functions. |
| `prepare_simulation.m` | Validates configuration, chooses CPU/GPU, transfers arrays, caches propagation operators, and builds the output analyzer. |
| `simulate_optical_chip.m` | Executes one batched forward pass through every propagation segment and phase screen. |
| `collect_output_energy.m` | Calculates output fundamental-mode energy, block intensity, and noisy energy. |
| `costFunction.m` | Applies the selected class ports, softmax temperature, cross-entropy, and accuracy calculation. |
| `test_scatter_phase_profile.m` | Checks random-walk increments, smoothing, background phase, and the disabled-scatter path. |
| `test_hard_boundary_modal_propagation.m` | Checks mode count, beta values, orthogonality, single-mode propagation, optional GPU agreement, and output projection. |
| `test_random_input_chip_propagation.m` | Produces a longitudinal intensity comparison for one random input with and without scattering. |
| `MNIST.mat` | Dataset used by this model; see [Dataset format](#dataset-format). |
| `results_gpu/` | Precomputed training-history MAT files supplied with the project. |

## Requirements

- MATLAB. R2020a or later is recommended because the visualization utility uses `tiledlayout` and `exportgraphics`.
- Image Processing Toolbox for `imresize`.
- Deep Learning Toolbox for `softmax`.
- Optional: Parallel Computing Toolbox and a MATLAB-compatible NVIDIA CUDA GPU for GPU execution.

The default `8191`-sample grid and explicit field-to-mode matrix products make full CPU training computationally expensive. GPU execution with single precision is the intended configuration. If no compatible GPU is found and `cfg.compute.allow_cpu_fallback` is `true`, the program continues on the CPU.

## Quick start

1. Open MATLAB and change to this directory:

   ```matlab
   cd('path/to/repository/Physical-model')
   ```

2. Check the lightweight scattering test:

   ```matlab
   test_scatter_phase_profile
   ```

3. Review `default_config.m`, especially the GPU selection, number of repeats, and number of epochs.

4. Run the complete comparison:

   ```matlab
   main
   ```

By default, `main.m` runs the with-scattering case first and the no-scattering case second. The complete default job consists of 10 repeats x 1,000 epochs x 2 comparison cases, with two training forward passes per epoch and periodic test passes.

### A shorter smoke run

The run length is controlled by fields returned from `default_config.m`, but `main.m` currently constructs that configuration internally. For a quick experiment, temporarily reduce these values in `default_config.m`:

```matlab
cfg.training.iterations = 10;
cfg.repeatnum = 1;
cfg.training.display_interval = 1;
cfg.test.test_interval = 5;
```

Reducing `cfg.num_x` is not always valid: the grid must still have at least as many degrees of freedom as the retained reference modes, and it changes discretization accuracy.

## Configuration guide

The main configuration groups are:

| Group | Controls |
|---|---|
| `cfg.compute` | GPU enable/fallback, GPU index, and numeric precision. |
| `cfg.input` | Number of input waveguides, Gaussian waist, and distance to the first scatterer. |
| `cfg.scatter` | Enable flag, layer count, period, random-walk step bound, smoothing, and longitudinal spacing. |
| `cfg.thermal` | Heater rows/columns, spacing, Gaussian response, and maximum phase. |
| `cfg.output` | Number of output blocks, class-port mapping, and softmax temperature. |
| `cfg.training` | Epoch count, perturbation scale, learning rate, Adam moments, and logging interval. |
| `cfg.test` | Test-evaluation interval. |

Important implementation details:

- `main.m` overrides `cfg.thermal.num_columns` with `10`.
- `main.m` rebuilds `cfg.file_name` after that override.
- `cfg.thermal.power_range` is defined but is not used by the current initialization code; initialization is hard-coded to `[0.4, 0.6]` in `main.m`.
- The no-scattering comparison changes both the scattering flag and the softmax temperature.
- A zero propagation distance is supported by returning an empty phase operator and passing the field through unchanged.

## Saved outputs

When `cfg.save_results` is `true`, each case is written to `results_gpu/` as

```text
<cfg.file_name>_withscatter.mat
<cfg.file_name>_withoutscatter.mat
```

Each generated file contains:

| Variable | Default shape | Meaning |
|---|---:|---|
| `cost_plus_history` | 10 x 1000 | Loss from the positive perturbation pass. |
| `cost_minus_history` | 10 x 1000 | Loss from the negative perturbation pass. |
| `trainAccuracy_history` | 10 x 1000 | Accuracy from the positive training pass. |
| `testAccuracy_history` | 10 x 201 | Test accuracy at epoch 1 and epochs 5, 10, ..., 1000. |
| `repeat_seeds` | 1 x 10 | CPU/GPU seeds assigned to the repeats. |

The saved files do not contain the final thermal-control matrix, configuration structure, scattering profile, or runtime operators.

### Precomputed files included in this directory

The following values were calculated directly from the final column of each supplied `testAccuracy_history` array and are reported as mean +/- sample standard deviation over ten repeats:

| Archived filename label | Without scattering | With scattering |
|---|---:|---:|
| `four` | 0.5869 +/- 0.0492 | 0.8000 +/- 0.0477 |
| `six` | 0.4667 +/- 0.0707 | 0.7042 +/- 0.0565 |
| `eight` | 0.3113 +/- 0.1088 | 0.4946 +/- 0.1095 |

These are summaries of the bundled files, not newly reproduced benchmarks. The current source fixes the selected MNIST labels to four classes, and it does not define how the archived `six` and `eight` configurations were produced. Treat those filename components as historical experiment labels unless the corresponding configuration is documented separately.

## Visualization utility

Run

```matlab
results = test_random_input_chip_propagation();
```

to trace one random 64-channel input through paired with-scattering and without-scattering devices. The utility:

- uses the same input, thermal controls, modes, sampling grid, and color scale for both cases;
- advances modal coefficients in longitudinal steps no larger than 0.1 um;
- reconstructs selected transverse samples in chunks to reduce MATLAB/GPU call overhead; and
- saves `random_input_chip_propagation.png` in this directory.

This is substantially more expensive than the lightweight unit checks because it records many longitudinal planes.

## Reproducibility

`cfg.random_seed` defaults to `20260808`. The code uses it to reproduce the static scatterer and defines repeat seeds as `random_seed + 0:repeatnum-1`. For paired comparisons, repeat number `r` starts from the same CPU seed in both cases. When a GPU is used, the program also attempts to seed `parallel.gpu.rng`.

Exact bitwise equality across CPU and GPU, MATLAB releases, CUDA versions, or different GPU models is not guaranteed. Single-precision reductions and random-number implementations can produce small differences.

## Dataset format

The included `MNIST.mat` must contain exactly the variables used by `loadData.m`:

| Variable | Shape | Current class |
|---|---:|---|
| `train_image_mnist` | 28 x 28 x 60000 | `double` |
| `train_image_label` | 60000 x 1 | `double` |
| `test_image_mnist` | 28 x 28 x 10000 | `double` |
| `test_image_label` | 10000 x 1 | `double` |

`loadData.m` searches first beside the code and then one directory above it.

## Current test status and known issues

The supplied tests were checked with MATLAB R2023a in a CPU-only environment:

| Check | Current status |
|---|---|
| Scatter random walk, smoothing, background, and disabled mode | Passes. |
| Reference mode count, beta, orthogonality, and CPU single-mode propagation | Passes. |
| GPU/CPU propagation agreement | Skipped when no compatible GPU is available. |
| Output fundamental-mode noise assertion | Fails because the test still contains the former +/-3% expectation. |

The intended and implemented output fluctuation is +/-2.5%, and the comment in `collect_output_energy.m` states that value. The validation file retains the legacy `0.03` expectation by design, so this final assertion remains a documented known failure. The physical-mode checks run successfully before the assertion is reached.

Additional limitations to keep in mind:

- The model is one-dimensional and scalar; it does not resolve full-vector electromagnetic fields, polarization coupling, reflections, or material dispersion.
- Scattering and thermal elements are ideal thin phase screens.
- Training and evaluation use fixed, small, balanced subsets rather than the complete MNIST split.
- Samples are selected in dataset order and are not shuffled.
- The no-scattering comparison also uses a different softmax temperature, so scattering is not the only changed setting.
- Thermal controls are not constrained after initialization.
- Saved result files omit the learned controls and full configuration, limiting exact post hoc reconstruction.

## Citation and license

The associated article has not yet been published. Use the repository-level `CITATION.cff` for the current software citation and update it with the article metadata after publication. The source code and original documentation are covered by the repository-level MIT License; the bundled MNIST data remain subject to their original third-party terms.
