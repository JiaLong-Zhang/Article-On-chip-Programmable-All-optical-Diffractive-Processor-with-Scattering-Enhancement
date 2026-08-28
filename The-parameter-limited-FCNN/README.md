# Parameter-Limited Fully Connected Neural Network

This directory contains a compact MATLAB baseline for studying four-class MNIST classification under a limited number of trainable weight updates. It compares a direct 256-feature linear softmax classifier with the same classifier preceded by a fixed random orthogonal mixing matrix. The two cases are named `noscatter` and `scatter` in the source to parallel a physical scattering experiment.

Despite the directory name, the current model is not a deep or multilayer FCNN. It is a **single fully connected linear classifier without a bias term**, followed by multiplicative output noise and softmax. Its main purpose is to provide a parameter-limited numerical comparison to the optical model.

> **Important interpretation:** the 79-entry mask limits which weight entries receive perturbations and optimizer updates. It does not remove the remaining connections from the forward pass. See [What “parameter-limited” means here](#what-parameter-limited-means-here).

## Experiment at a glance

```mermaid
flowchart LR
    A[MNIST digits 0, 1, 5, 8] --> B[Resize to 8 x 8]
    B --> C[Normalize each image]
    C --> D[64 features]
    D --> E[Repeat every feature four times]
    E --> F[256 features]
    F --> G1[Direct / noscatter]
    F --> G2[Random SO(256) mixing / scatter]
    G1 --> H[4 x 256 linear classifier]
    G2 --> H
    H --> I[Divide logits by 10]
    I --> J[Independent +/-2% multiplicative noise]
    J --> K[Softmax and cross-entropy]
```

## Default experiment

| Item | Current setting |
|---|---:|
| Selected labels | 0, 1, 5, and 8 |
| Training samples | 200: 50 per class |
| Test samples | 160: 40 per class |
| Resized image | 8 x 8 |
| Original feature count | 64 |
| Expanded feature count | 256 |
| Output classes | 4 |
| Dense weights in `T` | 4 x 256 = 1,024 |
| Masked update positions | 79 |
| Fraction of weights updated | 79 / 1,024 = 7.71% |
| Bias terms | None |
| Training epochs | 10,000 per case |
| Test interval | Every 5 epochs |
| Independent repeats | 10 |
| Perturbation amplitude | +/-0.03 at masked entries |
| Logit noise | +/-2% per element and function call |

## Data preparation

`select_and_preprocess_dataset.m` loads `MNIST.mat` and selects the first requested number of examples from each class. For the default four classes, this gives 50 training and 40 test samples per class. Original labels are remapped to the one-based indices `1`, `2`, `3`, and `4` used by MATLAB array indexing.

Each image is:

1. converted to `double`;
2. resized from 28 x 28 to 8 x 8 with bilinear interpolation;
3. flattened to 64 features using MATLAB's column-major reshape order; and
4. normalized independently by its maximum value, if nonzero.

The resulting matrices have shapes:

```text
data_x_train_origin: 64 x 200
data_y_train_origin:  1 x 200
data_x_test_origin:   64 x 160
data_y_test_origin:    1 x 160
```

`main.m` then calls `repelem(data_x_*, 4, 1)`. This repeats every feature row four times and produces 256 x N inputs. It does not create four independent learned projections; the expanded representation initially contains four identical copies of every original feature.

## The classifier

For an input matrix \(X\in\mathbb{R}^{256\times N}\), `costFunction.m` computes

\[
Z=\frac{TX}{10},
\]

where \(T\in\mathbb{R}^{4\times256}\). There is no bias vector and no hidden activation.

Every logit is then multiplied by independent uniform noise:

\[
\widetilde{Z}_{c,n}=Z_{c,n}\,\eta_{c,n},
\qquad
\eta_{c,n}\sim\mathcal{U}(0.98,1.02).
\]

Softmax is applied down the four-class dimension. The objective is mean cross-entropy, and accuracy is the fraction of samples whose maximum-probability class matches the remapped label.

Because `costFunction` draws new noise every time it is called, repeated evaluation of an unchanged `T` and dataset can return slightly different loss and accuracy values.

## Direct and mixed-feature cases

Within each repeat, the source runs two sequential experiments.

### `noscatter`: direct expanded features

The classifier receives the 256-row repeated input directly:

\[
X_{\mathrm{direct}}=X_{\mathrm{expanded}}.
\]

Its epoch-dependent learning rate is

\[
\alpha_{\mathrm{direct}}(e)=0.04+0.02\exp(-2e/10000).
\]

### `scatter`: fixed random orthogonal mixing

`generateRandomRotation.m` draws a standard-normal 256 x 256 matrix, performs QR decomposition with sign correction, and forces determinant +1. The result is a Haar-distributed matrix in the special orthogonal group \(SO(256)\), up to numerical precision.

The inputs become

\[
X_{\mathrm{mixed}}=UX_{\mathrm{expanded}},
\qquad U^TU=I,\quad\det(U)=1.
\]

This operation preserves Euclidean norms and inner products while globally mixing the repeated input coordinates. `U` is fixed during that training run and is not optimized.

The mixed case uses a different learning-rate schedule:

\[
\alpha_{\mathrm{mixed}}(e)=0.03+0.02\exp(-2e/10000).
\]

The direct and mixed cases reuse the same initial classifier `T0` and the same 79-entry update mask within a repeat. They do not reuse optimizer state; the first and second moments are reset before the mixed case.

## What “parameter-limited” means here

`generateRandomMask.m` selects exactly 79 distinct positions from the 4 x 256 weight matrix. At every epoch, the random perturbation is multiplied by this fixed mask:

```matlab
deta_t = (rand(size(T))*2-1) * 0.03 .* mask;
```

The gradient-like signal is also zero outside those positions, so Adam never changes the other 945 weights. However, `costFunction.m` uses the full dense matrix `T`:

```matlab
out = T * data_x / 10;
```

Therefore:

- all 1,024 initialized weights participate in inference;
- exactly 79 weights are trainable under the current update rule; and
- 945 weights remain fixed at their random initial values.

Although the Chinese comments in `generateRandomMask.m` describe disconnected or covered connections, the mask is not applied to `T` in the forward pass. If a truly sparse-connectivity baseline is intended, the forward model would also need to use a masked weight matrix.

## Optimization procedure

For every epoch, the script evaluates the noisy loss at \(T+\Delta T\) and \(T-\Delta T\), where nonzero entries of \(\Delta T\) are uniformly sampled from `[-0.03, 0.03]`. It then forms

\[
g=2\Delta T\,[L(T+\Delta T)-L(T-\Delta T)].
\]

This is the exact implemented estimator. It is a two-sided random-perturbation update, but it is not the canonical SPSA expression because it does not divide by the perturbation magnitude or multiply by its inverse.

The update uses Adam-style moments:

- beta1 = `0.9`;
- beta2 = `0.999`; and
- epsilon = `1e-8`.

The two loss evaluations draw independent logit-noise arrays. The difference `cost0 - cost1` therefore combines the effect of the parameter perturbation with stochastic evaluation noise.

## Repository contents

| Path | Purpose |
|---|---|
| `main.m` | Loads and expands data, runs ten direct/mixed comparisons, performs optimization, and plots the current repeat's test trajectories. |
| `costFunction.m` | Implements dense logits, multiplicative logit noise, softmax, cross-entropy, and accuracy. |
| `select_and_preprocess_dataset.m` | Selects balanced class subsets, resizes images to 8 x 8, normalizes them, and returns feature matrices. |
| `generateRandomMask.m` | Selects an exact number of unique trainable/update positions in the weight matrix. |
| `generateRandomRotation.m` | Generates a random determinant-one orthogonal mixing matrix. |
| `validate_datasets_mat.m` | General validation utility for MNIST, Fashion-MNIST, SVHN, CIFAR-10, and STL-10 MAT files. |
| `MNIST.mat` | MNIST data used by `main.m`; see [Dataset format](#dataset-format). |
| `result/` | Precomputed accuracy histories supplied with this directory. |

## Requirements

- MATLAB. R2018b or later is recommended for the syntax used by the preprocessing code.
- Image Processing Toolbox for `imresize`.
- Deep Learning Toolbox for `softmax`.

No GPU-specific code is used. The matrices are small, but the default job still performs 10 repeats x 2 cases x 10,000 epochs with multiple full-batch objective evaluations per epoch.

## Quick start

`select_and_preprocess_dataset.m` loads `MNIST.mat` by a relative filename, so change MATLAB's working directory to this folder before running the script:

```matlab
cd('path/to/repository/The-parameter-limited-FCNN')
main
```

The script creates two figures:

- Figure 1: direct and mixed test-accuracy histories for the current repeat;
- Figure 2: direct and mixed test-loss histories for the current repeat.

The horizontal axis is the test-record index `1:2000`, not the epoch number. Record `k` corresponds to epoch `5*k`.

### Short smoke run

For a quick execution check, temporarily change these constants near the top of `main.m`:

```matlab
iteration_num = 10;
test_interval = 5;
repeatNum = 1;
```

A noninteractive function-level smoke check can also be run without the full training loop:

```matlab
[xTrain, yTrain, xTest, yTest] = ...
    select_and_preprocess_dataset([0 1 5 8], 200, 160);
xTrain = repelem(xTrain, 4, 1);
mask = generateRandomMask(4, size(xTrain, 1), 79);
U = generateRandomRotation(size(xTrain, 1));
[loss, accuracy] = costFunction(xTrain, yTrain, rand(4, size(xTrain, 1)));

assert(isequal(size(xTrain), [256 200]));
assert(nnz(mask) == 79);
assert(norm(U' * U - eye(256), 'fro') / sqrt(256) < 1e-12);
assert(abs(det(U) - 1) < 1e-10);
```

## Saving results

The current `main.m` does **not** call `save`. After the script finishes, all history arrays remain in the MATLAB base workspace. To save a run manually, use for example:

```matlab
if ~isfolder(fullfile(scriptDirectory, 'result'))
    mkdir(fullfile(scriptDirectory, 'result'));
end

save(fullfile(scriptDirectory, 'result', 'four_Fully connected layer.mat'), ...
    'acc_iteration_noscatter', 'cost_iteration_noscatter', ...
    'acc_iteration_noscatter_test', 'cost_iteration_noscatter_test', ...
    'acc_iteration_scatter', 'cost_iteration_scatter', ...
    'acc_iteration_scatter_test', 'cost_iteration_scatter_test');
```

Choose a new filename if you do not want to overwrite the bundled file.

The precomputed files currently included in `result/` contain only four accuracy arrays:

| Variable | Shape | Meaning |
|---|---:|---|
| `acc_iteration_noscatter` | 10 x 10000 | Direct-case training accuracy. |
| `acc_iteration_noscatter_test` | 10 x 2000 | Direct-case test accuracy every five epochs. |
| `acc_iteration_scatter` | 10 x 10000 | Mixed-case training accuracy. |
| `acc_iteration_scatter_test` | 10 x 2000 | Mixed-case test accuracy every five epochs. |

They do not contain loss histories, final weights, masks, rotation matrices, or random-number states.

## Precomputed result summary

The following values were calculated directly from the final test-accuracy column in the supplied MAT files. Values are mean +/- sample standard deviation across ten repeats.

| Archived filename label | Direct / `noscatter` | Orthogonally mixed / `scatter` |
|---|---:|---:|
| `four` | 0.7731 +/- 0.0425 | 0.8775 +/- 0.0254 |
| `six` | 0.6867 +/- 0.0620 | 0.7721 +/- 0.0381 |
| `eight` | 0.4517 +/- 0.0736 | 0.6446 +/- 0.0383 |

These numbers summarize archived arrays and are not newly reproduced benchmarks. The current `main.m` fixes the experiment to four labels and does not describe how the `six` and `eight` files were configured. Do not infer undocumented class mappings or parameter counts from those filenames.

## Dataset format

The included `MNIST.mat` has this schema:

| Variable | Shape | Class |
|---|---:|---|
| `train` | 28 x 28 x 1 x 60000 | `uint8` |
| `train_label` | 60000 x 1 | `uint8` |
| `test` | 28 x 28 x 1 x 10000 | `uint8` |
| `test_label` | 10000 x 1 | `uint8` |

This format differs from the `MNIST.mat` used by the physical-model directory; the two files are not interchangeable without adapting their respective loaders.

### About `validate_datasets_mat.m`

The validation utility is broader than the current experiment. It expects all of these files beside the code:

```text
MNIST.mat
FashionMNIST.mat
SVHN.mat
CIFAR-10.mat
STL-10.mat
```

Only `MNIST.mat` is included here. As a result, calling `validate_datasets_mat` on the directory as supplied will stop when it reaches the first missing dataset. This does not prevent `main.m` from running, because the main experiment uses only MNIST.

## Reproducibility and comparison caveats

- `main.m` defines `randomSeed = 2026` but never calls `rng(randomSeed)`. Runs are therefore not reproducible from that variable as written. Add `rng(randomSeed, 'twister')` after the declaration if deterministic CPU random streams are required.
- The direct and mixed cases use different learning-rate schedules. Their comparison changes both feature mixing and optimizer step size.
- A new random mask, initial `T0`, and mixing matrix `U` are created in every repeat.
- Sample selection is deterministic but uses the first examples of each class; the data are not shuffled.
- Training and test accuracy are stochastic because logit noise is enabled during every `costFunction` call, including evaluation.
- The current script does not preserve masks, rotations, final weights, or RNG states, so the bundled histories alone are insufficient for exact reruns.
- The 256-dimensional expansion contains repeated features and adds no information before the orthogonal transform.
- The plots are overwritten on every repeat and have no legends or automatic export.

## Citation and license

The associated article has not yet been published. Use the repository-level `CITATION.cff` for the current software citation and update it with the article metadata after publication. The source code and original documentation are covered by the repository-level MIT License; the bundled MNIST data remain subject to their original third-party terms.
