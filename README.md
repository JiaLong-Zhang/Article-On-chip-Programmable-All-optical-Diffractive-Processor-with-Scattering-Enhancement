# On-chip Programmable All-optical Diffractive Processor with Scattering Enhancement

This repository contains MATLAB code for two complementary models used to study scattering-enhanced information processing under a limited number of trainable parameters. Both models perform classification on the MNIST digits **0, 1, 5, and 8** and compare a system with scattering or feature mixing against a corresponding system without it.

## Models

### 1. Physical optical-chip model

The [Physical model](Physical-model/README.md) simulates a one-dimensional programmable optical processor. Images are resized to 8 x 8 and encoded into 64 Gaussian input fields. The optical field is propagated through a hard-boundary slab using an explicit modal expansion, passes through optional random scattering phase screens, and is controlled by trainable thermo-optic phase modulators. Classification is obtained from fundamental-mode energy measured at selected output ports.

The model compares devices with and without the static scattering region and supports GPU acceleration for the computationally intensive propagation and training process.

### 2. Parameter-limited FCNN

The [parameter-limited FCNN](The-parameter-limited-FCNN/README.md) is a numerical comparison model. It uses a single fully connected linear softmax classifier whose updates are restricted to 79 selected weight positions. The baseline operates directly on expanded image features, while the scattering-inspired case first applies a fixed random orthogonal transformation that globally mixes the input information.

This model provides a compact reference for evaluating whether information mixing improves classification when the number of trainable degrees of freedom is limited.

## Repository structure

```text
.
├── README.md
├── Physical-model/
│   ├── README.md
│   ├── main.m
│   └── ...
└── The-parameter-limited-FCNN/
    ├── README.md
    ├── main.m
    └── ...
```

Each model directory contains its own detailed README with the mathematical formulation, source-file descriptions, dependencies, execution instructions, saved-result format, and known limitations.

## Requirements

The code is written for MATLAB and uses:

- Image Processing Toolbox for image resizing;
- Deep Learning Toolbox for softmax classification; and
- optionally, Parallel Computing Toolbox and a compatible NVIDIA GPU for accelerating the physical model.

Refer to the model-specific README files before running the experiments. Although both directories include an `MNIST.mat` file, their internal MAT-file schemas differ and the files should not be exchanged between the two models without adapting the data loaders.

## Dataset

Both converted `MNIST.mat` files are included so that the experiments can run without a separate preprocessing step. Their internal schemas differ, so each file must remain with its corresponding model. See [DATASETS.md](DATASETS.md) for source attribution, variable layouts, and checksums.

## Citation

The associated article has not yet been published. A software citation is provided in [CITATION.cff](CITATION.cff); publication metadata can be added after the article is available.

## License

The source code and original documentation in this repository are released under the [MIT License](LICENSE), copyright (c) 2026 Jialong Zhang. The bundled MNIST data are third-party material and are not relicensed by the software license; see [DATASETS.md](DATASETS.md).
