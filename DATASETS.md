# Dataset information

This repository includes two converted copies of the MNIST handwritten-digit dataset so that each MATLAB experiment can run without a separate download and conversion step.

The original MNIST database was created by Yann LeCun, Corinna Cortes, and Christopher J. C. Burges. The original project page is available at <https://yann.lecun.com/exdb/mnist/>.

The repository's MIT License applies to the source code and original documentation. It does not relicense these third-party dataset files. Users remain responsible for complying with the terms attached to the source from which the data were obtained. Confirm the provenance and redistribution terms of the converted MAT files before changing the repository from private to public.

## Included files

### `Physical-model/MNIST.mat`

| Variable | Shape | MATLAB class |
|---|---:|---|
| `train_image_mnist` | 28 x 28 x 60000 | `double` |
| `train_image_label` | 60000 x 1 | `double` |
| `test_image_mnist` | 28 x 28 x 10000 | `double` |
| `test_image_label` | 10000 x 1 | `double` |

SHA-256:

```text
38AE71CEFAF9FD8335352441998CDF63BB043E00D6D7B516D679558D23BBF3FD
```

### `The-parameter-limited-FCNN/MNIST.mat`

| Variable | Shape | MATLAB class |
|---|---:|---|
| `train` | 28 x 28 x 1 x 60000 | `uint8` |
| `train_label` | 60000 x 1 | `uint8` |
| `test` | 28 x 28 x 1 x 10000 | `uint8` |
| `test_label` | 10000 x 1 | `uint8` |

SHA-256:

```text
086E10AB2352F65962E2A87F75F4FA53C5982E681137B06CB9FE46230547CE5C
```

The two files are not interchangeable without adapting the corresponding data-loading function.
