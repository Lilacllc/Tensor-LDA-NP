# tensor-lda-np

**Tensor Linear Discriminant Analysis (T-LDA)** — a Fisher-style linear
discriminant for tensor-valued inputs — with an optional Neyman-Pearson
threshold helper (**T-LDA-NP**) for bounding one class's error rate.

This is the companion software package for a statistics methodology manuscript
(currently under review). It packages the T-LDA method in an install-and-go
form so you can apply it to your own tensor data without reconstructing the
paper's experiment code.

## Installation

```bash
pip install git+https://github.com/Lilacllc/Tensor-LDA-NP.git
```

Dependencies: `numpy`, `scipy`, `tensorly`, and `torch`. The numerical core
runs through TensorLY's PyTorch backend (set internally — importing the package
has no global side effects). `torch` is a large dependency; a CPU build is
sufficient for the example below.

## Quickstart

```python
import numpy as np
from tensor_lda_np import TensorLDA, np_threshold

# X0, X1: stacks of same-shaped tensors, one per class, e.g. shape (n, d1, d2, d3)
model = TensorLDA(rank=(3, 3, 3)).fit(X0_train, X1_train)

# Standard LDA prediction (plug-in threshold chosen at fit time):
y_pred = model.predict(X_test)

# Neyman-Pearson prediction: bound the class-0 error rate at alpha,
# calibrated on a held-out class-0 sample.
calib_scores = model.decision_function(X0_calib)
thr = np_threshold(calib_scores, alpha=0.05, delta=0.1, focus_class=0)
y_pred_np = model.predict(X_test, threshold=thr)
```

A complete, runnable script on synthetic data is in
[`examples/quickstart.py`](examples/quickstart.py).

## What is T-LDA / T-LDA-NP?

**T-LDA** generalizes linear discriminant analysis to tensor-valued
observations. Rather than vectorizing each tensor — which discards its
multi-way structure and yields an unwieldy full covariance — T-LDA models the
within-class covariance as Kronecker-separable across modes, estimates one
covariance per mode, and forms a discriminant tensor `B`. The decision score
for a sample `X` is the inner product `<X, B>`; `B` is low-rank-compressed with
a Tucker decomposition (the `rank` argument).

**T-LDA-NP** is the Neyman-Pearson variant: instead of minimizing overall
error, it bounds the error rate on a chosen *focus* class at a target level
`alpha` (with confidence `1 - delta`). `np_threshold` calibrates the decision
threshold for this, given decision-function scores on a held-out sample of the
focus class.

### Running on a GPU

The backend is PyTorch and respects the device of your input tensors. Pass
tensors that live on a CUDA device (e.g. `X0_train = X0_train.cuda()`) and the
fit/score computation runs there; pass NumPy arrays or CPU tensors to run on
the CPU.

## Attribution

The Neyman-Pearson **umbrella algorithm** implemented in `np_threshold` is
**not** a contribution of this package. It is due to:

> Tong, X., Feng, Y., & Li, J. J. (2018). Neyman-Pearson classification
> algorithms and NP receiver operating characteristics. *Science Advances*,
> 4(2), eaao1659.

This package includes a small, self-contained reimplementation purely for
installation convenience, so that calibrating an NP threshold does not require
R or the reference [`nproc`](https://cran.r-project.org/package=nproc) package.
For the full method, use `nproc`.

The novel contribution of this package and its accompanying manuscript is the
**T-LDA classifier**.

## Related work

The research repository with the full paper experiments, baselines, and
reproduction artifacts lives separately:
<https://github.com/Lilacllc/Tensor-NP-Classification>.

## Citation

The methodology manuscript is currently under review; a citation is
forthcoming. Please check back here, or contact the author, before citing.

## License

[MIT](LICENSE) © 2026 LIU, Lingchong
