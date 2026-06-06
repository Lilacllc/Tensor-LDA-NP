"""End-to-end T-LDA / T-LDA-NP demo on synthetic 3-mode tensor data.

Generates two Gaussian-blob classes of 6x6x6 tensors, fits T-LDA, calibrates a
Neyman-Pearson threshold on a class-0 hold-out, and reports test accuracy plus
the empirical class-0 error rate under both the default (plug-in LDA) threshold
and the NP threshold (which constrains that error to roughly ``alpha``).

Run with:  python examples/quickstart.py
"""

import numpy as np

from tensor_lda_np import TensorLDA, np_threshold


def make_blobs(rng, n, shape, shift):
    return rng.standard_normal((n,) + shape) + shift


def main():
    rng = np.random.default_rng(0)
    shape = (6, 6, 6)

    # A structured (not uniform) mean shift gives moderate, not trivial,
    # class overlap, so the NP threshold visibly tightens the class-0 error.
    shift = np.zeros(shape)
    shift[:3, :3, :3] = 0.4

    X0_train = make_blobs(rng, 200, shape, 0.0)
    X1_train = make_blobs(rng, 200, shape, shift)
    X0_calib = make_blobs(rng, 200, shape, 0.0)
    X0_test = make_blobs(rng, 200, shape, 0.0)
    X1_test = make_blobs(rng, 200, shape, shift)

    model = TensorLDA(rank=(3, 3, 3)).fit(X0_train, X1_train)

    X_test = np.concatenate([X0_test, X1_test])
    y_test = np.concatenate([np.zeros(len(X0_test)), np.ones(len(X1_test))])

    y_pred = model.predict(X_test)

    alpha, delta = 0.05, 0.1
    calib_scores = model.decision_function(X0_calib)
    thr = np_threshold(calib_scores, alpha=alpha, delta=delta, focus_class=0)
    y_pred_np = model.predict(X_test, threshold=thr)

    is0 = y_test == 0
    print(f"default threshold      : acc={np.mean(y_pred == y_test):.3f}  "
          f"class0_error={np.mean(y_pred[is0]):.3f}")
    print(f"NP threshold (alpha={alpha}) : acc={np.mean(y_pred_np == y_test):.3f}  "
          f"class0_error={np.mean(y_pred_np[is0]):.3f}")


if __name__ == "__main__":
    main()
