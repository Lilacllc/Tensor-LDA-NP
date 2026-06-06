"""Neyman-Pearson umbrella threshold calibration.

This module provides :func:`np_threshold`, a small self-contained
reimplementation of the Neyman-Pearson (NP) *umbrella algorithm* of

    Tong, X., Feng, Y., & Li, J. J. (2018). Neyman-Pearson classification
    algorithms and NP receiver operating characteristics. *Science
    Advances*, 4(2), eaao1659.

The umbrella algorithm is **not** a contribution of this package. It is
included only so that calibrating an NP decision threshold for the T-LDA
classifier does not require R or the reference ``nproc`` package (CRAN),
which is the feature-complete implementation of the method.
"""

import numpy as np
from scipy.stats import binom

__all__ = ["np_threshold"]


def _violation_prob(alpha, n, k):
    return 1.0 - binom.cdf(k - 1, n, 1.0 - alpha)


def _get_k_star(alpha, delta, n):
    for k in range(1, n + 1):
        if _violation_prob(alpha, n, k) <= delta:
            return k
    return n


def np_threshold(scores, alpha=0.05, delta=0.1, focus_class=0):
    """Calibrate a Neyman-Pearson decision threshold from calibration scores.

    Given decision-function scores computed on a held-out sample drawn
    entirely from the *focus* class, return a threshold ``t`` such that, with
    probability at least ``1 - delta``, the population error rate on the focus
    class is at most ``alpha``. This is the umbrella algorithm of Tong, Feng &
    Li (2018); see the Notes and References.

    The classification rule paired with this threshold is the T-LDA rule
    "predict class 1 if ``decision_function(x) > t``" (see
    :meth:`tensor_lda_np.TensorLDA.predict`).

    Parameters
    ----------
    scores : array_like of shape (n_calib,)
        Decision-function scores for a calibration set drawn from the focus
        class only, e.g. ``model.decision_function(X_calib)``.
    alpha : float, default=0.05
        Target upper bound on the focus-class error rate.
    delta : float, default=0.1
        Tolerance: the bound holds with probability at least ``1 - delta``
        over the draw of the calibration set.
    focus_class : {0, 1}, default=0
        The class whose error rate is controlled. ``0`` bounds the rate of
        predicting class 1 on true class-0 inputs (yields a high threshold);
        ``1`` bounds predicting class 0 on true class-1 inputs (a low
        threshold).

    Returns
    -------
    threshold : float
        Threshold to pass to :meth:`TensorLDA.predict` as ``threshold=``.

    Notes
    -----
    The threshold is an order statistic of the calibration scores. With
    ``n = len(scores)``, the algorithm selects the smallest rank ``k*`` whose
    binomial tail bound satisfies the ``(alpha, delta)`` constraint and returns
    the ``k*``-th smallest score (``focus_class=0``) or the ``k*``-th largest
    score (``focus_class=1``). The sample size ``n`` is taken directly from
    ``scores``; there is no hidden default.

    This is a compact reimplementation for installation convenience. For the
    full method (multiple base classifiers, NP-ROC bands) use the reference R
    package ``nproc``.

    References
    ----------
    Tong, X., Feng, Y., & Li, J. J. (2018). Neyman-Pearson classification
    algorithms and NP receiver operating characteristics. *Science Advances*,
    4(2), eaao1659.
    """
    scores = np.asarray(scores, dtype=float).reshape(-1)
    n = scores.shape[0]
    if n == 0:
        raise ValueError("`scores` must contain at least one calibration score.")
    if focus_class not in (0, 1):
        raise ValueError("`focus_class` must be 0 or 1.")

    k_star = _get_k_star(alpha, delta, n)
    ordered = np.sort(scores)
    if focus_class == 0:
        return float(ordered[k_star - 1])
    return float(ordered[n - k_star])
