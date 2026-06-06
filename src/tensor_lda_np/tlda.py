"""Tensor Linear Discriminant Analysis (T-LDA).

The T-LDA classifier is the contribution of the accompanying methodology
manuscript. It is a Fisher-style linear discriminant for tensor-valued
inputs: it estimates per-mode (Kronecker-separable) within-class covariances,
forms the discriminant tensor ``B`` from the difference of class means, and
low-rank-compresses ``B`` with a Tucker decomposition. The decision score for
a sample ``X`` is the inner product ``<X, B>``.

The numerical core is computed through TensorLY's PyTorch backend. The backend
is set inside the methods that need it, so importing this module has no global
side effects. To run on a GPU, pass input tensors that live on a CUDA device.
"""

import numpy as np
import tensorly as tl

__all__ = ["TensorLDA"]


def _get_B_init(train0, train1, gamma=1e-5):
    device = train0.device
    mean0_hat = tl.mean(train0, axis=0)
    mean1_hat = tl.mean(train1, axis=0)
    Sigma_hat = []
    N = len(train0.shape) - 1
    d = np.prod(train0.shape[1:])
    n0 = train0.shape[0]
    n1 = train1.shape[0]

    B_hat = mean1_hat - mean0_hat
    for i in np.arange(N):
        di = train0.shape[i + 1]
        to_inv0 = tl.zeros([di, di]).to(device)
        to_inv1 = tl.zeros([di, di]).to(device)
        for j in np.arange(n0):
            to_mat0 = train0[j] - mean0_hat
            to_add0 = tl.base.unfold(to_mat0, i)
            to_inv0 = to_inv0 + tl.matmul(to_add0, to_add0.T)
        for j in np.arange(n1):
            to_mat1 = train1[j] - mean1_hat
            to_add1 = tl.base.unfold(to_mat1, i)
            to_inv1 = to_inv1 + tl.matmul(to_add1, to_add1.T)
        to_inv = (to_inv0 + to_inv1) / ((n0 + n1) * d / di) + gamma * tl.eye(di).to(device)
        Sigma_hat.append(tl.tensor(np.linalg.inv(to_inv.cpu())).to(device))
    B_hat = tl.tenalg.multi_mode_dot(B_hat, Sigma_hat)
    return B_hat


class TensorLDA:
    """Tensor Linear Discriminant Analysis classifier.

    A binary linear discriminant for tensor-valued inputs. :meth:`fit`
    estimates the discriminant tensor from two classes of training tensors;
    :meth:`decision_function` returns the raw discriminant score ``<X, B>`` for
    new samples; :meth:`predict` thresholds that score. By default
    :meth:`predict` uses the plug-in LDA threshold computed at fit time; pass
    ``threshold=`` (e.g. from :func:`tensor_lda_np.np_threshold`) for
    Neyman-Pearson use.

    Parameters
    ----------
    rank : int or tuple of int
        Tucker rank used to compress the discriminant tensor ``B``. As a tuple
        its length must match the number of modes of a single input sample
        (i.e. ``X0.ndim - 1``).
    gamma : float, default=1e-5
        Ridge term added to each per-mode within-class covariance before
        inversion, for numerical stability.

    Attributes
    ----------
    B_ : tensor of shape (d_1, ..., d_N)
        The fitted (Tucker-compressed) discriminant tensor. A sample's score is
        its inner product with ``B_``.
    threshold_ : float
        Plug-in LDA decision threshold estimated at fit time, used as the
        default by :meth:`predict`.

    Examples
    --------
    >>> from tensor_lda_np import TensorLDA, np_threshold
    >>> model = TensorLDA(rank=(3, 3, 3)).fit(X0_train, X1_train)
    >>> calib_scores = model.decision_function(X0_calib)
    >>> thr = np_threshold(calib_scores, alpha=0.05, delta=0.1, focus_class=0)
    >>> y_pred = model.predict(X_test, threshold=thr)
    """

    def __init__(self, rank, gamma=1e-5):
        self.rank = rank
        self.gamma = gamma

    def fit(self, X0, X1):
        """Fit the discriminant from two classes of training tensors.

        Parameters
        ----------
        X0 : array_like of shape (n0, d_1, ..., d_N)
            Training samples of class 0, stacked along the first axis.
        X1 : array_like of shape (n1, d_1, ..., d_N)
            Training samples of class 1, stacked along the first axis.

        Returns
        -------
        self : TensorLDA
            The fitted estimator.
        """
        tl.set_backend("pytorch")
        X0 = tl.tensor(X0)
        X1 = tl.tensor(X1)

        B_init = _get_B_init(X0, X1, self.gamma)
        B_tucker = tl.decomposition.tucker(B_init, self.rank)
        self.B_ = tl.tucker_to_tensor(B_tucker)

        mean = 0.5 * (tl.mean(X0, axis=0) + tl.mean(X1, axis=0))
        midpoint = float(tl.to_numpy(tl.tenalg.inner(mean, self.B_)))
        self.threshold_ = midpoint - np.log(X1.shape[0] / X0.shape[0])
        return self

    def decision_function(self, X):
        """Return the discriminant score ``<X, B_>`` for each sample.

        Parameters
        ----------
        X : array_like of shape (n, d_1, ..., d_N)
            Samples to score.

        Returns
        -------
        scores : numpy.ndarray of shape (n,)
            Raw discriminant scores. Larger scores favour class 1.
        """
        self._check_fitted()
        tl.set_backend("pytorch")
        X = tl.tensor(X)
        scores = tl.tenalg.inner(X, self.B_, tl.ndim(self.B_))
        return tl.to_numpy(scores).reshape(-1)

    def predict(self, X, threshold=None):
        """Predict class labels (0 or 1) for ``X``.

        Parameters
        ----------
        X : array_like of shape (n, d_1, ..., d_N)
            Samples to classify.
        threshold : float, optional
            Decision threshold. A sample is labelled 1 when its score exceeds
            ``threshold``. Defaults to the plug-in LDA threshold
            ``self.threshold_`` set at fit time; pass a value from
            :func:`tensor_lda_np.np_threshold` for Neyman-Pearson control.

        Returns
        -------
        y_pred : numpy.ndarray of shape (n,)
            Predicted labels in ``{0, 1}``.
        """
        scores = self.decision_function(X)
        if threshold is None:
            threshold = self.threshold_
        return (scores > threshold).astype(int)

    def _check_fitted(self):
        if not hasattr(self, "B_"):
            raise RuntimeError(
                "This TensorLDA instance is not fitted yet; call `fit` first."
            )
