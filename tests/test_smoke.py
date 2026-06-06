import numpy as np

from tensor_lda_np import TensorLDA, np_threshold


def test_fit_predict_smoke():
    rng = np.random.default_rng(0)
    X0 = rng.standard_normal((20, 5, 5, 5))
    X1 = rng.standard_normal((20, 5, 5, 5)) + 0.5

    model = TensorLDA(rank=(2, 2, 2)).fit(X0, X1)
    assert hasattr(model, "B_")
    assert isinstance(model.threshold_, float)

    X = rng.standard_normal((7, 5, 5, 5))
    scores = model.decision_function(X)
    assert scores.shape == (7,)

    preds = model.predict(X)
    assert preds.shape == (7,)
    assert set(np.unique(preds)).issubset({0, 1})

    thr = np_threshold(model.decision_function(X0), alpha=0.1, delta=0.1, focus_class=0)
    preds_np = model.predict(X, threshold=thr)
    assert preds_np.shape == (7,)
