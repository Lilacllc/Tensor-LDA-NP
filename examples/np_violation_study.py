"""Violation-rate study: T-LDA vs T-LDA-NP on synthetic tensor-Gaussian data.

This reproduces, in miniature, the Neyman-Pearson evaluation from the research
repo's ``simulation/VaryTrainsize/main.py``. The data model is the same: a
random low-rank (Tucker) discriminant tensor ``B`` scaled so ``||B||^2 == snr``,
with each class drawn as isotropic Gaussian tensors centred at ``0`` (class 0)
and ``B`` (class 1). The focus class is 0.

Over ``--reps`` independent repetitions it reports, for each (alpha, delta):

    violation rate = fraction of reps whose empirical Type-I error exceeds alpha

The Neyman-Pearson guarantee predicts ``violation rate <= delta`` for T-LDA-NP,
whereas plain T-LDA (plug-in threshold) leaves the Type-I error uncontrolled, so
its violation rate is typically near 1. Both classifiers share the *same* fitted
discriminant; they differ only in the threshold, which isolates the effect of
the NP calibration.

Run:
    python examples/np_violation_study.py
    python examples/np_violation_study.py --reps 100 --snr 4 --device cuda

Reference: Tong, Feng & Li (2018) for the umbrella algorithm; the research repo
at https://github.com/Lilacllc/Tensor-NP-Classification for the simulation.
"""

import argparse

import numpy as np
from scipy.stats import norm

from tensor_lda_np import TensorLDA, np_threshold

AB_SETS = [(0.05, 0.10), (0.10, 0.20)]


def low_rank_signal(rng, shape, rank, snr):
    """Random rank-``rank`` Tucker tensor with orthonormal factors, ||B||^2==snr."""
    B = rng.standard_normal(rank)
    for mode, (d, r) in enumerate(zip(shape, rank)):
        Q, _ = np.linalg.qr(rng.standard_normal((d, r)))
        B = np.moveaxis(np.tensordot(Q, B, axes=([1], [mode])), 0, mode)
    return B * np.sqrt(snr / np.sum(B * B))


def sample_class(rng, n, shape, mean):
    return rng.standard_normal((n,) + tuple(shape)) + mean


def to_device(arr, device):
    if device == "cuda":
        import torch

        return torch.as_tensor(np.ascontiguousarray(arr), dtype=torch.float32, device="cuda")
    return arr


def focus0_errors(pred0, pred1):
    """Type-I (class-0 called 1), Type-II (class-1 called 0), and accuracy."""
    type1 = float(np.mean(pred0 == 1))
    type2 = float(np.mean(pred1 == 0))
    acc = float((np.sum(pred0 == 0) + np.sum(pred1 == 1)) / (len(pred0) + len(pred1)))
    return type1, type2, acc


def run_rep(seed, args, device):
    rng = np.random.default_rng(seed)
    B = low_rank_signal(rng, args.shape, args.rank, args.snr)

    X0_tr = to_device(sample_class(rng, args.n_train, args.shape, 0.0), device)
    X1_tr = to_device(sample_class(rng, args.n_train, args.shape, B), device)
    X0_cal = to_device(sample_class(rng, args.n_calib, args.shape, 0.0), device)
    X0_te = to_device(sample_class(rng, args.n_test, args.shape, 0.0), device)
    X1_te = to_device(sample_class(rng, args.n_test, args.shape, B), device)

    model = TensorLDA(rank=tuple(args.rank)).fit(X0_tr, X1_tr)
    calib_scores = model.decision_function(X0_cal)

    results = {"standard": focus0_errors(model.predict(X0_te), model.predict(X1_te))}
    for alpha, delta in AB_SETS:
        thr = np_threshold(calib_scores, alpha=alpha, delta=delta, focus_class=0)
        results[(alpha, delta)] = focus0_errors(
            model.predict(X0_te, threshold=thr), model.predict(X1_te, threshold=thr)
        )
    return results


def resolve_device(choice):
    if choice in ("cuda", "auto"):
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
        if choice == "cuda":
            print("[warn] CUDA requested but unavailable; falling back to CPU.")
    return "cpu"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reps", type=int, default=100)
    parser.add_argument("--snr", type=float, default=4.0)
    parser.add_argument("--shape", nargs="+", type=int, default=[5, 10, 10])
    parser.add_argument("--rank", nargs="+", type=int, default=[2, 3, 3])
    parser.add_argument("--n-train", type=int, default=150, help="per class")
    parser.add_argument("--n-calib", type=int, default=200, help="focus class only")
    parser.add_argument("--n-test", type=int, default=1000, help="per class")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    print("T-LDA / T-LDA-NP violation-rate study")
    print(
        f"device={device}  reps={args.reps}  shape={tuple(args.shape)}  "
        f"rank={tuple(args.rank)}  snr={args.snr}"
    )
    print(
        f"n_train={args.n_train}/class  n_calib={args.n_calib}  "
        f"n_test={args.n_test}/class  focus_class=0\n"
    )

    keys = ["standard"] + AB_SETS
    rows = {k: [] for k in keys}
    for rep in range(args.reps):
        res = run_rep(args.seed + rep, args, device)
        for k in keys:
            rows[k].append(res[k])
        if (rep + 1) % 20 == 0:
            print(f"  ... {rep + 1}/{args.reps} reps done")
    arr = {k: np.array(rows[k]) for k in keys}  # each (reps, 3): type1, type2, acc

    header = f"{'method':<16}{'meanTypeI':>11}{'meanTypeII':>12}{'meanAcc':>10}{'violation':>11}"
    for alpha, delta in AB_SETS:
        std, npv = arr["standard"], arr[(alpha, delta)]
        oracle_t2 = norm.cdf(
            np.sqrt(args.snr) * norm.ppf(1 - alpha), loc=args.snr, scale=np.sqrt(args.snr)
        )
        print(f"(alpha={alpha:.2f}, delta={delta:.2f})")
        print(header)
        for label, a in [("T-LDA (plug-in)", std), ("T-LDA-NP", npv)]:
            viol = float(np.mean(a[:, 0] > alpha))
            print(
                f"{label:<16}{a[:,0].mean():>11.3f}{a[:,1].mean():>12.3f}"
                f"{a[:,2].mean():>10.3f}{viol:>11.3f}"
            )
        print(
            f"  NP target: violation <= delta={delta:.2f}   |   "
            f"NP-oracle Type-II = {oracle_t2:.3f}\n"
        )


if __name__ == "__main__":
    main()
