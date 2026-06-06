# CLAUDE.md — `tensor-lda-np`

## What this repo is

A small, single-purpose Python package distributing the **Tensor LDA**
classifier ("T-LDA") and its Neyman-Pearson variant ("T-LDA-NP") from a
stats methodology paper currently under peer review.

This is a **library**, not a research project. Optimize for:
- Clean public API (sklearn-style: `fit` / `predict` / `decision_function`).
- Minimal dependencies (`numpy`, `torch`, `tensorly`, `scipy`).
- Single-page README with one runnable example.
- No ceremony — no CI, no extensive tests, no docs site, no PyPI (for v0.1.0).

## Public API

Only two names are exposed:

```python
from tensor_lda_np import TensorLDA, np_threshold
```

- `TensorLDA(rank).fit(X0, X1).predict(X, threshold=...)` — the classifier.
- `np_threshold(scores, alpha, delta, focus_class)` — umbrella-algorithm
  helper that calibrates a class-conditional decision threshold for
  Neyman-Pearson use.

Anything not on that list does not exist as far as outside users are
concerned. Internals go in `_private` modules or leading-underscore
names.

## Scope rules

**In scope:** the T-LDA math and the NP threshold helper.

**Out of scope** (refuse to add unless the user explicitly asks):
- Persistence-image preprocessing (lives in the research repo, uses GUDHI).
- Other models (CNN, MLP, TensorGCN — baselines, not the contribution).
- Dataset loaders, experiment runners, postprocess scripts, SLURM, drift guards.
- CI / type checkers / pre-commit hooks / Sphinx docs / ReadTheDocs.
- Heavy testing — one smoke test is the bar.

If a request would expand scope, push back and remind the user that the
research repo at `D:\github_working_directory\Tensor-NP-Classification`
is the right home for that work.

## Style

- sklearn-style class API (`fit` returns `self`, fitted attrs end in `_`).
- Numpy-style docstrings on all public functions/classes.
- No global side effects at import time. The source uses
  `tl.set_backend('pytorch')` at module top — set it inside methods
  that need it, or document the requirement in the README.
- Prefer explicit over magic. No clever metaclass / decorator tricks.
- Default to NO comments in code. Add one only when the WHY is non-obvious.
- The math from `_reference/tensorlda_source.py` is correct as-is.
  Wrap it; don't rewrite it.

## Attribution rule (load-bearing)

The Neyman-Pearson umbrella algorithm is **not** a contribution of this
package — it is from Tong, Feng & Li (2018). This package includes a
small reimplementation for installation convenience (so users do not
need R / `rpy2`). Every place that exposes umbrella functionality must
cite the original:

- README has a paragraph in an "Attribution" section.
- `np_threshold.py` module docstring cites the paper.
- `np_threshold` function docstring cites the paper.

The novel contribution of this package is the **T-LDA classifier**.
Frame all docs and examples around that.

## Paper status — manuscript under review

The associated methodology paper has not yet been accepted (as of
2026-05). Consequences:

- The repo can be public (a reviewer explicitly asked for code), but
  **do not announce or link it from external sites** (no tweet, no blog,
  no website link) until the user gives the OK.
- README's "Citation" section should say *"manuscript under review;
  citation forthcoming"* — do not invent a bibtex entry.
- Do not `git push` to the GitHub remote without checking with the user
  first.

## Source lineage

The math in this package is lifted from the canonical research
implementation at:

```
D:\github_working_directory\Tensor-NP-Classification\models_common\tensorlda.py
```

A verbatim copy lives at `_reference/tensorlda_source.py` for the
initial scaffolding pass and is gitignored. Once `src/tensor_lda_np/`
is in place, `_reference/` can be removed.

The research repo also contains the paper experiments. Both READMEs
should cross-link.
