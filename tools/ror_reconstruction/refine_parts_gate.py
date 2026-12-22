"""Gate shield reconstruction candidates; eligibility is for inspection only.

Ranks pixel counts via ``refine_shield_rank.rank_masks`` and reports the
winner, its margin, active-view count, stability and eligibility. No file I/O.
"""

import numpy as np

from refine_shield_rank import rank_masks, N_VIEWS

MIN_MARGIN = 1e-8


def gate_masks(tp, fp, fn, *, threshold=0.5, min_views=8):
    """Return the JSON-friendly gate summary for candidates tp/fp/fn."""
    try:
        thr = float(threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError("threshold must be finite and in [0, 1]") from exc
    if not np.isfinite(thr) or not 0.0 <= thr <= 1.0:
        raise ValueError("threshold must be finite and in [0, 1]")
    if isinstance(min_views, bool) or not isinstance(min_views, int):
        raise ValueError(f"min_views must be an int in [1, {N_VIEWS}]")
    if not 1 <= min_views <= N_VIEWS:
        raise ValueError(f"min_views must be an int in [1, {N_VIEWS}]")

    tp = np.asarray(tp)
    if tp.shape[0] < 2:
        raise ValueError("at least 2 candidates are required")

    ranked = rank_masks(tp, fp, fn)
    scores = ranked["scores"]
    winner = ranked["winner"]
    score = float(scores[winner])
    margin = float(score - max(s for i, s in enumerate(scores) if i != winner))

    ref = tp.astype(np.float64) + np.asarray(fn, dtype=np.float64)
    views = int(np.count_nonzero(ref.sum(axis=2)[0] > 0.0))
    stable = all(w == winner for w in ranked["leave_one_out"])

    return {
        "winner": int(winner),
        "score": score,
        "margin": margin,
        "views": views,
        "stable": bool(stable),
        "eligible": bool(views >= min_views and score >= thr and stable
                         and margin > MIN_MARGIN),
    }
