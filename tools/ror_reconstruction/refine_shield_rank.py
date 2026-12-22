"""Rank shield reconstruction candidates by aggregated per-view IoU.

Pixel counts (tp, fp, fn) of shape (C, 32, F) are summed across frames per
view, views with zero reference area are ignored, and each candidate is
scored by the equal-weight mean per-view IoU over active views. Leave-one-
view-out winners are reported alongside the overall winner.
"""

import numpy as np

N_VIEWS = 32


def _as_counts(name, arr):
    """Validate one count array and return it as float64."""
    try:
        a = np.asarray(arr, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if a.ndim != 3 or a.shape[0] < 1 or a.shape[1] != N_VIEWS or a.shape[2] < 1:
        raise ValueError(
            f"{name} must have shape (C, {N_VIEWS}, F) with C >= 1 and F >= 1"
        )
    if not bool(np.all(np.isfinite(a))) or bool(np.any(a < 0)):
        raise ValueError(f"{name} counts must be nonnegative and finite")
    return a


def rank_masks(tp, fp, fn):
    """Rank candidates by mean per-view IoU over views with reference area.

    Returns a dict with keys ``winner`` (int index of the first maximal
    mean), ``scores`` (list of C floats), ``per_view`` (list of C lists of
    32 floats), and ``leave_one_out`` (list of 32 winner indices computed
    while excluding each view; falls back to the overall winner when no
    active view remains).
    """
    tp = _as_counts("tp", tp)
    fp = _as_counts("fp", fp)
    fn = _as_counts("fn", fn)
    if tp.shape != fp.shape or tp.shape != fn.shape:
        raise ValueError("tp, fp and fn must share the same shape")

    ref = tp + fn
    if not bool(np.all(ref == ref[0])):
        raise ValueError("reference area tp+fn must be identical across candidates")

    active = ref[0].sum(axis=1) > 0.0
    if not bool(active.any()):
        raise ValueError("no reference area available in any view")

    tp_v = tp.sum(axis=2)
    fp_v = fp.sum(axis=2)
    fn_v = fn.sum(axis=2)
    denom = tp_v + fp_v + fn_v
    if not bool(np.all(np.isfinite(denom))):
        raise ValueError("pixel count sums must be finite")

    safe = np.where(active, denom, 1.0)
    iou = np.where(active, tp_v / safe, 0.0)

    scores = iou[:, active].mean(axis=1)
    winner = int(np.argmax(scores))

    leave_one_out = []
    for v in range(N_VIEWS):
        keep = active.copy()
        keep[v] = False
        if not bool(keep.any()):
            leave_one_out.append(winner)
        else:
            leave_one_out.append(int(np.argmax(iou[:, keep].mean(axis=1))))

    return {
        "winner": winner,
        "scores": [float(s) for s in scores],
        "per_view": [[float(x) for x in row] for row in iou],
        "leave_one_out": leave_one_out,
    }
