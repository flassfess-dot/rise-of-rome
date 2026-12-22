"""Pose prior helpers for skinned animation batches (numpy only, no IO)."""

import numpy as np

VIEWS = 32


def _masks(value, name):
    if not isinstance(value, np.ndarray):
        raise ValueError(f"{name} must be a numpy array")
    if value.ndim != 3 or value.shape[0] != VIEWS:
        raise ValueError(f"{name} must have shape [{VIEWS}, H, W]")
    if value.dtype != np.bool_:
        raise ValueError(f"{name} must hold bool silhouette masks")
    return value


def match_tail(reference, decay):
    """Per-view silhouette IoU: original last death phase vs original remains."""
    ref = _masks(reference, "reference")
    rem = _masks(decay, "decay")
    if ref.shape != rem.shape:
        raise ValueError("reference and decay must share the same canvas")
    inter = np.logical_and(ref, rem).sum(axis=(1, 2))
    union = np.logical_or(ref, rem).sum(axis=(1, 2))
    if int(union.min()) == 0:
        raise ValueError("empty view: silhouette mask has no pixels")
    views = [float(v) for v in inter / union]
    mean = sum(views) / len(views)
    lo = min(views)
    return {"views": views, "minimum": lo, "mean": mean,
            "reusable": bool(mean >= 0.95 and lo >= 0.85)}


def key_phases(signatures, budget=7):
    """Deterministic key frames: ends, peak deviation, then max interpolation error."""
    sig = signatures
    if not isinstance(sig, np.ndarray) or sig.ndim != 2:
        raise ValueError("signatures must be a 2-D numpy array [T, F]")
    if sig.dtype.kind not in "iuf":
        raise ValueError("signatures must be real, non-boolean numbers")
    T, F = sig.shape
    if T < 1 or F < 1:
        raise ValueError("signatures need at least one frame and one feature")
    if not np.all(np.isfinite(sig)):
        raise ValueError("signatures must be finite")
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 3:
        raise ValueError("budget must be an integer >= 3")
    if T <= budget:
        return list(range(T))
    sel = sorted({0, T - 1, int(np.argmax(np.linalg.norm(sig - sig[0], axis=1)))})
    while len(sel) < min(T, budget):
        arr = np.asarray(sel)
        cand = np.setdiff1d(np.arange(T), arr)
        pos = np.searchsorted(arr, cand, side="left") - 1
        alpha = (cand - arr[pos]) / (arr[pos + 1] - arr[pos])
        interp = sig[arr[pos]] + alpha[:, None] * (sig[arr[pos + 1]] - sig[arr[pos]])
        err = np.linalg.norm(sig[cand] - interp, axis=1)
        sel = sorted(set(sel) | {int(cand[int(np.argmax(err))])})
    return [int(i) for i in sel]
