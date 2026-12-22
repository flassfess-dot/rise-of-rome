"""Independent numpy-only validation of a moving rigid object.

Given a rest configuration ``rest`` of shape ``(N, 3)`` and observed poses of
shape ``(K, N, 3)`` with ``N >= 3`` and ``K >= 2``, :func:`motion_report` fits
an orientation-preserving rigid transform per frame (Kabsch solution, row
vector convention ``pose ~= rest @ R + t``) and reports the position
residuals as a JSON-serializable dict.

No dependencies beyond numpy and no I/O.
"""

import numpy as np

__all__ = ["motion_report"]

# Relative threshold deciding that a point cloud is (numerically) collinear.
# Coplanar non-collinear clouds stay comfortably above it.
_COLLINEAR_REL_TOL = 1e-12


def _as_finite_float_array(values, name):
    """Return ``values`` as a float array, rejecting non-numeric/non-finite data."""
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric: {exc}") from exc
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return array


def _is_collinear(points):
    """True when all points lie on a single line (duplicates count as collinear)."""
    centered = points - points.mean(axis=0)
    singular = np.linalg.svd(centered, compute_uv=False)
    if singular[0] <= 0.0:
        return True
    return bool(singular[1] <= _COLLINEAR_REL_TOL * singular[0])


def _fit_kabsch(source, target):
    """Orientation-preserving rigid fit mapping ``source`` onto ``target``.

    Row-vector convention: ``target ~= source @ rotation + translation``.
    Both inputs are centered, so ``rotation`` is a proper rotation
    (det == +1) and ``translation`` aligns the centroids.
    """
    src_mean = source.mean(axis=0)
    tgt_mean = target.mean(axis=0)
    src_centered = source - src_mean
    tgt_centered = target - tgt_mean

    # Maximizing trace(cross @ R) over orthogonal R: Kabsch with H = tgt^T @ src.
    cross = tgt_centered.T @ src_centered
    u_matrix, _, vh = np.linalg.svd(cross)
    v_matrix = vh.T
    sign = np.sign(np.linalg.det(v_matrix @ u_matrix.T))
    if sign == 0.0:
        sign = 1.0
    correction = np.array([1.0, 1.0, sign])
    rotation = v_matrix @ np.diag(correction) @ u_matrix.T
    translation = tgt_mean - src_mean @ rotation
    return rotation, translation


def motion_report(rest, poses):
    """Validate a moving rigid object against per-frame Kabsch fits.

    Parameters
    ----------
    rest : array-like, shape (N, 3)
        Reference (rest) vertex positions, float.
    poses : array-like, shape (K, N, 3)
        Observed vertex positions, one (N, 3) frame per entry, float.

    Returns
    -------
    dict
        JSON-serializable dict with keys ``max_error`` (largest Euclidean
        position residual), ``rms_error`` (RMS of per-vertex Euclidean
        residuals over all frames), ``worst_frame`` (zero-based index of the
        first frame attaining the maximum) and ``worst_vertex`` (index of the
        worst vertex in that frame).

    Raises
    ------
    ValueError
        For non-finite values, invalid shapes, fewer than 3 points, fewer
        than 2 frames, or collinear ``rest``/any ``poses`` frame. Coplanar
        non-collinear inputs are accepted.
    """
    rest = _as_finite_float_array(rest, "rest")
    poses = _as_finite_float_array(poses, "poses")

    if rest.ndim != 2 or rest.shape[1] != 3:
        raise ValueError(f"rest must have shape (N, 3), got {rest.shape}")
    if rest.shape[0] < 3:
        raise ValueError(f"rest must have at least 3 points, got {rest.shape[0]}")
    if poses.ndim != 3:
        raise ValueError(f"poses must have shape (K, N, 3), got {poses.shape}")
    if poses.shape[1] != rest.shape[0] or poses.shape[2] != 3:
        raise ValueError(
            f"poses must have shape (K, {rest.shape[0]}, 3), got {poses.shape}"
        )
    if poses.shape[0] < 2:
        raise ValueError(f"poses must have at least 2 frames, got {poses.shape[0]}")

    if _is_collinear(rest):
        raise ValueError("rest configuration is collinear")
    for frame_index in range(poses.shape[0]):
        if _is_collinear(poses[frame_index]):
            raise ValueError(f"poses frame {frame_index} is collinear")

    squared_total = 0.0
    squared_count = 0
    max_error = -1.0
    worst_frame = 0
    worst_vertex = 0
    for frame_index in range(poses.shape[0]):
        rotation, translation = _fit_kabsch(rest, poses[frame_index])
        predicted = rest @ rotation + translation
        residual = poses[frame_index] - predicted
        squared = np.sum(residual * residual, axis=1)
        squared_total += float(squared.sum())
        squared_count += residual.shape[0]
        frame_max_index = int(np.argmax(squared))
        frame_max_error = float(squared[frame_max_index])
        if frame_max_error > max_error:
            max_error = frame_max_error
            worst_frame = frame_index
            worst_vertex = frame_max_index

    rms_error = np.sqrt(squared_total / squared_count)
    return {
        "max_error": float(np.sqrt(max_error)),
        "rms_error": float(rms_error),
        "worst_frame": worst_frame,
        "worst_vertex": worst_vertex,
    }
