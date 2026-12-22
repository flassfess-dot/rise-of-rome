"""Strata gate assessment for ROR reconstruction replay scoring.

Pure standard-library module with no I/O and no side effects. The single
public entry point is :func:`assess`, which validates an independent GLB
replay score matrix of shape ``[32][phases]`` and reports whether the
reconstruction is accepted by the strata gate.

Rules enforced here:

* ``matrix`` must be a list/tuple of exactly 32 rows (directions), each a
  list/tuple of exactly ``phases`` scores. Every score must be a finite,
  non-bool ``int``/``float`` in ``[0, 1]``.
* ``phases`` must be a positive ``int`` (bool rejected).
* ``checks`` must be a dict containing the required keys
  ``source``, ``export``, ``replay``, ``topology``, ``contacts``,
  ``timing``, ``rig``; each required value must be a literal ``bool``.
  Extra keys are allowed and ignored.
* ``threshold`` must be a finite ``int``/``float`` in ``[0.95, 1.0]``;
  weaker thresholds are rejected.

All sums use :func:`math.fsum` so that means stay stable exactly at the
0.95 threshold. Invalid arguments raise ``ValueError``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

__all__ = ["assess", "REQUIRED_CHECKS", "DIRECTIONS"]

DIRECTIONS = 32

REQUIRED_CHECKS: Tuple[str, ...] = (
    "source",
    "export",
    "replay",
    "topology",
    "contacts",
    "timing",
    "rig",
)

MIN_THRESHOLD = 0.95
MAX_THRESHOLD = 1.0


def _is_score(value: Any) -> bool:
    """Return True only for finite non-bool int/float values in [0, 1]."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if not math.isfinite(value):
        return False
    return 0.0 <= value <= 1.0


def assess(
    matrix: Sequence[Sequence[float]],
    phases: int,
    checks: Dict[str, Any],
    threshold: float = MIN_THRESHOLD,
) -> Dict[str, Any]:
    """Assess the replay matrix against the strata gate.

    Returns a JSON-serializable dict with keys ``accepted``, ``mean``,
    ``minimum``, ``worst``, ``below_views``, ``below_frames``, ``failed``
    and ``views``. Raises ``ValueError`` for invalid arguments.
    """
    if isinstance(phases, bool) or not isinstance(phases, int) or phases <= 0:
        raise ValueError("phases must be a positive int")

    if not isinstance(matrix, (list, tuple)) or len(matrix) != DIRECTIONS:
        raise ValueError(f"matrix must be a list/tuple of {DIRECTIONS} rows")

    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or not (MIN_THRESHOLD <= threshold <= MAX_THRESHOLD)
    ):
        raise ValueError(
            "threshold must be a finite number in [0.95, 1.0]"
        )

    if not isinstance(checks, dict):
        raise ValueError("checks must be a dict")

    failed: List[str] = []
    for name in REQUIRED_CHECKS:
        if name not in checks:
            raise ValueError(f"missing required check: {name!r}")
        value = checks[name]
        if not isinstance(value, bool):
            raise ValueError(f"check {name!r} must be a literal boolean")
        if not value:
            failed.append(name)
    failed.sort()

    rows: List[List[float]] = []
    for index, row in enumerate(matrix):
        if not isinstance(row, (list, tuple)) or len(row) != phases:
            raise ValueError(
                f"row {index} must be a list/tuple of length {phases}"
            )
        float_row: List[float] = []
        for position, value in enumerate(row):
            if not _is_score(value):
                raise ValueError(
                    f"score at [{index}][{position}] must be a finite "
                    "non-bool int/float in [0, 1]"
                )
            float_row.append(float(value))
        rows.append(float_row)

    views: List[float] = []
    below_views = 0
    below_frames = 0
    minimum = math.inf
    worst: List[int] = [0, 0]
    flat: List[float] = []
    for index, row in enumerate(rows):
        view = math.fsum(row) / phases
        views.append(view)
        if view < threshold:
            below_views += 1
        flat.extend(row)
        for position, score in enumerate(row):
            if score < threshold:
                below_frames += 1
            if score < minimum:
                minimum = score
                worst = [index, position]

    mean = math.fsum(flat) / (DIRECTIONS * phases)
    accepted = not failed and mean >= threshold

    return {
        "accepted": bool(accepted),
        "mean": float(mean),
        "minimum": float(minimum),
        "worst": worst,
        "below_views": below_views,
        "below_frames": below_frames,
        "failed": failed,
        "views": views,
    }
