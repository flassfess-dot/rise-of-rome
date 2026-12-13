"""Geometry shared by silhouette carving, texture projection and validation."""
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Orbit:
    sheet: str
    palette: str
    player_palette: str
    palette_id: int
    directions: int
    frames_per_direction: int
    front_index: int
    canvas_size: int
    anchor: tuple[int, int]
    volume_min: tuple[float, float, float]
    volume_max: tuple[float, float, float]
    ground_z: float
    meters_per_pixel: float

    @classmethod
    def load(cls, path: Path):
        data = json.loads(path.read_text(encoding="utf-8"))
        for field in ("anchor", "volume_min", "volume_max"):
            data[field] = tuple(data[field])
        spec = cls(**data)
        if spec.directions < 4 or spec.directions % 2:
            raise ValueError("Camera calibration needs an even number of at least four views.")
        if not 0 <= spec.front_index < spec.directions or spec.frames_per_direction < 1:
            raise ValueError("Invalid front index or animation length.")
        if spec.canvas_size < 2 or len(spec.anchor) != 2 or spec.meters_per_pixel <= 0:
            raise ValueError("Invalid canvas, anchor or scene scale.")
        if len(spec.volume_min) != 3 or len(spec.volume_max) != 3 or any(
            a >= b for a, b in zip(spec.volume_min, spec.volume_max)
        ):
            raise ValueError("The sampling volume must have positive extents on all three axes.")
        return spec

    def basis(self, view: int, elevation: float) -> np.ndarray:
        """Rows project game-space XYZ onto image right, image down and camera depth."""
        az = (view - self.front_index) * (2 * math.pi / self.directions)
        el = math.radians(elevation)
        ca, sa = math.cos(az), math.sin(az)
        ce, se = math.cos(el), math.sin(el)
        return np.array([[ca, sa, 0], [se * sa, -se * ca, -ce], [ce * sa, -ce * ca, se]], np.float32)


def frame_path(folder: Path, index: int) -> Path:
    return folder / f"{index:02}.png"
