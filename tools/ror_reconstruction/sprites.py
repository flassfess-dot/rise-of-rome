"""Read indexed main layers of AoE DE 4.0X and 4.1X sprites."""
from pathlib import Path
import struct

import lz4.block
import numpy as np
from PIL import Image

from orbit import Orbit, frame_path


def palette(path: Path) -> np.ndarray:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if lines[:3] != ["JASC-PAL", "0100", "256"]:
        raise ValueError(f"Expected a 256-entry JASC palette in {path}")
    colors = [[*map(int, row.split()[:3]), 255] for row in lines[3:] if row.strip()]
    if len(colors) != 256 or any(len(row) != 4 for row in colors):
        raise ValueError(f"Incomplete palette in {path}")
    return np.array(colors, dtype=np.uint8)


def decode_frame(sheet, header, normal, player, palette_id):
    commands, edges, _, flags, width, height, hx, hy = struct.unpack_from("<4I4i", sheet, header)
    if flags >> 16 != palette_id or width <= 0 or height <= 0 or flags & 7 == 7:
        raise ValueError(f"Unexpected indexed-frame format at byte {header}")
    # In 4.1X the index is preceded by a per-pixel decay value.
    step = 2 if sheet[:4] == b'4.1X' else 1
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    for y in range(height):
        x, right = struct.unpack_from("<HH", sheet, edges + 4 * y)
        if x == 0x8000 or right == 0x8000:
            continue
        row_end = width - right
        pos = struct.unpack_from("<I", sheet, commands + 4 * y)[0]
        while True:
            code = sheet[pos]
            pos += 1
            low, crumb = code & 15, code & 3
            if low == 15:
                break
            if crumb in (0, 1):
                count = code >> 2
                if crumb == 1 and count == 0:
                    count = sheet[pos]
                    pos += 1
            elif low in (2, 3):
                count = ((code & 0xF0) << 4) + sheet[pos]
                pos += 1
            elif low in (6, 7, 10):
                count = code >> 4
                if count == 0:
                    count = sheet[pos]
                    pos += 1
            else:
                raise ValueError(f"Unsupported SLP command {code:#04x} at row {y}")
            if x + count > row_end:
                raise ValueError(f"SLP command overran row {y}")
            if crumb == 1 or low == 3:
                x += count
                continue
            colors = player if low in (6, 10) else normal
            if low in (7, 10):
                rgba[y, x:x + count] = colors[sheet[pos+step-1]]
                pos += step
            else:
                indices = np.frombuffer(sheet, dtype=np.uint8, count=step*count, offset=pos)[step-1::step]
                rgba[y, x:x + count] = colors[indices]
                pos += count*step
            x += count
        if x != row_end:
            raise ValueError(f"Incomplete SLP row {y}")
    return Image.fromarray(rgba), hx, hy


def extract_views(assets: Path, orbit: Orbit, phase: int, output: Path):
    sheet = (assets / orbit.sheet).read_bytes()
    if sheet[:4] == b"4.2P":
        size = struct.unpack_from("<I", sheet, 4)[0]
        sheet = lz4.block.decompress(sheet[8:], uncompressed_size=size)
    if sheet[:4] != b"4.0X":
        raise ValueError("This decoder supports indexed AoE DE 4.0X sheets.")
    frame_count = struct.unpack_from("<H", sheet, 4)[0]
    if frame_count != orbit.directions * orbit.frames_per_direction:
        raise ValueError(f"Sheet has {frame_count} frames. Check directions and frames_per_direction.")
    if not 0 <= phase < orbit.frames_per_direction:
        raise ValueError(f"Phase must be between 0 and {orbit.frames_per_direction - 1}.")
    main = struct.unpack_from("<I", sheet, 16)[0]
    normal, player = palette(assets / orbit.palette), palette(assets / orbit.player_palette)
    output.mkdir()
    for view in range(orbit.directions):
        index = view * orbit.frames_per_direction + phase
        image, hx, hy = decode_frame(sheet, main + 32 * index, normal, player, orbit.palette_id)
        x, y = orbit.anchor[0] - hx, orbit.anchor[1] - hy
        if min(x, y) < 0 or x + image.width > orbit.canvas_size or y + image.height > orbit.canvas_size:
            raise ValueError(f"Frame {index} exceeds the registered canvas. Check the preset.")
        canvas = Image.new("RGBA", (orbit.canvas_size, orbit.canvas_size))
        canvas.paste(image, (x, y))
        canvas.save(frame_path(output, view))
