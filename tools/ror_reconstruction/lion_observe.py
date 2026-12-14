"""Extract the registered Lion Walk sheet and upsample colour on the GPU."""
import argparse
from pathlib import Path
import struct
import zlib

from orbit import Orbit
from priest_observe import observe_sheet

HERE = Path(__file__).resolve().parent


def observe(assets, cycle, weights):
    orbit = Orbit.load(HERE/"presets/lion_walk.json")
    data = zlib.decompress((assets.parent/"Data/empires.dat").read_bytes(), -15)
    key = b"a_all_lion_walkA_<x#>"
    pos = data.index(key, data.index(b"Lion Walk")) + len(key)
    desc = struct.pack("<HHf", orbit.frames_per_direction, orbit.directions, 1.)
    offset = data.index(desc, pos, pos+48)
    dt = round(struct.unpack_from("<f", data, offset+8)[0]*1000, 3)
    if dt != 22:
        raise ValueError(f"Unexpected Lion Walk frame interval {dt} ms")
    observe_sheet(assets, cycle, weights, orbit, dt)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("assets", type=Path)
    cli.add_argument("cycle", type=Path)
    cli.add_argument("--weights", type=Path, default=HERE.parents[1]/".tools/ror_reconstruction/RealESRGAN_x4plus.pth")
    args = cli.parse_args()
    observe(args.assets, args.cycle, args.weights)
