import unittest

import numpy as np

import strata_batch.links as links


def fld(row, key):
    return row.get(key) if isinstance(row, dict) else getattr(row, key, None)


def make_row(name, sha, action, state="registered", variant=None):
    return {"name": name, "model_sha": sha, "action": action, "state": state, "variant": variant}


class CompanionTest(unittest.TestCase):
    ROWS = [
        make_row("arm", "sha1", "swing", variant="exact"),
        make_row("arm", "sha1", "swing", variant="loose"),
        make_row("arm", "sha2", "swing", variant="exact"),
        make_row("arm", "sha1", "reach", variant="exact"),
        make_row("leg", "sha1", "swing", variant="exact"),
    ]

    def test_matching_name_model_action_and_exact_variant(self):
        got = links.companion(make_row("arm", "sha1", "swing", variant="exact"), self.ROWS, "swing")
        self.assertIsNotNone(got)
        self.assertEqual(fld(got, "variant"), "exact")
        self.assertEqual((fld(got, "name"), fld(got, "model_sha"), fld(got, "action")),
                         ("arm", "sha1", "swing"))

    def test_unique_candidate_when_no_exact_variant(self):
        rows = [make_row("arm", "sha1", "swing", variant="loose"),
                make_row("arm", "sha1", "reach", variant="exact")]
        got = links.companion(make_row("arm", "sha1", "swing"), rows, "swing")
        self.assertIsNotNone(got)
        self.assertEqual(fld(got, "variant"), "loose")

    def test_ambiguous_candidates_return_none(self):
        rows = [make_row("arm", "sha1", "swing", variant="loose"),
                make_row("arm", "sha1", "swing", variant="alt")]
        self.assertIsNone(links.companion(make_row("arm", "sha1", "swing"), rows, "swing"))

    def test_missing_and_wrong_rig_return_none(self):
        self.assertIsNone(links.companion(make_row("nope", "sha1", "swing"), self.ROWS, "swing"))
        self.assertIsNone(links.companion(make_row("arm", "zz", "swing"), self.ROWS, "swing"))
        self.assertIsNone(links.companion(make_row("arm", "sha1", "swing"), [], "swing"))

    def test_only_registered_and_align_are_usable(self):
        for state in ("registered", "align"):
            rows = [make_row("arm", "sha1", "swing", state=state, variant="exact"),
                    make_row("arm", "sha1", "swing", state="failed", variant="exact")]
            got = links.companion(make_row("arm", "sha1", "swing"), rows, "swing")
            self.assertIsNotNone(got)
            self.assertEqual(fld(got, "state"), state)


class _Orbit:
    def __init__(self, ax, ay, size):
        self.anchor = (ax - 0.5, ay - 0.5)
        self.canvas_size = size


class _Ref:
    def __init__(self, orbit, pixels):
        self.orbit = orbit
        self.pixels = pixels

    def masks(self, k):
        arr = np.zeros((32, self.orbit.canvas_size, self.orbit.canvas_size), dtype=np.uint8)
        for phase in range(32):
            for r, c in self.pixels:
                arr[phase, r, c] = 255
        return arr


class AlignedMasksTest(unittest.TestCase):
    def test_alignment_shared_frame_direction_and_phases(self):
        a = _Ref(_Orbit(16, 16, 32), [(16, 16), (16, 20)])
        b = _Ref(_Orbit(31, 31, 64), [(31, 31), (31, 27)])
        out_a, out_b = links.aligned_masks(a, 0, b, 1)
        self.assertEqual(out_a.dtype, np.bool_)
        self.assertEqual(out_b.dtype, np.bool_)
        self.assertEqual(out_a.shape, out_b.shape)
        self.assertEqual(out_a.shape[0], 32)
        pa = np.argwhere(out_a[0])
        pb = np.argwhere(out_b[0])
        shared = set(map(tuple, pa.tolist())) & set(map(tuple, pb.tolist()))
        self.assertEqual(len(shared), 1)
        hy, hx = shared.pop()
        da = [(y - hy, x - hx) for y, x in map(tuple, pa.tolist()) if (y, x) != (hy, hx)]
        db = [(y - hy, x - hx) for y, x in map(tuple, pb.tolist()) if (y, x) != (hy, hx)]
        self.assertEqual(len(da), 1)
        self.assertEqual(len(db), 1)
        self.assertEqual(da[0][1], -db[0][1])
        self.assertLessEqual(abs(da[0][0]), 1)
        self.assertEqual(abs(da[0][1]), abs(db[0][1]))
        self.assertTrue(np.all(out_a == out_a[0][None]))
        self.assertTrue(np.all(out_b == out_b[0][None]))


if __name__ == "__main__":
    unittest.main()
