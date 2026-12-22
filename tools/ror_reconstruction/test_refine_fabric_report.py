"""Unit tests for refine_fabric_report.record without games, CUDA or ffmpeg."""
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent))
import refine_fabric_report as report

CODE = "unittest_model"


def build():
    paths = [f"/v{i}" for i in range(3)]
    art = dict(name=CODE, source="glb-a", selection="tinted", total=12,
               before={"jumps": .5, "still": 3}, after={"jumps": .1, "still": 1})
    mesh = dict(name=CODE, source="glb-a", selection="tinted", detail="sha-detail.json",
                file="model.glb", files={"model.glb": "glb-b"})
    film = dict(reference="glb-a", model="sha-model.json", stream={"duration": 2},
                chapters=[{"poster": "p.jpg"}], files={"compare.mp4": "vid"})
    source = dict(name="Ткань", count=12, source="glb-a")
    docs = {Path(p + "/" + CODE): m for p, m in zip(paths, (art, mesh, film))}
    return paths, docs, art, mesh, film, source


class RecordTest(unittest.TestCase):
    def setUp(self):
        paths, docs, self.art, self.mesh, self.film, self.source = build()
        self.paths = paths
        patches = (("output_folder", lambda v, n: Path(v + "/" + n)),
                   ("checked", lambda d, name: docs[d]),
                   ("sha", lambda p: "sha-" + p.name),
                   ("SUPPORTED", set()))
        for name, value in patches:
            patcher = mock.patch.object(report, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def do_record(self):
        return report.record(CODE, self.source, self.paths, "/prev")

    def reject(self, text):
        with self.assertRaisesRegex(ValueError, text):
            self.do_record()

    def test_correct_model(self):
        entry, meshes, films = self.do_record()
        self.assertTrue(entry["changed"])
        self.assertEqual(entry["status"], "Текстура")
        self.assertEqual(entry["version"], "v1")
        self.assertEqual(entry["duration"], 2.0)
        self.assertEqual(entry["sha"], "glb-b")
        self.assertEqual(meshes, {"model.glb": "glb-b"})
        self.assertEqual(films, {"compare.mp4": "vid"})

    def test_substituted_glb(self):
        self.film["reference"] = "glb-x"
        self.reject("Different GLB")

    def test_video_hash_mismatch(self):
        self.film["model"] = "sha-other.json"
        self.reject("Unmatched provenance")

    def test_worse_jumps(self):
        self.art["after"]["jumps"] = .7
        self.reject("Temporal regression")

    def test_wrong_duration(self):
        self.film["stream"]["duration"] = 3
        self.reject("Wrong chapter timing")


if __name__ == "__main__":
    unittest.main()
