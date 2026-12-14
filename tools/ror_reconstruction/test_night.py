"""Fast checks for the Windows queue. No game installation, weights or GPU required."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import unittest
from unittest.mock import Mock, call, patch

from night_batch import COMPATIBLE_REPORTS, cached, execute, lock, read_stage, select
from night_source import Unit
from night_worker import PRODUCTS, encode, save, sha


class NightQueue(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.units = {name: Unit(name, family, self.root/"SLP"/(name+".SLP"), 30, 25.)
                      for name, family in (("lion", "pilots"), ("gazelle", "animals"), ("axeman", "foot"))}

    def test_select(self):
        self.assertEqual([u.name for u in select(self.units, None, None, None)], ["axeman", "gazelle"])
        self.assertEqual(select(self.units, ["animals"], ["gazelle"], 1), [self.units["gazelle"]])
        self.assertEqual(select(self.units, None, ["lion"], None), [self.units["lion"]])
        with self.assertRaises(ValueError):
            select(self.units, None, ["unlisted"], None)

    def test_exclusive(self):
        with lock(self.root):
            self.assertIsNone(lock(self.root))
        with lock(self.root) as lease:
            self.assertIsNotNone(lease)

    def test_resume(self):
        folder = self.root
        for name in PRODUCTS:
            (folder/name).write_bytes(b"fixture")
        job = dict(code="a", source="v1", threads=2, samples=4)
        save(folder/"report.json", dict(**job, hashes={f: sha(folder/f) for f in PRODUCTS}))
        self.assertTrue(cached(folder, dict(job, threads=1)))
        for key in ("code", "source", "samples"):
            self.assertFalse(cached(folder, dict(job, **{key: "changed"})))
        (folder/"comparison.mp4").write_bytes(b"short")
        self.assertFalse(cached(folder, job))

    def test_progress_lock_and_recovery(self):
        path = self.root/"progress.json"
        with patch.object(Path, "read_bytes", side_effect=PermissionError()):
            self.assertEqual(read_stage(path, "previous"), "previous")
        old_replace = Path.replace
        with patch.object(Path, "replace", side_effect=[PermissionError(), None]) as replace:
            save(path, {"stage": "next"})
            self.assertEqual(replace.call_count, 2)
        old_replace(path.with_suffix(".tmp"), path)
        self.assertEqual(read_stage(path, "previous"), "next")

    def test_nvenc_fallback(self):
        movie = Mock(side_effect=[BrokenPipeError(), 702])
        with patch("builtins.print"):
            self.assertEqual(encode(movie, True, "rig"), (702, "libx264"))
        self.assertEqual(movie.call_args_list, [call("rig", nvenc=True), call("rig")])

    def test_cpu_cache_survives_nvenc(self):
        new, old = next(iter(COMPATIBLE_REPORTS.items()))
        for name in PRODUCTS:
            (self.root/name).write_bytes(b"fixture")
        job = dict(code=old, source="v1", threads=2, samples=4)
        save(self.root/"report.json", dict(**job, hashes={f: sha(self.root/f) for f in PRODUCTS}))
        requested = dict(job, code=new, nvenc=True)
        self.assertTrue(cached(self.root, requested))
        self.assertFalse(cached(self.root, dict(requested, code="new-algorithm")))
        self.assertFalse(cached(self.root, dict(requested, samples=16)))
        (self.root/"walk.glb").write_bytes(b"broken")
        self.assertFalse(cached(self.root, requested))

    def test_unavailable_source(self):
        args = SimpleNamespace(threads=1, force=False, samples=4)
        with patch("night_batch.preflight"), patch("builtins.print"):
            status = execute(args, select(self.units, None, None, None), self.root)
        self.assertEqual(status, 1)
        self.assertEqual(json.loads((self.root/"status.json").read_bytes())["errors"], 2)

    def test_continue_after_failure(self):
        folder = self.root
        args = SimpleNamespace(threads=1, force=False, samples=4)
        for u in self.units.values():
            for p in (u.sheet, *u.palettes):
                p.parent.mkdir(exist_ok=True)
                p.write_bytes(b"fixture")
        failed = SimpleNamespace(returncode=1, poll=lambda: 1)
        with patch("night_batch.preflight"), patch("builtins.print"), \
                patch("night_batch.subprocess.Popen", return_value=failed) as popen:
            self.assertEqual(execute(args, select(self.units, None, None, None), folder), 1)
            self.assertEqual(popen.call_count, 2)
        self.assertEqual(json.loads((folder/"status.json").read_bytes())["errors"], 2)
        html = (folder/"index.html").read_text(encoding="utf-8")
        self.assertTrue("gazelle" in html and "axeman" in html and "run.log" in html)


if __name__ == "__main__":
    unittest.main()