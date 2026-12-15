"""Queue constraints and pinned selection for high-resolution model passes."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from refine_suite import precise_flags,refresh_gallery,worker_command


class PrecisionQueueTests(unittest.TestCase):
    def make_source(self,root,period=30,vertices=100,rest=0):
        folder=Path(root)/"experiments"/"origin"/"gazelle"
        folder.mkdir(parents=True,exist_ok=True)
        record=dict(registration=dict(period=period),hashes={"walk.glb":"1"*64},
                    topology=dict(rest_crossing_pairs=rest))
        (folder/"report.json").write_text(json.dumps(record))
        (folder/"geometry.json").write_text(json.dumps(dict(crossing_pairs=[0]*4*period)))
        np.savez(folder/"surface.npz",v=np.zeros((vertices,3)),f=np.zeros((2*vertices-4,3),int))
        return folder

    def test_require_dense_clean_input(self):
        with TemporaryDirectory() as root:
            folder=self.make_source(root)
            with self.assertRaises(ValueError):precise_flags(folder)
            for audit in [dict(substeps=8,total=0),dict(substeps=16,total=1)]:
                with patch("refine_dense.result",return_value=audit):
                    with self.assertRaises(ValueError):precise_flags(folder)
            with patch("refine_dense.result",return_value=dict(substeps=16,total=0)):
                for kwargs in [dict(period=60),dict(vertices=15000),dict(rest=1)]:
                    with self.assertRaises(ValueError):precise_flags(self.make_source(root,**kwargs))
                for marker in ["basket.json","drums.json","feature.json","correction.npz","axle.json"]:
                    folder=self.make_source(root)
                    (folder/marker).touch()
                    with self.assertRaises(ValueError):precise_flags(folder)
                    (folder/marker).unlink()

    def test_one_worker_defers_verification_to_the_supervisor(self):
        with TemporaryDirectory() as root,patch("refine_dense.result",return_value=dict(substeps=16,total=0)):
            self.make_source(root,period=45)
            with patch("refine_suite.ROOT",Path(root)):
                args=worker_command(Path(root),"new","gazelle",1060,"origin",dense=True,precise=True)
                self.assertEqual(Path(args[2]).name,"refine_deform.py")
                self.assertEqual(args[-1],"origin/gazelle")
                self.assertEqual(args[args.index("--steps")+1],"1060")
                self.assertEqual(args[args.index("--knots")+1],"24")
                self.assertIn("--strict",args)
                self.assertIn("--queue",args)
                self.assertNotIn("--second",args)
                for rest in [dict(dense=False),dict(dense=True,folds=True),dict(dense=True,crease=True)]:
                    with self.assertRaises(ValueError):
                        worker_command(Path(root),"new","gazelle",1060,"origin",precise=True,**rest)

    def test_preserve_gallery_baseline(self):
        with TemporaryDirectory() as root:
            current=dict(versions=["a"],candidates=["b"],baseline="pinned")
            (Path(root)/"review.json").write_text(json.dumps(current))
            with patch("refine_review.build") as build:
                refresh_gallery(Path(root)/"queue")
                build.assert_called_once_with(["a"],["b","queue"],batch="queue",baseline="pinned")


if __name__=="__main__":
    unittest.main()