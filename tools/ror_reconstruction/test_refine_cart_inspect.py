"""A part viewer should always use the illustrated material and the same two releases."""
import unittest
from unittest.mock import patch,Mock
from pathlib import Path
from tempfile import TemporaryDirectory
import json

from refine_cart_inspect import page
from refine_cart_gallery import render_stills,UNITS
import numpy as np


class PaintedReviewTests(unittest.TestCase):
    def setUp(self):
        directory=TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root=Path(directory.name)
        self.movie=dict(compare="before",sources={})
        for name in UNITS:
            folder=self.root/name
            folder.mkdir()
            self.movie["sources"][name]=["before-"+name,"after-"+name]
            self.write(folder/"verified.json",dict(baseline="before",painted="after-"+name,
                       parts=dict(output="unpainted"),views=[1,2],files={"compare.mp4":"film"}))
            self.write(folder/"compare.json",dict(sources=["before-"+name,"geometry","after-"+name],
                                                 views=[1,2],sha256="film"))
            self.write(folder/"colour.json",dict(files={"assembly.glb":"after-"+name},
                                                source="unpainted",geometry="geometry"))
            self.write(folder/"stills.json",{})
        stub=patch("refine_cart_inspect.view_record",return_value=dict(name="model"))
        self.addCleanup(stub.stop)
        stub.start()

    @staticmethod
    def write(path,data):
        path.write_text(json.dumps(data),encoding="utf-8")

    def test_links_and_captured_movies(self):
        entries=page(self.root,self.movie)
        self.assertEqual(len(entries),7)
        self.assertEqual(len(set(entries)),len(entries))
        text=(self.root/"parts.html").read_text(encoding="utf-8")
        self.assertIn('href="index.html"',text)
        self.assertNotIn("%%",text)

    def test_baseline_must_match(self):
        with self.assertRaises(ValueError):page(self.root,dict(self.movie,compare="different"))

    def test_swapping_painted_models_fails(self):
        self.movie["sources"]["chariot"]=self.movie["sources"]["scythed_chariot"]
        with self.assertRaises(ValueError):page(self.root,self.movie)

    def test_assembly_must_use_the_same_geometry(self):
        self.write(self.root/"chariot"/"colour.json",dict(files={"assembly.glb":"after-chariot"},
                                                        source="unpainted",geometry="new geometry"))
        with self.assertRaises(ValueError):page(self.root,self.movie)

    def test_wrong_atlas_size(self):
        mesh=[None,None,None,None,np.zeros((8,8,3),np.uint8)]
        with patch("refine_cart_gallery.native"),patch("refine_cart_gallery.sha"), \
                patch("refine_cart_gallery.read_mesh",return_value=mesh):
            with self.assertRaisesRegex(ValueError,"atlas size"):
                render_stills(Mock(),self.root,self.root,np.zeros((9,9,3),np.uint8))


if __name__=="__main__":
    unittest.main()