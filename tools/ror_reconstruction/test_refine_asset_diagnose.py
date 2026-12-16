"""Verify the error classification, native atlas coordinates and batch score contract."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from refine_asset_diagnose import COLOURS,classify,measure,pack
from refine_asset_gallery import validate,resolve
from refine_asset_movie import cells


class MaskTests(unittest.TestCase):
    def test_changed_units_prefer_their_own_audit(self):
        with tempfile.TemporaryDirectory() as temp:
            home=Path(temp)
            (home/"new"/"unit").mkdir(parents=True)
            (home/"new"/"unit"/"audit.json").write_text("{}")
            with patch("refine_asset_gallery.record",return_value=42) as r:
                self.assertEqual(resolve(home/"new",["unit"],"abc",(None,None,{})),42)
                r.assert_called_once_with(home/"new",["unit"],"abc")

    def test_unchanged_unit_uses_original_manifest_and_checks_hash(self):
        from night_worker import sha
        with tempfile.TemporaryDirectory() as temp:
            home=Path(temp)
            (home/"old"/"unit").mkdir(parents=True)
            audit=home/"old"/"unit"/"audit.json"
            audit.write_text("{}")
            cache=home/"old","abcdef",{"unit":{"audit":sha(audit)}}
            with patch("refine_asset_gallery.record",return_value=({},{},0,0)) as r:
                record,summary,_,_=resolve(home/"new",["unit"],"abc",cache)
                r.assert_called_once_with(home/"old",["unit"],"abcdef")
                self.assertEqual(record,dict(pages="old",manifest="abcdef"))
                self.assertEqual(record,summary)
                audit.write_text("changed")
                with self.assertRaisesRegex(ValueError,"Earlier audit"):
                    resolve(home/"new",["unit"],"abc",cache)

    def test_conflicts_are_also_errors(self):
        a=np.array([[1,1,1,0,0],[1,1,0,0,1]],bool)
        b=np.array([[1,0,0,1,0],[0,0,0,0,1]],bool)
        labels,vals=classify(a,b,np.array([0,2,3,6]))
        np.testing.assert_array_equal(labels,[[1,2,2,3,0],[4,4,0,0,1]])
        self.assertEqual(vals,[2,4,1,2,1])
        self.assertEqual(sum(vals[:3]),np.sum(a|b))
        self.assertEqual(np.count_nonzero(labels==2),vals[1]-vals[3])

    def test_unknown_conflict_count_is_not_accepted(self):
        a=np.ones((1,1),bool)
        for rays in [[],[0,1],[-1],[32]]:
            with self.assertRaisesRegex(ValueError,"ray count"):
                classify(a,~a,np.array(rays))

    def test_phase_atlas_round_trip_with_partial_row(self):
        rows=[]
        for i in range(7):
            tiles=[Image.new("RGB",(2,3),(10+i,20+j,30)) for j in range(3)]
            rows.append((tiles,(4+i,6+i,6+i,9+i),[3,1,1,0,0,15.]))
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"D00.webp"
            view=pack(rows,path)
            self.assertEqual(view["origin"],[2,4])
            with Image.open(path) as image:
                for p in range(len(rows)):
                    panels=list(cells(image,view,p))
                    self.assertEqual(len(panels),3)
                    for i,pic in enumerate(panels):
                        self.assertEqual(pic.getpixel((p+2,p+2)),(10+p,20+i,30))
                        self.assertEqual(pic.getpixel((p+1,p+2)),tuple(COLOURS[0]))

    def test_native_measure_rejects_misaligned_reference(self):
        a=np.zeros((4,4,4),np.uint8)
        a[1,2]=[12,17,20,255]
        a[2,1]=[44,33,22,255]
        b=a.copy()
        b[1,2]=0
        b[2,1,0]+=9
        pair=Image.fromarray(a),Image.fromarray(b)
        with patch("refine_asset_diagnose.Support") as support:
            support.votes.return_value=np.array([5])
            pics,box,row=measure(pair,0,2,support,[.5,0,3.])
            self.assertEqual(row,[1,1,0,1,0,3.])
            self.assertEqual(box,(1,1,3,3))
            self.assertEqual(pics[2].getpixel((1,0)),tuple(COLOURS[4]))
            for expected in [[1.,0,3.],[.5,0,4.]]:
                with self.assertRaisesRegex(ValueError,"projection"):
                    measure(pair,0,2,support,expected)

    def test_score_uses_every_pixel_and_pose(self):
        digest="e"*64
        data=dict(name="a",model=digest,file="v/a/walk.glb",period=2,dilation=2,
                  fields=["common","lost","added","blocked3","blocked6","rgb_mae"],
                  views=[dict(frames=[[100,0,0,0,0,4.],[90,8,2,5,3,6.]]) for _ in range(32)])
        row=["a","v","200","64","95","90","32","5",digest]
        score,_=validate(data,row)
        self.assertEqual(score.shape,(32,2))
        np.testing.assert_allclose(score[:,1],.9)
        data["views"][1]["frames"][1][3]=9
        with self.assertRaisesRegex(ValueError,"Conflict"):
            validate(data,row)
        data["views"][1]["frames"][1][3]=4
        data["views"][5]["frames"][1][2]=0
        with self.assertRaisesRegex(ValueError,"Mismatched"):
            validate(data,row)


if __name__=="__main__":
    unittest.main()