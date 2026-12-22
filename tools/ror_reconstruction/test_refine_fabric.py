import unittest

import numpy as np
import torch

from refine_texture_detail import DetailLinks,quality,acceptable,evidence,blur
from refine_fabric_publish import detached,signature,separate,slots
from refine_fabric_review import window,FULL


class FabricTests(unittest.TestCase):
    def test_links_do_not_cross_holes_directions_or_canvas_border(self):
        tracks=DetailLinks()
        masks=torch.tensor([[[[1,1,0],[1,0,1]],[[1,0,1],[0,0,1]]],
                            [[[1,0,0],[1,0,1]],[[1,1,1],[0,0,1]]],
                            [[[1,1,1],[0,0,0]],[[1,0,0],[1,1,1]]]],dtype=torch.bool)
        indices=torch.full(masks.shape,-1,dtype=torch.long)
        indices[masks]=torch.arange(int(masks.sum()))
        for valid in masks:tracks.append(valid,int(valid.sum()))
        result=tracks.close()
        for i,(t,d,y,x) in enumerate(torch.nonzero(masks).tolist()):
            want=[int(indices[(t+1)%3,d,y,x]),int(indices[t,d,y,x+1]) if x<2 else -1,
                  int(indices[t,d,y+1,x]) if y<1 else -1]
            self.assertEqual(result[i].tolist(),want)

    def test_contour_contrast_comes_from_the_reference(self):
        tex=torch.tensor([[[0.]*3,[90.]*3],[[0.]*3,[90.]*3]])
        rays=torch.tensor([[0.,0.,0.,0.,0.],[1.,0.,90.,90.,90.],[0.,1.,0.,0.,0.],[1.,1.,90.,90.,90.]])
        links=torch.tensor([[2,1,2],[3,-1,3],[0,3,-1],[1,-1,-1]],dtype=torch.int32)
        record=quality(tex,rays,links,chunk=2)
        self.assertAlmostEqual(record["contrast"],1.,places=5)
        self.assertEqual(record["jumps"],0.)
        flat=quality(torch.full_like(tex,45.),rays,links)
        self.assertEqual(flat["contrast"],0.)
        noisy=tex.clone()
        noisy[1]+=27.
        result=quality(noisy,rays,links)
        self.assertEqual(result["jumps"],1.)
        self.assertAlmostEqual(result["still"],27.)
        self.assertAlmostEqual(result["contrast"],1.,places=5)
        e,d=evidence(2,rays,links)
        self.assertTrue(((0<=e)&(e<=1)&(d>0)).all())

    def test_rejects_lost_detail_and_more_flicker(self):
        base=dict(contrast=.4,edge_mae=24.,mae=18.,jumps=.21,still=8.,noise=7.,motion=14.)
        good=dict(base,jumps=.06,still=4.,noise=5.,motion=11.,mae=19.)
        self.assertTrue(acceptable(base,good))
        for key,value in dict(contrast=.35,edge_mae=25.,mae=20.,jumps=.20,
                              still=7.6,noise=7.2,motion=15.).items():
            self.assertFalse(acceptable(base,dict(good,**{key:value})))
        self.assertFalse(acceptable(base,dict(good,contrast=.55)))

    def test_margin_stays_bright(self):
        tex=torch.zeros(11,11,3)
        tex[3:8,3:8]=torch.tensor([124.,74.,22.])
        self.assertTrue(torch.allclose(blur(tex,1.25)[3:8,3:8],tex[3:8,3:8],atol=.001))

    def test_disassembly_respects_contact_shadows(self):
        before=np.full((17,17,3),150,np.uint8)
        shade=before.copy()
        shade[8,8]=45
        new=before+10
        result=detached(before,shade,new)
        self.assertTrue(np.all(result[5:12,5:12]==150))
        self.assertTrue(np.all(result[:4]==160))
        data=np.vstack((np.hstack((before,shade)),np.hstack((new,before))))
        parts=separate(data,("horse","chariot","driver"))
        np.testing.assert_array_equal(parts["chariot"],shade)
        np.testing.assert_array_equal(parts["driver"],new)

    def test_signature_covers_every_other_stream(self):
        tree=dict(buffers=[dict(byteLength=8)],bufferViews=[dict(byteLength=4),
                  dict(byteOffset=4,byteLength=4)],accessors=[dict(bufferView=1)],
                  images=[dict(bufferView=0,mimeType="image/png")],textures=[dict(source=0)],
                  materials=[dict(name="horse.skin",pbrMetallicRoughness=dict(baseColorTexture=dict(index=0)))])
        self.assertEqual(slots(tree,True),{"horse":0})
        ref=signature(tree,b"BBBB0000",[0])
        self.assertEqual(ref,signature(tree,b"YYYY0000",[0]))
        self.assertNotEqual(ref,signature(tree,b"BBBB0001",[0]))
        tree["accessors"].append(dict(bufferView=0))
        with self.assertRaises(ValueError):slots(tree,True)

    def test_movie_keeps_all_keys_and_shares_cameras(self):
        for size in (30,40,45,60):
            self.assertTrue(np.all(np.diff(np.arange(size+1)*FULL//size)>0))
        a=np.array([[[12.,17.,1.],[40.,49.,1.]]])
        x,y,w,h=window("bowman",(a,a+6),False)
        self.assertTrue(x<12 and y<17 and x+w>46 and y+h>55)


    def test_select_quieter_variant_only_if_edges_hold(self):
        from refine_fabric_choices import revisit
        from refine_fabric_riders import improved
        before=dict(contrast=.4,edge_mae=24.,mae=18.,jumps=.21,still=8.,noise=7.,motion=14.)
        first=dict(before,jumps=.1,still=5.,noise=5.,motion=11.,mae=19.)
        review=dict(before=before,after=first,protected=False)
        self.assertTrue(revisit(review))
        self.assertFalse(revisit(dict(review,protected=True)))
        trial=dict(first,still=4.,jumps=.07,noise=4.2,motion=10.5,edge_mae=23.8)
        self.assertTrue(improved(review,trial))
        self.assertFalse(improved(review,dict(trial,contrast=.39)))
        self.assertFalse(improved(review,dict(trial,edge_mae=24.1)))

    def test_full_sheet_export_and_numeric_csv_use_same_values(self):
        import csv
        import tempfile
        from pathlib import Path
        from refine_fabric_report import mean,write_table
        a=dict(contrast=.4,edge_mae=24.,mae=18.,jumps=.21,still=8.,noise=7.,motion=14.)
        row=dict(before=a,after=dict(a,contrast=.42,jumps=.03),name="Лучник",code="bowman",status="Текстура",
                 total=1440,video="v.mp4",model="walk.glb")
        with tempfile.TemporaryDirectory() as tmp:
            dst=Path(tmp)/"scores.csv"
            write_table([row],dst)
            with dst.open(encoding="utf-8-sig",newline="") as stream:
                header,entry=csv.reader(stream,delimiter=";")
            self.assertEqual(len(entry),len(header))
            self.assertEqual(entry[4:6],["21,0000","3,0000"])
            self.assertEqual(entry[8],"105,0000")
            self.assertEqual(entry[-2:],["v.mp4","walk.glb"])
        self.assertAlmostEqual(mean([row])["after"]["jumps"],.03)

    def test_linen_needs_improvement_on_both_regions(self):
        from refine_fabric_linen import improves
        prev=dict(contrast=.334,edge_mae=28.7,mae=23.78,jumps=.063,still=4.8,noise=6.,motion=14.45)
        now=dict(contrast=.38,edge_mae=28.2,mae=23.5,jumps=.053,still=4.6,noise=5.8,motion=14.)
        a=dict(robe=dict(jumps=.064),body=dict(jumps=.061))
        b=dict(robe=dict(jumps=.032),body=dict(jumps=.059),roughness=.53)
        self.assertTrue(improves(prev,now,a,b))
        self.assertFalse(improves(prev,now,a,dict(b,roughness=1.)))
        self.assertFalse(improves(prev,now,a,dict(b,body=dict(jumps=.062))))