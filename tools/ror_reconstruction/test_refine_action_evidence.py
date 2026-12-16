import csv
import io
import unittest

import numpy as np
from PIL import Image

from refine_action_overlap import pack,pairwise,match,HOLD
from refine_action_evidence import fingerprint,summarize,weights


class SourceTests(unittest.TestCase):
    def test_hotspot_padding_and_rgb(self):
        first=Image.new("RGBA",(1,1),(255,2,4,255))
        second=Image.new("RGBA",(4,3),(22,18,255,0))
        second.paste(first,(2,1))
        box=(-3,-3,3,3)
        a=pack((first,0,0),box)
        b=pack((second,2,1),box)
        self.assertEqual(a,b)
        self.assertEqual(a[1],1<<21)
        c=pack((second,1,1),box)
        self.assertNotEqual(a[0],c[0])
        self.assertEqual(a[1]<<1,c[1])
        second.putpixel((2,1),(255,1,4,255))
        d=pack((second,2,1),box)
        self.assertNotEqual(a[0],d[0])
        self.assertEqual(a[1],d[1])
        with self.assertRaises(ValueError):pack((first,7,0),box)
        self.assertEqual(pack((Image.new("RGBA",(1,1)),0,0),box),("empty",0))

    def test_same_phase_for_all_cameras(self):
        a,b=[3]*32,[1]*32
        frame=[1 if d in HOLD else 3 for d in range(32)]
        self.assertEqual(match([a,b],frame),(0,1.,.5))
        self.assertEqual(pairwise(a,b,range(32)),.5)

    def test_one_vote_per_image_and_view(self):
        table=[]
        files=[]
        for i,name in enumerate(("walk","death","decay")):
            data=dict(file=name,action=name,mode="event",sha256="test",ms=32,state="registered")
            table.append(dict(data,frames=1,count=32))
            keys=["x" if i==0 else "y"]*31+["empty"]
            p=dict(phase=1,images=keys,digest=fingerprint(keys),duplicate=["death",1] if i==2 else None,
                   pixels=31,occurrences=[1 if i==0 else 2]*31+[0])
            if i:p.update(training=.8,held=.73,walk=1,outside=5)
            files.append(dict(data,mapping=np.arange(32)[:,None].tolist(),omitted=[],phases=[p]))
        doc=dict(name="example",files=files,unique=62)
        writer=csv.writer(io.StringIO())
        rec=summarize(doc,table,writer)
        self.assertEqual([r["fresh"] for r in rec["records"]],[31,31,0])
        self.assertEqual(rec["records"][2]["repeats"],1)
        self.assertEqual(weights(files[1])[0,0],.5)
        self.assertEqual(weights(files[2])[31,0],0.)
        files[2]["phases"][0]["occurrences"][6]=9
        with self.assertRaises(ValueError):summarize(doc,table,writer)


if __name__=="__main__":
    unittest.main()