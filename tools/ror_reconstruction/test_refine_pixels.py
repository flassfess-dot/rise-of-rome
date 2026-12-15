from types import SimpleNamespace
import unittest

import numpy as np
import torch

from refine_pixels import changed,select
from refine_review import valid_coverage
from refine_contours import Kernels,gpu


class SampleTests(unittest.TestCase):
    def test_coverage_queue_preserves_parent(self):
        from pathlib import Path
        from refine_suite import worker_command
        def plan(**kw):
            return worker_command(Path("scripts"),"candidate","villager_lumber",248,
                                  parent="input_job",coverage=True,**kw)
        args=plan(dense=True)
        self.assertEqual(Path(args[2]).name,"refine_coverage.py")
        self.assertEqual(args[-2:],["--queue","input_job/villager_lumber"])
        self.assertIn("248",args)
        for kw in (dict(dense=False),dict(dense=True,precise=True),dict(dense=True,folds=True)):
            with self.assertRaises(ValueError):plan(**kw)

    def test_select_whole_support(self):
        w=torch.tensor([[1.,0.],[.5,.5],[0.,1.]])
        tags=torch.tensor([[1,0,1,1,1],[0,1,2,1,0],[0,0,0,3,2]])
        expected=torch.tensor([[True,True,False,True,True],[False,True,False,False,False]])
        self.assertTrue(torch.equal(select(w,tags),expected))

    def test_scan_not_partial(self):
        fit=dict(source="a"*64,output="b"*64,period=30,steps=85,samples=3840,local=217,
                 times=[0],views=32,maximum_px=.17,cap=.175)
        def valid(**options):
            meta=dict(parent=dict(hash="a"*64),coverage=dict(fit,**options))
            return valid_coverage(dict(glb="b"*64,samples=120,corrective=meta))
        self.assertTrue(valid())
        self.assertTrue(valid(local=0,times=[]))
        for kw in (dict(local=216),dict(views=31),dict(output="c"*64),dict(period=31),
                   dict(maximum_px=.510),dict(times=[3840]),dict(samples=3839)):
            self.assertFalse(valid(**kw))

    @unittest.skipUnless(torch.cuda.is_available(),"Requires CUDA")
    def test_exact_gain_loss_and_occlusion(self):
        kernel=Kernels()
        a=np.array([[1.7,1.7,2.],[3.3,1.7,2.],[1.7,3.3,2.]],np.float32)
        b=a+np.array([3.,0.,0.])
        points=gpu(np.stack([a]*3))
        moved=gpu(np.stack([b,b,a]))
        sdf=torch.ones((3,1,9,9),device="cuda")
        sdf[0,:,:,4:]=-1.
        sdf[1,:,:,:4]=-1.
        model=SimpleNamespace(k=kernel,n=3,views=1,s=9,cams=gpu(np.eye(3,4)[None]),
                              faces=gpu([[0,1,2]],torch.int32),sdf=sdf)
        tags=changed(model,points,moved)
        self.assertEqual(tags.tolist(),[[1]*3,[2]*3,[0]*3])
        model.n=6
        model.faces=gpu([[0,1,2],[3,4,5]],torch.int32)
        model.sdf[0,:,:,:4]=-1.
        self.assertEqual(changed(model,torch.cat([points,points],1),
                                  torch.cat([moved,points],1))[0].tolist(),[1]*3+[0]*3)


if __name__=="__main__":unittest.main()