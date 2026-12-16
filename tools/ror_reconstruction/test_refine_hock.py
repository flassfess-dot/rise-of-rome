import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from refine_fit import Skin
from refine_cart_temporal import common
from refine_hock_fit import guide,ramp,reach,rotation,window
from refine_hoof_detail import region
from refine_hoof_glb import LIMB,chain_ids,channels


def fixture():
    joints=np.array([[0.,0.,40.],[1,1,39],[1,4,27],[2,5,14],[1,2,6]])
    names=["Root",*LIMB]
    return Skin(names,[-1,0,1,2,3],joints,joints-1,None,None,np.tile(np.eye(3),(45,5,1,1)),
                np.tile(joints,(45,1,1)))


class Hock(unittest.TestCase):
    def test_protect_empty_cart_lining(self):
        full=np.full((3,3,3),120,dtype=np.uint8)
        empty=full.copy()
        empty[0,2,2]+=1
        allowed=np.ones((3,3),bool)
        allowed[1,2]=False
        region=common(full,empty,allowed)
        self.assertEqual(region.sum(),7)
        self.assertFalse(region[1,2] or region[0,2])
        with self.assertRaises(ValueError):common(full,full.copy(),allowed)
        with self.assertRaises(ValueError):common(full,empty,allowed[0])

    def test_alignment_and_lengths(self):
        src=fixture()
        other=fixture()
        # A constant origin difference is not a correction. Only learn the later excursion.
        other.pos+=np.array([2.,-3.,1.])
        other.pos[25:37,4,2]-=4.
        other.world[25:37,2]=Rotation.from_rotvec([.2,.1,.1]).as_matrix()
        blend=window()
        result=guide(src,other,blend)
        self.assertAlmostEqual(result.pos[30,4,2],src.pos[30,4,2]-4.)
        self.assertTrue(np.allclose(src.pos[blend==0],result.pos[blend==0]))
        self.assertTrue(np.array_equal(result.world[:,0],src.world[:,0]))
        delta=np.diff(result.pos[:,1:],axis=1)
        self.assertTrue(np.allclose(np.linalg.norm(delta,axis=2),
                                    np.linalg.norm(np.diff(src.joints[1:],axis=0),axis=1)))
        self.assertTrue(np.allclose(ramp(74,8,np.array([0.,8.,41.,74.,100.])),[1.,1.,.5,0.,0.]))

    def test_joint_dependencies(self):
        sk=fixture()
        self.assertEqual(list(chain_ids(sk)),[1,2,3,4])
        sk.parents[4]=1
        with self.assertRaises(ValueError):chain_ids(sk)

    def test_no_shared_channels(self):
        track={"channels":[],"samplers":[]}
        tree=dict(skins=[dict(joints=list(range(4)))],nodes=[dict(name=j) for j in LIMB],animations=[track])
        for i in range(4):
            for kind in ("rotation","translation"):
                index=len(track["samplers"])
                track["samplers"].append(dict(output=100+index))
                track["channels"].append(dict(target=dict(node=i,path=kind),sampler=index))
        self.assertEqual(len(channels(tree)),8)
        track["samplers"][-1]["output"]=100
        with self.assertRaises(ValueError):channels(tree)

    def test_disconnected_surfaces(self):
        first=np.array([[16.,-48.,1.],[16.,-46.,1.],[15.,-48.,1.]])
        v=np.vstack([first,first+.001])
        d=reach(v,np.array([[0,1,2],[3,4,5]]))
        self.assertTrue(np.allclose(d[:3],[0.,2.,1.]))
        self.assertTrue(np.isinf(d[3:]).all())

    def test_window_contains_both_trajectories(self):
        seq=SimpleNamespace(orbit=SimpleNamespace(basis=lambda d,angle:np.eye(3),anchor=(225.5,298.5)))
        p=np.array([[-64.,-37.,0.],[68.,44.,0.],[0.,0.,0.]])
        a,b,c,d=region(seq,p,0)
        self.assertEqual((c-a,d-b),(152,116))
        self.assertTrue(np.all(p[:,:2]+seq.orbit.anchor>=[a+4,b+4]))
        self.assertTrue(np.all(p[:,:2]+seq.orbit.anchor<=[c-4,d-4]))
        with self.assertRaises(ValueError):region(seq,p*2.,0)

    def test_rotation_and_derivative_at_rest(self):
        v=torch.tensor([[0.,0.,0.],[.3,.52,-.4]],requires_grad=True,dtype=torch.float64)
        rot=rotation(v)
        self.assertTrue(np.allclose(rot.detach().numpy(),Rotation.from_rotvec(v.detach().numpy()).as_matrix()))
        rot[:,2,1].sum().backward()
        self.assertTrue(torch.isfinite(v.grad).all())
        self.assertAlmostEqual(float(v.grad[0,0]),1.)


if __name__=="__main__":unittest.main()