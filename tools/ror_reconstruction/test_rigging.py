import unittest

import numpy as np
import trimesh

from refine_rigging_mesh import bridge,charts,circle,drape,check_sockets
from refine_rigging_sources import fibres,profile,rays,HELD,TRAIN


class RiggingTests(unittest.TestCase):
    def test_recover_two_lifts_from_unordered_projections(self):
        angles=np.arange(32)*np.pi/16
        c,s=np.cos(angles),np.sin(angles)
        basis=np.stack([np.stack([c,s,c*0],1),np.stack([.5*s,-.5*c,c*0-.866],1)],1)
        offset=np.array([173.5,367.5])
        self.assertEqual(len(TRAIN),24)
        self.assertEqual(len(HELD),8)
        self.assertFalse(set(TRAIN)&set(HELD))
        for sign in (-1,1):
            segment=np.array([[-2.,3.,293.],[152.*sign,11.4,264.]])
            samples=np.linspace(*segment,51)
            points={i:np.vstack([samples[::-1]@basis[i].T+offset,[900.,900.]]) for i in TRAIN}
            line,stats=rays(points,basis,offset,sign)
            self.assertGreater(stats[0],500)
            np.testing.assert_allclose(line,segment,atol=.00001)

    def test_reject_one_view(self):
        a=np.array([[[1.,0.,0.],[0.,0.,-1.]]])
        with self.assertRaises(ValueError):
            rays({0:np.tile([40.,-284.],(150,1))},a,np.zeros(2),1)

    def test_mask_and_width(self):
        img=np.zeros((80,170,4),np.uint8)
        img[10:12,5:165]=[168,117,77,255]
        img[37:61,10:166]=[168,117,77,255]
        img[66:68,10:166]=[50,71,199,255]
        thin=fibres(img)
        self.assertEqual(len(thin),320)
        self.assertTrue(np.all(thin[:,1]<12))
        sample,=profile(img,np.array([[[5.,10.5],[164.,10.5]],[[5.,50.],[164.,50.]]]))
        self.assertEqual(sample[0],2.)
        self.assertEqual(sample[1],.5)

    def test_socket_winding_and_seam(self):
        for count in (9,12):
            rings=[]
            for j,n in enumerate([3,count,count,3]):
                angle=2*np.pi*np.arange(n)/n
                rings.append(np.column_stack([np.cos(angle),np.sin(angle),np.full(n,j)]))
            vertices=np.vstack(rings)
            ids=np.split(np.arange(len(vertices)),np.cumsum(list(map(len,rings)))[:-1])
            f=np.vstack([bridge(a,b) for a,b in zip(ids,ids[1:])])
            obj=trimesh.Trimesh(vertices,np.vstack([f,ids[0][::-1],ids[-1]]),process=False)
            self.assertTrue(obj.is_volume)
            self.assertTrue(obj.is_watertight)
            uv=charts(ids,f,vertices,[0,0,1,1])
            self.assertLessEqual(np.ptp(uv[:,:,0],axis=1).max(),1/3+1.e-6)
            a,b,c=uv.transpose(1,0,2)
            v,w=b-a,c-a
            self.assertTrue(np.all(v[:,0]*w[:,1]-v[:,1]*w[:,0]>0))

    def test_reject_unrelated_mesh_of_the_same_size(self):
        with self.assertRaises(ValueError):check_sockets(np.zeros((30556,3),int))
        with self.assertRaises(ValueError):check_sockets(np.zeros((20,3),int))

    def test_radius_and_axis(self):
        centers=np.array([[0.,0.,0.],[4.,5.,12.]])
        axes=np.array([[1.,0.,0.],[-1.,2.,-.3]])
        rim=circle(centers,axes,1.18,9)-centers[:,None]
        np.testing.assert_allclose(np.linalg.norm(rim,axis=2),1.18)
        np.testing.assert_allclose((rim*axes[:,None]).sum(2),0.,atol=1.e-10)

    def test_fixed_regions(self):
        v=np.array([[0.,0.,170.],[152.,0.,261.],[4.,2.,290.],[8.,0.,92.],[0.,1.,201.]])
        shift=drape(v,v,np.array([False,False,True,False,True]),.665)
        self.assertLess(shift[0,1],-10.)
        self.assertFalse(np.any(shift[1:]))
        self.assertFalse(np.any(shift[:,[0,2]]))