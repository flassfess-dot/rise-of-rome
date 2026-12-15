from dataclasses import dataclass
import unittest

import numpy as np
import trimesh

from refine_contract import chart,contract
from refine_review import valid_interval


@dataclass
class Rig:
    weights: np.ndarray
    ids: np.ndarray


class ContractTests(unittest.TestCase):
    def setUp(self):
        mesh=trimesh.creation.icosphere(subdivisions=1)
        self.n=len(mesh.vertices)
        edge=mesh.faces[0,:2]
        v=np.vstack([mesh.vertices,mesh.vertices[edge].mean(0)])
        self.pair=[self.n,int(edge[0])]
        faces=[]
        for face in mesh.faces:
            if not np.isin(edge,face).all():
                faces.append(face)
                continue
            j=np.flatnonzero(~np.isin(face,edge))[0]
            a,b,c=np.roll(face,-j)
            faces.extend([[a,b,self.n],[a,self.n,c]])
        self.m=trimesh.Trimesh(v,faces,process=False)
        self.s=Rig(np.ones((len(v),1)),np.arange(len(v))[:,None])
        self.shape=np.stack([v*.03,v*.02])

    def test_contract_around_seam(self):
        m,s,sh,info,indices=contract(self.m,self.s,self.shape,[self.pair])
        self.assertEqual(info["euler"],2)
        self.assertEqual(info["vertices_after"],self.n)
        self.assertEqual(len(m.faces)+2,len(self.m.faces))
        np.testing.assert_array_equal(s.ids,self.s.ids[:-1])
        np.testing.assert_array_equal(sh,self.shape[:,:-1])
        old=self.m.vertices[self.m.faces].reshape(-1,3)
        f=np.arange(len(old)).reshape(-1,3)
        uv=np.arange(2*len(old)).reshape(-1,2)
        full,tri,tex=chart(self.m,indices,m,old,f,uv,[])
        np.testing.assert_array_equal(full[tri],m.faces)
        keep=np.isin(self.m.faces,self.pair).sum(1)!=2
        np.testing.assert_array_equal(tex[tri],uv[f[keep]])
        with self.assertRaises(ValueError):chart(self.m,indices,m,old+1,f,uv,[])

    def test_reject_invalid_contract(self):
        for edges in ([],[self.pair,self.pair],[[0,0]],[[1,1000]],[[-1,0]]):
            with self.assertRaises(ValueError):contract(self.m,self.s,self.shape,edges)
        self.m.vertices*=50
        with self.assertRaises(ValueError):contract(self.m,self.s,self.shape,[self.pair])

    def test_contract_evidence(self):
        rec=dict(samples=3840,before=1,post_turn=0,steps=128,local_steps=1024,local_samples=217,
                 times=[0],solve="run_a",hash="a"*64,output="b"*64,
                 after=0,local_after=0,maximum_px=0.,vertices=0,turns=[])
        data=dict(vertices_after=200,vertices_before=201,faces_after=396,faces_before=398,
                  components=1,euler=2,normal_min=.98,edges=[dict(source=1,target=2,length=.85)])
        topo=dict(vertices_after_weld=200,faces=396,component_vertices=[200])
        def test(change):
            return valid_interval(dict(glb=rec["output"],samples=120,topology=topo,
                                       corrective=dict(interval=dict(rec,contraction=change))))
        self.assertTrue(test(data))
        for bad in (dict(euler=1),dict(normal_min=.5),dict(edges=[]),dict(faces_before=397),
                    dict(edges=[dict(source=0,target=0,length=1.)]),dict(vertices_after=201)):
            self.assertFalse(test(dict(data,**bad)))


if __name__=="__main__":unittest.main()