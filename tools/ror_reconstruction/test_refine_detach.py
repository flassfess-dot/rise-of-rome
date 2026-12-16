"""Detaching either side keeps the animation on the same bones and local vertex data."""
import unittest
from copy import deepcopy

import numpy as np

from refine_detach import subset,stain_free
from rig_gltf import accessor


def fixture():
    # One root mesh before the joint, two appended afterwards.
    names=["Wooden frame","Driver","Painted box"]
    nodes=[dict(skin=0,mesh=i,name=name) for i,name in enumerate(names)]
    nodes.insert(1,dict(name="Root"))
    meshes=[]
    for i,name in enumerate(names):
        j=3*i
        meshes.append(dict(name=name,primitives=[dict(indices=j,attributes=dict(POSITION=j+1),
                targets=[dict(POSITION=j+2)],material=0)]))
    channels=[dict(sampler=0,target=dict(node=i,path="weights")) for i in [0,2,3]]
    channels.append(dict(sampler=1,target=dict(node=1,path="translation")))
    return dict(meshes=meshes,nodes=nodes,scenes=[dict(nodes=[0,1,2,3])],
        skins=[dict(joints=[1],skeleton=1,inverseBindMatrices=9)],
        animations=[dict(channels=channels,samplers=[dict(input=10,output=11),dict(input=10,output=12)])],
        materials=[dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=0)))],
        textures=[dict(source=0)],images=[dict(mimeType="image/png",bufferView=13)],
        accessors=[dict(count=1,componentType=5126,type="SCALAR",bufferView=j) for j in range(13)],
        bufferViews=[dict(byteLength=4,byteOffset=4*j,buffer=0) for j in range(14)])


class DetachedTests(unittest.TestCase):
    def test_complementary_animated_parts(self):
        tree=fixture()
        old=deepcopy(tree)
        source=np.arange(14,dtype=np.float32).tobytes()
        groups=[]
        for actor in [False,True]:
            out,binary,slots,views=subset(tree,source,actor)
            group=[m["name"] for m in out["meshes"]]
            groups.extend(group)
            self.assertEqual(["Driver"] if actor else ["Wooden frame","Painted box"],group)
            self.assertEqual(len(slots),len(group)*3+4)
            self.assertEqual(len(binary),4*len(views))
            for i,j in slots.items():np.testing.assert_equal(accessor(out,binary,j),float(i))
            skin=out["skins"][0]
            self.assertEqual(skin["joints"],[skin["skeleton"]])
            self.assertEqual(out["nodes"][skin["skeleton"]]["name"],"Root")
            channels=out["animations"][0]["channels"]
            self.assertEqual(len(channels),len(group)+1)
            for record in channels:
                t=record["target"]
                self.assertEqual("mesh" in out["nodes"][t["node"]],t["path"]=="weights")
            self.assertEqual([n["mesh"] for n in out["nodes"] if "mesh" in n],list(range(len(group))))
        self.assertEqual(len(set(groups)),3)
        self.assertEqual(tree,old)

    def test_reject_missing_driver_and_attachments_on_removed_nodes(self):
        tree=fixture()
        tree["meshes"][1]["name"]="Box"
        with self.assertRaises(ValueError):subset(tree,b"",False)
        tree=fixture()
        tree["nodes"][2]["children"]=[1]
        with self.assertRaises(ValueError):subset(tree,b"",False)
        tree=fixture()
        tree["animations"][0]["channels"][1]["target"]["path"]="translation"
        with self.assertRaises(ValueError):subset(tree,b"",False)

    def test_hidden_pixels_do_not_set_the_wood_tone(self):
        x,y=np.meshgrid(np.arange(-28.,29.),np.arange(54.,90.))
        xy=np.column_stack([x.ravel(),y.ravel()])
        feet=np.array([[0.,70.]])
        wood=np.full((len(xy),3),[151,105,66],np.uint8)
        shade=wood.copy()
        shade[np.linalg.norm(xy-feet,axis=1)<3.]=0
        clean=stain_free(shade,xy,feet,"chariot")
        self.assertGreater(clean[(xy==feet).all(1),0].min(),140)
        self.assertTrue(np.all(clean[:,0]>clean[:,2]))
        self.assertGreater(clean[xy[:,0]==0,0].mean(),clean[xy[:,0]==10,0].mean()+40)
        with self.assertRaises(ValueError):stain_free(shade,xy,xy,"chariot")


if __name__=="__main__":
    unittest.main()