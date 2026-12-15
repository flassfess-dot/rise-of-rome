"""Differentiable forward kinematics for connected groups of skinned surface controls."""
from dataclasses import replace
import numpy as np
import torch

from refine_contours import gpu
from refine_subframe import subposes


def interpolate(a,steps=16):
    t=torch.arange(steps,device=a.device,dtype=a.dtype)[None,:,None,None]/steps
    return ((1.-t)*a[:,None]+t*a.roll(-1,0)[:,None]).flatten(0,1)


def arc(r,steps=16):
    """Shortest arc with a small-angle limit and a stable half-angle cosine term."""
    change=r.transpose(-1,-2)@r.roll(-1,0)
    cs=(change.diagonal(dim1=-2,dim2=-1).sum(-1)-1.)*.5
    angle=cs.clamp(-.99999,.99998).acos()
    skew=.5*(change-change.transpose(-1,-2))
    t=torch.arange(steps,device=r.device,dtype=r.dtype)[None,:,None,None,None]/steps
    theta=angle[:,None,:,None,None]
    sn=theta.sin()
    a=torch.sin(theta*t)/sn
    b=2.*(torch.sin(.5*theta*t)/sn).square()
    eye=torch.eye(3,device=r.device,dtype=r.dtype)
    return (r[:,None]@(eye+a*skew[:,None]+b*(skew@skew)[:,None])).flatten(0,1)


def rotation(vals):
    q=torch.cat([torch.ones_like(vals[:,:,:1]),.5*vals],2)
    a,b,c,d=torch.nn.functional.normalize(q,dim=-1).unbind(2)
    return torch.stack([1-2*(c*c+d*d),2*(b*c-a*d),2*(b*d+a*c),
                        2*(b*c+a*d),1-2*(b*b+d*d),2*(c*d-a*b),
                        2*(b*d-a*c),2*(c*d+a*b),1-2*(b*b+c*c)],2).reshape(*vals.shape[:2],3,3)


def branch(skin,centers):
    if (not centers or len(set(centers))!=len(centers) or
            any(not 0<j<len(skin.names) or not skin.names[j].startswith("Surface.") for j in centers)):
        raise ValueError("Invalid surface controls")
    if any(p in centers and j not in centers for j,p in enumerate(skin.parents)):
        raise ValueError("Include all descendants")
    return [skin.parents[j] for j in centers]


class Articulation:
    """Rotate about the weighted patch centres, then convert back to the original pivots."""
    def __init__(self,mesh,skin,centers,xyz):
        self.skin=skin
        self.xyz=xyz
        self.centers=centers
        self.path=branch(skin,centers)
        self.order=sorted(range(len(centers)),key=lambda i:centers[i])
        self.weights=np.column_stack([(skin.weights*(skin.ids==j)).sum(1) for j in centers])
        self.ids=gpu(centers,torch.long)
        self.parents=gpu(self.path,torch.long)
        self.w=gpu(self.weights)
        if self.w.sum(0).min()<=0:raise ValueError("Unused control")
        self.act=torch.where(self.w.sum(1)>0)[0]
        self.r=gpu(skin.world[:,centers])
        joints=gpu(skin.joints[centers])
        v=gpu(mesh.vertices)
        self.centroid=(self.w.T@v)/self.w.sum(0)[:,None]
        self.pivot=self.centroid-joints
        self.rel=(v[self.act,None]-joints[None])*self.w[self.act,:,None]
        self.ref=(v[self.act,None]-self.centroid[None])*self.w[self.act,:,None]
        q,p=subposes(skin,16)
        self.basis,self.position=gpu(q),gpu(p)

    def coordinates(self,delta,rot):
        r=rotation(rot)@self.r
        shift=delta+((self.r-r)@self.pivot[None,:,:,None])[...,0]
        return r,shift

    def export(self,delta,rot):
        r,shift=self.coordinates(delta,rot)
        skin=replace(self.skin,pos=self.skin.pos.copy(),world=self.skin.world.copy())
        skin.pos[:,self.centers]+=shift.detach().cpu().numpy()
        skin.world[:,self.centers]=r.detach().cpu().numpy()
        return skin

    def keys(self,delta,rot):
        adjust=self.w@delta
        adjust[:,self.act]+=torch.einsum("tbij,vbj->tvi",rotation(rot)@self.r-self.r,self.ref)
        return self.xyz[::16]+adjust

    def dense(self,delta,rot):
        """Interpolate translations and rotations in the parent frame exactly as in GLB."""
        r,shift=self.coordinates(delta,rot)
        pos=self.position[::16,self.ids]+shift
        inv=self.basis[::16].index_copy(1,self.ids,r)[:,self.parents].transpose(-1,-2)
        pp=self.position[::16].index_copy(1,self.ids,pos)[:,self.parents]
        rr=arc(inv@r)
        trans=interpolate((inv@(pos-pp)[...,None])[...,0])
        rotations,positions={},{}
        for i in self.order:
            j,h=self.centers[i],self.path[i]
            a=rotations[h] if h in rotations else self.basis[:,h]
            b=positions[h] if h in positions else self.position[:,h]
            rotations[j]=a@rr[:,i]
            positions[j]=b+(a@trans[:,i,:,None])[...,0]
        dx=torch.stack([positions[j] for j in self.centers],1)-self.position[:,self.ids]
        dr=torch.stack([rotations[j] for j in self.centers],1)-self.basis[:,self.ids]
        out=self.xyz.clone()
        out[:,self.act]+=self.w[self.act]@dx+torch.einsum("tbij,vbj->tvi",dr,self.rel)
        return out