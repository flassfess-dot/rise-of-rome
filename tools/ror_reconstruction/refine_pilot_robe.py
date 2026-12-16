"""Preserve one rigid staff and keep the shins inside the priest's bind pose."""
import numpy as np
from scipy.sparse.csgraph import connected_components


def paired(sk,mesh):
    panel=np.array([k.startswith("Robe.") for k in sk.names])
    eligible=panel[sk.ids].all(1)
    group=np.flatnonzero(eligible)
    code=np.column_stack([sk.ids,sk.weights])[eligible]
    _,first,inv,count=np.unique(code,axis=0,return_index=True,return_inverse=True,return_counts=True)
    order=np.argsort(inv.reshape(-1))
    start=(np.cumsum(count)-count)[count==2]
    i,j=group[order[start]],group[order[start+1]]
    dist=np.linalg.norm(mesh.vertices[i]-mesh.vertices[j],axis=1)
    if np.max(dist)>2.0:raise ValueError("Check lining correspondence")
    return i,j


def locked(sk,mesh):
    def group(joint):
        return (sk.weights*(sk.ids==sk.names.index(joint))).sum(1)
    crook=group("Crook")
    foot=group("Foot.R")+group("Foot.L")
    return crook>.99999,foot>.99999


def rebase(mesh,sk,delta):
    n,lab=connected_components(mesh.edges_sparse,directed=False)
    if n!=3:raise ValueError("Expected the two independent legs")
    joint=sk.names.index("Calf.R")
    tag,=np.unique(lab[((sk.ids==joint)*sk.weights).sum(1)>.75])
    foot=lab==tag
    if not 400<foot.sum()<900:raise ValueError("Check right foot")
    offset=foot[:,None]*np.array([3.,-1.,0.])
    # Moving an entire disconnected shell in bind space keeps all its edge
    # lengths. Subtract the same translation at every key, before skinning.
    changed=mesh.copy()
    changed.vertices=mesh.vertices+offset
    q=delta-offset.astype(np.float32)
    if abs(changed.vertices+q-(mesh.vertices+delta)).max()>1.e-6:
        raise ValueError("Rebase would alter playback")
    return changed,q

def staff_shape(sk,mesh,q):
    # The crook follows a single joint. Use the same offset for each of its
    # rigid vertices throughout the clip. Preserve the pivot at ground level.
    staff,_=locked(sk,mesh)
    goal=q[:,staff].mean(0)
    z=mesh.vertices[staff,2:3]
    blend=((z-1.2)/16.).clip(0,1)
    return staff,goal*blend.astype(np.float32)