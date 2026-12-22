"""Select the longsword shield in 32 registered views, then fit a rigid cap to the walk."""
import json

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, map_coordinates
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from night_hull import native, render
from night_review import playback
from night_worker import sha
from refine_source import ROOT, ASSETS, discover, PixelCentre, output_folder
from rig_gltf import read_mesh

LAB = ROOT / "experiments" / "parts_v1534"
OUT = output_folder("shield_v1536", "longsword")
SOURCE = output_folder("textures_v1530", "review") / "models/longsword/walk.glb"
DIGEST = "0fb5fb0860e42e6cacf255b98a8583637d7eb8739a7dc39a25735b1c17733339"
# Metres, Z up. Coarse anatomical prior determined from horizontal sections,
# independent of the P3-SAM proposals. Centre lies in the rim plane.
CENTRE = np.array([.177, -.259, 1.125])
RADIUS, SAG = .417, .146
RISE, THICK = .110, .022


def frame(yaw=.158, pitch=.005):
    return Rotation.from_euler("zx", [yaw, pitch]).as_matrix() @ np.array(
        [[1., 0, 0], [0, 0, -1.], [0, 1., 0]])


def track(a, poses):
    """Least-squares rigid motion from the selected visible surface."""
    rotations, centres = [], []
    for b in poses:
        rot = Rotation.align_vectors(b-b.mean(0), a-a.mean(0))[0].as_matrix()
        centres.append(b.mean(0) + rot @ (CENTRE-a.mean(0)))
        rotations.append(rot @ frame())
    return np.array(centres), np.array(rotations)


def observe():
    if sha(SOURCE) != DIGEST:
        raise ValueError("Mismatched longsword source")
    OUT.mkdir(exist_ok=True, parents=True)
    seq = PixelCentre(discover(ASSETS)["longsword"])
    o = seq.orbit
    q, faces, *_ = playback(SOURCE)
    original = np.load(LAB / "data.npz")
    if not np.array_equal(faces, original["f"]) or seq.period != len(q):
        raise ValueError("Cannot transfer face prompts")
    np.savez(OUT/"observed.npz", q=q,
             ref=np.stack([[np.asarray(seq.frame(d,t)) for t in range(seq.period)] for d in range(32)]),
             basis=np.stack([o.basis(d,30) for d in range(32)]), scale=o.meters_per_pixel, anchor=o.anchor)


def face_pass(faces):
    # The CPU renderer can emit lossless face IDs using one constant UV per triangle.
    size = int(np.ceil(np.sqrt(len(faces)+1)))
    ids = np.arange(1, len(faces)+1)
    uv = np.stack((ids%size, ids//size), axis=1)/(size-1)
    atlas = np.arange(size*size, dtype="<u4").view(np.uint8).reshape(size,size,4)
    return (faces.ravel(), np.arange(faces.size, dtype=np.int32).reshape(-1,3),
            np.repeat(uv.astype(np.float32), 3, axis=0), atlas[:,:,:3].copy())


def visible(lib, project, buffers, side):
    ids, f, uv, rgb = buffers
    pic = render(lib, project[ids], f, uv, rgb, side)
    pic[:,:,3] = 0
    return pic.view("<u4")[:,:,0].astype(int)-1


def evidence():
    data = np.load(OUT/"observed.npz")
    q, ref, basis = data["q"], data["ref"], data["basis"]
    scale, anchor = data["scale"], data["anchor"]
    v, n, f, *_ = read_mesh(SOURCE)
    local = (v-CENTRE) @ frame()
    rr = np.linalg.norm(local[:,:2], axis=-1)/RADIUS
    initial = (rr<.88) & (abs(local[:,2]-SAG*(1-rr**2))<.035) & (n@frame()[:,2]>.5)
    centres, matrices = track(v[initial], q[:,initial])
    lib = native(ROOT)
    buffers = face_pass(f)
    masks = np.load(LAB/"p3_zup_picks.npz")["masks"].reshape(-1,len(f))
    hit = np.zeros((len(masks),len(basis),len(q)), np.int64)
    spill, miss = np.zeros_like(hit), np.zeros_like(hit)
    votes = np.zeros((2,len(f)), dtype=np.int64)
    # This reference is a geometric and colour proxy, not manual ground truth.
    # A pixel is usable only if the corresponding surface is actually visible.
    poses = q[:,f].mean(2)
    for d, view in enumerate(basis):
        for t, pose in enumerate(q):
            p = pose/scale @ view.T
            p[:,:2] += anchor
            index = visible(lib,p,buffers,ref.shape[2])
            good = index >= 0
            ids = index[good]
            x,y,z = ((poses[t,ids]-centres[t]) @ matrices[t]).T
            ratio = np.hypot(x,y)/RADIUS
            error = z-SAG*(1-ratio**2)
            r,g,b,a = ref[d,t][good].astype(float).T
            pigment = (b>1.18*r+6) | ((abs(r-b)<30) & (abs(g-b)<30))
            shell = ((ratio<1.028) & (error>-.095) & (error<.045))
            reference = (a>127) & pigment & shell
            predicted = masks[:,ids]
            hit[:,d,t] = (predicted & reference).sum(1)
            spill[:,d,t] = predicted.sum(1)-hit[:,d,t]
            miss[:,d,t] = reference.sum()-hit[:,d,t]
            np.add.at(votes[0], ids, 1)
            np.add.at(votes[1], ids[reference], 1)
    np.savez(OUT/"evidence.npz", tp=hit, fp=spill, fn=miss, votes=votes)
    print("Visible reference pixels", (hit+miss)[0].sum(1), flush=True)


def choose():
    from refine_shield_rank import rank_masks
    counts = np.load(OUT/"evidence.npz")
    result = rank_masks(counts['tp'],counts['fp'],counts['fn'])
    src = LAB/"p3_zup_picks.npz"
    with np.load(src) as data:
        masks, xy, scores = data["masks"], data["xy"], data["scores"]
    order = np.argsort(result["scores"])[::-1]
    result.update(source=sha(SOURCE), proposals=sha(src), observations=int(np.prod(counts['tp'].shape[1:])),
                  reference="Visible pixels close to a tracked spherical cap with blue or neutral sprite colours",
                  visible_pixels=(counts['tp']+counts['fn'])[0].sum(1).tolist(),
                  candidates=[dict(prompt=xy[i].tolist(), variant=j+1, faces=int(masks[i,j].sum()),
                                   network_score=float(scores[i,j])) for i,j in np.ndindex(masks.shape[:2])])
    print("Best candidates", [(int(i),round(result["scores"][i],4)) for i in order[:6]],
          "leave one out",np.unique(result["leave_one_out"],return_counts=True))
    (OUT/"selection.json").write_text(json.dumps(result, indent=2),encoding="utf-8")
    if len(set(result["leave_one_out"]+[result["winner"]]))>1:
        raise ValueError("Unstable choice of shield")
    return masks.reshape(-1,masks.shape[-1])[result["winner"]]

def locate():
    """Fit the same round boss-free shield to sprite tangencies in every pose."""
    selected = choose()
    v,n,f,*_ = read_mesh(SOURCE)
    data = np.load(OUT/"observed.npz")
    basis,q,ref,scale,anchor = (data[k] for k in ("basis","q","ref","scale","anchor"))
    votes=np.load(OUT/"evidence.npz")["votes"]
    mask = selected & (votes[1]>.58*votes[0]) & (n[f,1].mean(1)<-.48)
    vert = np.unique(f[mask])
    c,r = track(v[vert],q[:,vert])
    # Each support direction has a tangent on the dome or one of the two rims.
    a = np.arange(64)*np.pi/32
    u = np.column_stack((np.cos(a),np.sin(a)))
    rays = basis[:,:2].transpose(0,2,1) @ u.T
    result=[]
    for i,base in enumerate(c):
        valid = ref[:,i,:,:,3]>127
        sdf = np.array([distance_transform_edt(~img)-distance_transform_edt(img) for img in valid])
        sdf -= np.sign(sdf)*.5
        def locations(delta):
            centre = base+delta[:3]
            rot = Rotation.from_rotvec([delta[3],0,delta[4]]).as_matrix()@r[i]
            x,y,z = (rot.T @ rays).transpose(1,0,2)
            rho = np.maximum(1e-10,np.hypot(x,y))
            k = np.clip(RADIUS*rho/(2*RISE*np.maximum(z,1.e-6)),0,1)
            p = np.stack((RADIUS*k*x/rho,RADIUS*k*y/rho,RISE*(1-k*k)-THICK*(z<0)),axis=1)
            projected = (basis[:,:2] @ (rot@p+centre[None,:,None])) / scale + anchor[None,:,None]
            return centre,rot,projected
        def signed(pos):
            return map_coordinates(sdf, [np.broadcast_to(np.arange(32)[:,None],pos[:,0].shape),
                                         pos[:,1],pos[:,0]], order=1, mode='nearest')
        zero=np.zeros(5)
        first=locations(zero)[2]
        active=(abs(signed(first))<4.2) & (signed(first+u.T*5)>0)
        def residual(delta):
            _,_,p=locations(delta)
            g=signed(p)
            return np.r_[g[active],1.3*np.maximum(g[~active],0.),delta/[.004,.003,.004,.014,.014]]
        dx=least_squares(residual,zero,loss="soft_l1",f_scale=1.35,max_nfev=25).x
        ct,rt,_=locations(dx)
        result.append(np.r_[ct,Rotation.from_matrix(rt@frame().T).as_rotvec()])
    params=gaussian_filter1d(result,.82,axis=0,mode="wrap")
    centres=params[:,:3]
    rotations=Rotation.from_rotvec(params[:,3:]).as_matrix()@frame()
    print("centre / rotation delta",np.round(np.stack((params.min(0),params.mean(0),params.max(0))),4))
    np.savez(OUT/"motion.npz", centres=centres, rotations=rotations, selected=selected, trusted=mask)
    return centres,rotations


if __name__=="__main__":
    observe()
    evidence()
    locate()
