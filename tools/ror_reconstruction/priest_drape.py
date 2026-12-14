"""Re-cut the priest below the belt. Fit the hem to independent, registered cloth sections."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import trimesh

from audit_export import normalize
from orbit import Orbit
from priest_align import source_file
from reconstruct_cycle import sha256, write_json
from rig_gltf import read_glb, read_mesh, write_rig, accessor, TO_GLTF
from rig_weights import joint_frames

# 24 stations around the skirt, 8 down its length. Resolution of the
# rendered cloth is finer than the rig and the four local influences blend.
N = 24
LEVELS = np.array([.793, .721, .635, .54, .447, .361, .294, .209])
U, V = N*4, (len(LEVELS)-1)*4+1
F = 40
TAU = np.pi*2


def cyclic(a, sigma, axis=0):
    return gaussian_filter1d(a, sigma, mode="wrap", axis=axis)


def smooth(x):
    x = x.clip(0,1)
    return x*x*(3-2*x)


def boundary(tri, keep):
    f = tri[keep]
    e = np.concatenate([f[:,[0,1]], f[:,[1,2]], f[:,[2,0]]])
    _, first, count = np.unique(np.sort(e,axis=1),axis=0,return_index=True,return_counts=True)
    ed = e[first[count==1]]
    nxt = dict(ed)
    ring = [ed[0,0]]
    while nxt[ring[-1]] != ring[0] and len(ring) < len(ed):
        ring.append(nxt[ring[-1]])
    if len(ring) != len(ed) or len(nxt) != len(ed):
        raise ValueError("Expected one simple boundary")
    return np.array(ring)


def foot_tracks(hulls, foot):
    # The source often hides the retreating heel. Use its visible toe and
    # floor contact plus a pitch curve fitted to the side views.
    pivot = np.array([.122, .036, .081])
    t = np.arange(F)
    result = []
    for side in (1, -1):
        turn = t if side==1 else (t+20)%40
        pitch = np.deg2rad(np.interp(turn, [0,2,4,7,10,14,17,20,23,25,27,29,31,33,35,38,40],
                                    [-26,-20,-6,0,0,6,16,20,29,36,39,37,26,12,-5,-22,-26]))
        matrix = Rotation.from_euler("x", cyclic(pitch,.85)).as_matrix()
        loc = []
        for i, cloud in enumerate(hulls):
            x,y,z = cloud.T
            src = cloud[(side*x>.036) & (side*x<.201) & (z<.111)]
            bottom = src[:,2].min()
            sole = src[src[:,2]<bottom+.034]
            moved = (foot-pivot) @ matrix[i].T
            front = src[:,1].min()
            if pitch[i] > .45:
                front = max(front, np.median(sole[:,1])-.066)
            loc.append([np.median(sole[:,0]),front-moved[:,1].min(),bottom-moved[:,2].min()])
        loc = np.array(loc)
        loc[:,0] = cyclic(loc[:,0],1.55)
        loc[:,1] = cyclic(loc[:,1],.82)
        loc[:,2] = cyclic(loc[:,2],.70)
        # The upper shin disappears into the skirt and follows the knee.
        knee = loc.copy()
        knee[:,0] = side*.11
        knee[:,1] = .42*loc[:,1]-.052
        knee[:,2] = .462
        result.append((loc,matrix,knee))
    return pivot,result


def polar_contour(section, theta):
    # Parameterise the long sections by the axes of their bounding ellipse.
    # This prevents the warp threads from swapping places when feet pass.
    hull = ConvexHull(section)
    polygon = section[hull.vertices]
    scale = np.ptp(polygon,axis=0)/2
    center = polygon.min(0)+scale
    axis = np.stack((np.cos(theta),np.sin(theta)),axis=-1)*scale
    normal = hull.equations[:,:2]
    distance = -(normal@center+hull.equations[:,2])
    lengths = (distance[:,None]/np.maximum(normal@axis.T,1.e-9)).min(0)
    rim = center+lengths[:,None]*axis
    # Redistribute the fabric by arc length. With pure polar spacing all
    # the extra perimeter on a long stride lands on the two side panels.
    closed = np.vstack([rim,rim[0]])
    arc = np.r_[0,np.cumsum(np.linalg.norm(np.diff(closed,axis=0),axis=1))]
    knots = .23*arc[:-1] + .77*np.arange(N)*arc[-1]/N
    return np.stack([np.interp(knots,arc,p) for p in closed.T],axis=1)


def panels(hulls, feet):
    theta = np.arange(N)*TAU/N
    circle = np.stack((np.cos(theta),np.sin(theta)),1)
    contours = []
    for i, cloud in enumerate(hulls):
        x,y,z = cloud.T
        rows = []
        for h in LEVELS:
            # At the opening the hull contains skin. Extrapolate from the
            # first fully clothed cross-section instead of following toes.
            level = max(h,.279)
            section = cloud[(x>-.32)&(abs(z-level)<.022),:2]
            points = [section]
            if h<.448:
                for loc,rot,knee in feet:
                    frac = np.clip((h-loc[i,2])/(knee[i,2]-loc[i,2]),0,1)
                    center = loc[i,:2]*(1-frac)+knee[i,:2]*frac
                    points.append(center+circle*[.097,.10])
                    heel = loc[i]+rot[i]@np.array([0,.070,.020])
                    if h<.32 and heel[2]>.155:
                        points.append(heel[:2]+circle*[.074,.062])
            rows.append(polar_contour(np.vstack(points),theta))
        contours.append(rows)
    xy = np.array(contours)
    # Smooth the profile independently of the feet, more near the free edge.
    low = np.linspace(0,1,len(LEVELS))[None,:,None]
    xy = .68*cyclic(xy,.80) + .32*cyclic(xy,1.66)
    xy = gaussian_filter1d(xy, .61, axis=1, mode="nearest")
    center = xy.mean(2, keepdims=True)
    xy = center+(xy-center)*(1+.008*low[...,None])
    xy[:,-1] = .63*xy[:,-1] + .37*xy[:,-2]
    # Lift the free edge slightly on the trailing side of the stride.
    depth = np.ptp(xy[:,-1,:,1],axis=1)
    stride = np.clip((depth-.44)/.41,0,1)
    height = np.broadcast_to(LEVELS[None,:,None],xy.shape[:3]).copy()
    edge = (.177 + .013*np.cos(5*theta+.2) + .008*np.sin(3*theta-.9)
            + .021*stride[:,None] + .022*np.sin(theta)[None,:]
            + .026*stride[:,None]*np.cos(theta)[None,:]**2)
    rise = np.array([max(loc[i,2] for loc,_,_ in feet) for i in range(F)])
    edge += (smooth((rise-.108)/.065)*.063)[:,None] * smooth((np.sin(theta)+.02)/.84)[None]
    height += (low**5)*(edge[:,None,:]-LEVELS[-1])
    return np.concatenate([xy,height[...,None]],3)


def weave(grid):
    # Bilinear skin weights over a periodic lattice.
    yy,xx = np.meshgrid(np.linspace(0,len(LEVELS)-1,V),np.arange(U)*N/U,indexing="ij")
    i = np.minimum(yy.astype(int),len(LEVELS)-2)
    j = xx.astype(int)
    a,b = yy-i, xx-j
    ids = np.stack([i*N+j,i*N+(j+1)%N,(i+1)*N+j,(i+1)*N+(j+1)%N],2)
    w = np.stack([(1-a)*(1-b),(1-a)*b,a*(1-b),a*b],2)
    base = (grid.reshape(F,-1,3)[:,ids]*w[None,...,None]).sum(3)
    # Small, continuous longitudinal folds. The measured profile controls
    # overall volume, with no phase-dependent stretching of the UVs.
    theta = np.arange(U)*TAU/U
    t = (yy/(len(LEVELS)-1))
    angle = theta + .067*t + .019*np.sin(4*theta)
    fold = (.015*np.sin(9*angle+.3)+.008*np.sin(16*angle+1.6)+.004*np.cos(21*angle))
    radial = np.stack((np.cos(theta),np.sin(theta),np.zeros(U)),axis=1)
    detail = (fold*smooth((t+.04)/.28))[...,None]*radial[None]
    return base+detail,ids,w


def tint_atlas(cycle, orbit, elevation, hulls, surfaces, original, frame):
    from scipy.ndimage import maximum_filter
    # The left half preserves every original body UV. Bake the new panels to
    # the right half once. Texture coordinates travel with the fabric.
    image = np.zeros((1024,2048,3),np.uint8)
    image[:,:1024] = original
    image[:,1024:] = [77,65,57]
    image[943:1005,1140:1240] = [62,54,49]
    h, width = 576, 992
    yy,xx = np.meshgrid(np.linspace(0,V-1,h), np.arange(width)*U/width,indexing="ij")
    cloth = surfaces[frame]
    # Sample colour slightly inside the open edge to exclude toes and the floor.
    yy = yy - 1.8*smooth((yy/(V-1)-.79)/.21)
    uv = np.stack((yy,xx))
    pos = np.stack([map_coordinates(cloth[...,k],uv,order=1,mode="grid-wrap")
                    for k in range(3)],axis=-1)
    tangent = np.roll(pos,-1,1)-np.roll(pos,1,1)
    normal = np.cross(np.gradient(pos,axis=0),tangent)
    normal /= np.maximum(np.linalg.norm(normal,axis=-1,keepdims=True),1.e-9)
    # Use the macro normal for view selection so pleats do not cause striping.
    normal = cyclic(normal,13,axis=1)
    normal /= np.maximum(np.linalg.norm(normal,axis=-1,keepdims=True),1.e-9)
    pts = (pos/ orbit.meters_per_pixel).reshape(-1,3).astype(np.float32)
    n = normal.reshape(-1,3).astype(np.float32)
    acc = np.zeros_like(pts)
    weights = np.zeros(len(pts))
    for d in range(orbit.directions):
        basis = orbit.basis(d,elevation)
        facing = n @ basis[2]
        ids = np.where(facing>.25)[0]
        if not len(ids):
            continue
        sx,sy,sz = (hulls[frame]/orbit.meters_per_pixel @ basis.T).T
        depth = np.full((orbit.canvas_size,orbit.canvas_size),-999.)
        np.maximum.at(depth,(np.rint(sy+orbit.anchor[1]).astype(int),
                             np.rint(sx+orbit.anchor[0]).astype(int)),sz)
        depth = maximum_filter(depth,size=5)
        x,y,z = (pts[ids] @ basis.T).T
        x += orbit.anchor[0]
        y += orbit.anchor[1]
        occlusion = depth[np.rint(y).astype(int),np.rint(x).astype(int)]-z
        weight = (facing[ids]**8)*np.exp(-np.clip(occlusion-3,0,20)*.77)
        with Image.open(source_file(cycle,frame,d,True)) as pic:
            rgba = np.asarray(pic)
        pixel = np.stack([(y+.5)*4-.5,(x+.5)*4-.5])
        rgb = np.stack([map_coordinates(c,pixel,order=1,mode="nearest")
                        for c in rgba.transpose(2,0,1)],axis=1)
        weight *= rgb[:,3]/255
        acc[ids] += rgb[:,:3]*weight[:,None]
        weights[ids] += weight
    colour = (acc/np.maximum(weights[:,None],1.e-12)).reshape(h,width,3)
    weak = weights.reshape(h,width)<1.e-8
    if weak.any():
        from scipy.ndimage import distance_transform_edt
        iy,ix = distance_transform_edt(weak,return_distances=False,return_indices=True)
        colour[weak] = colour[iy[weak],ix[weak]]
    lum = colour@np.array([.299,.587,.114])
    # Suppress the dark floor leaking through the hem in oblique projections.
    mix = smooth((yy/(V-1)-.68)/.29)*smooth((86-lum)/60)
    colour += mix[...,None]*(np.array([104,92,81])-colour)*.66
    # Avoid a seam where the cylindrical map wraps.
    pixels = Image.fromarray(colour.clip(0,255).astype(np.uint8))
    enlarged = np.asarray(pixels.resize((width,802),Image.Resampling.BICUBIC))
    image[96:898,1024:] = np.pad(enlarged,((0,0),(16,16),(0,0)),mode="wrap")
    image[0:96,1024:] = image[96,1024:]
    image[898:927,1024:] = image[897,1024:]
    return image


def zipper(a,b):
    # The upper and lower boundaries are wound in the same angular order.
    # A monotone shortest path minimises diagonal length across the seam.
    n,m = len(a),len(b)
    score = np.full((n+1,m+1),np.inf)
    score[0,0] = 0
    prev = np.zeros_like(score,bool)
    for i in range(n+1):
        for j in range(m+1):
            if i+j==0:
                continue
            cost = np.sum((a[i%n]-b[j%m])**2)
            step = j==0 or (i>0 and score[i-1,j]<score[i,j-1])
            score[i,j] = cost+(score[i-1,j] if step else score[i,j-1])
            prev[i,j] = step
    result = []
    i,j = n,m
    while i+j:
        if prev[i,j]:
            result.append((i-1,n+1+j,i))
            i -= 1
        else:
            result.append((i,n+1+j-1,n+1+j))
            j -= 1
    return np.array(result).reshape(-1,3)


class Surface:
    def __init__(self):
        self.parts = []
        self.faces = []
        self.count = 0

    def append(self,points,tex,ids,w,tri):
        self.parts.append((points,tex,ids,w))
        self.faces.append(np.asarray(tri)+self.count)
        self.count += len(points)

    def cut(self,points,tex,ids,w,tri,keep):
        part = tri[keep]
        keys,local = np.unique(part,return_inverse=True)
        self.append(points[keys],tex[keys],ids[keys],w[keys],local.reshape(-1,3))

    def strips(self,p,tex,ids,w,flip=False):
        rows,cols = p.shape[:2]
        ix = np.arange(rows*cols).reshape(rows,cols)
        a,b = ix[:-1,:-1],ix[1:,:-1]
        tri = np.stack([a,b,b+1,a,b+1,a+1],axis=2).reshape(-1,3)
        if flip:
            tri = tri[:,::-1]
        self.append(p.reshape(-1,3),tex.reshape(-1,2),ids.reshape(-1,4),w.reshape(-1,4),tri)

    def pack(self,atlas,path):
        pos,tex,ids,w = [np.concatenate(a) for a in zip(*self.parts)]
        faces = np.vstack(self.faces)
        unique, inv = np.unique(pos,axis=0,return_inverse=True)
        welded = trimesh.Trimesh(unique,inv[faces],process=False)
        normals = welded.vertex_normals[inv]
        material = trimesh.visual.material.PBRMaterial(name="Priest linen",baseColorTexture=Image.fromarray(atlas),
                                                      metallicFactor=0,roughnessFactor=.92)
        visual = trimesh.visual.texture.TextureVisuals(uv=tex*[1,-1]+[0,1],material=material)
        mesh = trimesh.Trimesh(pos@TO_GLTF.T,faces,vertex_normals=normals@TO_GLTF.T,visual=visual,process=False)
        mesh.export(path)
        if not np.allclose(read_mesh(path)[0],pos,atol=1.e-6):
            raise ValueError("Vertex order changed during packing")
        print("Mesh",len(faces),"faces, watertight",welded.is_watertight,"oriented",welded.is_winding_consistent)
        return ids,w


def close_loop(arr):
    return np.concatenate([arr,arr[:,:1]],axis=1)


def attach(surface, v, idx, wt, ring, new_pos, new_idx, new_w, tex_a, tex_b, mirror=False):
    a,b = v[ring],new_pos
    start = np.argmin(np.linalg.norm(a-b[0],axis=1))
    ring = np.roll(ring,-start)
    a = v[ring]
    tri = zipper(a,b)
    ii = np.r_[ring,ring[:1]]
    jj = np.r_[np.arange(len(b)),0]
    points = np.concatenate((v[ii],b[jj]))
    coords = np.concatenate((tex_a,tex_b))
    surface.append(points,coords,np.concatenate((idx[ii],new_idx[jj])),
                   np.concatenate((wt[ii],new_w[jj])),tri[:,::-1] if mirror else tri)


def solid(surface,base,ids,w,uv):
    # A shallow inset and hidden closure keep the opening dark and the rim solid.
    seq = np.arange(V-1,10,-1)
    inner = base[seq].copy()
    a = np.arange(U)*TAU/U
    d = np.stack((np.cos(a),np.sin(a),np.zeros(U)),axis=1)
    inner -= d[None]*(.009+.008*np.arange(len(seq))[:,None,None]/len(seq))
    inner[0,:,2] += .004
    geom = np.concatenate((base,inner))
    tags = np.concatenate((ids,ids[seq]))
    influence = np.concatenate((w,w[seq]))
    uv_dark = np.tile([1190/2048,968/1024],(len(seq),U+1,1))
    # Keep the transition stripe in the original yarn colours.
    surface.strips(close_loop(base),uv,close_loop(ids),close_loop(w))
    inside = np.concatenate((base[-1:],inner))
    surface.strips(close_loop(inside),np.concatenate((uv_dark[:1],uv_dark)),
                   close_loop(tags[V-1:]),close_loop(influence[V-1:]))
    ring = geom[-1]
    inds = tags[-1]
    last = influence[-1]
    center = ring.mean(0)
    centre_ids = ids[seq[-1],::(U//4),0]
    tri = np.array([[j,U,(j+1)%U] for j in range(U)])
    surface.append(np.vstack([ring,center]),uv_dark[-1],np.vstack([inds,centre_ids]),
                   np.vstack([last,np.full(4,.25)]),tri)



def waist(grid, seam, moving):
    # The upper row follows the existing belt under its original skinning,
    # including the turn of the pelvis. Lower rows progressively lose its twist.
    a = np.arctan2(seam[:,1]+.018,seam[:,0])
    theta = np.arange(N)*TAU/N
    w = np.exp(55*(np.cos(a[:,None]-theta)-1))
    w /= w.sum(0)
    band = np.einsum("nk,fnj->fkj",w,moving)
    top = band.copy()
    top[:,:,2] -= .073
    top[:,:,:2] += np.stack([np.cos(theta),np.sin(theta)],1)[None]*.005
    top[:,:,2] = cyclic(top[:,:,2],1.3,1)
    delta = top-grid[:,0]
    grid[:,0] = top
    grid[:,1] += .68*delta
    grid[:,2] += .32*delta
    grid[:,3] += .08*delta
    return grid


def match_belt(atlas,tex,ring,base,first,v):
    # Match the colours on the actual cut without reprojecting the torso.
    start = np.argmin(np.linalg.norm(v[ring]-base[0,0],axis=1))
    old = np.roll(ring,-start)
    xy = np.rint(tex[first[old]]*[2048,1024]).astype(int)
    border = atlas[xy[:,1].clip(0,1023),xy[:,0].clip(0,1023)].astype(float)
    border = cyclic(border,.67)
    x = (np.arange(1024)-16)/992*len(ring)
    left = np.stack([np.interp(x,np.arange(len(ring)),c,period=len(ring)) for c in border.T],axis=1)
    # Let the old weave meet the new panel across a short transition zone.
    t = smooth((np.arange(280)-24)/178)[:,None,None]
    atlas[:280,1024:] = left[None]*(1-t)+atlas[:280,1024:]*t


def ankle_patch(atlas,tex,v,first,ankle,ring):
    # Continue the donor foot colours along the stitched edge. Both feet
    # share the same strip, mirrored with the geometry. The top is shaded
    # inside the opening, including when a heel lifts off the ground.
    start = np.argmin(np.linalg.norm(v[ankle]-ring[0],axis=1))
    seam = np.roll(ankle,-start)
    x,y = (tex[first[seam]]*[2048,1024]-.5).T
    border = np.column_stack([map_coordinates(c,[y,x],order=1,mode="nearest")
                              for c in atlas.transpose(2,0,1)]).astype(float)
    cols = (np.arange(768)-16)/736*len(seam)
    row = np.stack([np.interp(cols,np.arange(len(seam)),c,period=len(seam))
                    for c in border.T],axis=1)
    t = np.arange(88)[:,None,None]
    mix = smooth((t-8)/28)
    colour = (1-mix)*row + mix*(cyclic(row,23)*.3+[94,69,55])
    atlas[936:,1280:] = colour*(1-.63*smooth((t-25)/49))
    def band(n,y):
        return np.column_stack((np.linspace(1296.5,2032.5,n+1)/2048,np.full(n+1,y/1024)))
    return band(len(seam),944.5), band(len(ring),970.5)


def build(cycle, source, output, frame):
    model = source/"priest-rig.glb"
    fit = json.loads((source/"fit.json").read_bytes())
    if fit["model_sha256"]!=sha256(model) or fit["frames"]!=F:
        raise ValueError("Unexpected walk")
    orbit = Orbit(**json.loads((cycle/"cycle-input.json").read_bytes())["preset"])
    hulls = [np.load(cycle/f"aligned/{i:02}.npz")["v"] for i in range(F)]
    tree,buf = read_glb(model)
    raw,_,faces,tex,original = read_mesh(model)
    v,first,inv = np.unique(raw,axis=0,return_index=True,return_inverse=True)
    tri = inv[faces]
    x,y,z = v.T
    attrs = tree["meshes"][0]["primitives"][0]["attributes"]
    ids0 = accessor(tree,buf,attrs["JOINTS_0"]).astype(int)
    wt0 = accessor(tree,buf,attrs["WEIGHTS_0"]).astype(float)
    upper = np.any((z[tri]>.860)|(x[tri]<-.315),axis=1)
    foot = np.any((z[tri]<.077)&(x[tri]>.024),axis=1)
    belt = boundary(tri,upper)
    ankle = boundary(tri,foot)
    pivot, feet = foot_tracks(hulls,v[np.unique(tri[foot])])
    grid = panels(hulls,feet)
    R, off = joint_frames(tree,buf)
    aid = ids0[first[belt]]
    awt = wt0[first[belt]]
    moving = np.stack([((np.einsum("vkij,vj->vki",r[aid],v[belt])+o[aid])*awt[:,:,None]).sum(1)
                       for r,o in zip(R,off)])
    grid = waist(grid,v[belt],moving)
    poses,support,strength = weave(grid)
    atlas = tint_atlas(cycle,orbit,fit["elevation"],hulls,poses,original,frame)
    skin = tree["skins"][0]
    bind = np.linalg.inv(accessor(tree,buf,skin["inverseBindMatrices"]).reshape(-1,4,4).transpose(0,2,1))
    old_j = bind[:,:3,3]@TO_GLTF
    names0 = [tree["nodes"][j]["name"] for j in skin["joints"]]
    lengths = np.array([tree["nodes"][j]["extras"]["length_m"] for j in skin["joints"]])
    old_tip = old_j + (bind[:,:3,1]@TO_GLTF)*lengths[:,None]
    parent_map = {k:i for i,node in enumerate(tree["nodes"]) for k in node.get("children",[])}
    parent_ids = [skin["joints"].index(parent_map[j]) if parent_map.get(j) in skin["joints"] else -1
                  for j in skin["joints"]]
    old_pose = np.einsum("fjab,jb->fja",R,old_j)+off
    retained = sorted(set(range(22)) | set(ids0[faces[upper]].ravel().tolist()))
    remap = np.zeros(len(old_j),int)
    remap[retained] = np.arange(len(retained))
    ids0 = remap[ids0]
    names = [names0[i] for i in retained]
    parents = [parent_ids[i] for i in retained]
    joints = list(old_j[retained])
    tips = list(old_tip[retained])
    locations = list(old_pose[:,retained].transpose(1,0,2))
    rotations = list(R[:,retained].transpose(1,0,2,3))
    static = np.tile(np.eye(3),(F,1,1))
    def add(name,parent,origin,tail,path,matrix):
        names.append(name)
        parents.append(parent)
        joints.append(origin)
        tips.append(tail)
        locations.append(path)
        rotations.append(matrix)
        return len(names)-1

    surface = Surface()
    tex = tex*[.5,1]
    match_belt(atlas,tex,belt,poses[10],first,v)
    surface.cut(raw,tex,ids0,wt0,faces,upper)
    base = poses[10]
    base_control = len(names)
    for k in range(len(LEVELS)):
        for j in range(N):
            q = grid[10,k,j]
            add(f"Robe.{k:02}.{j:02}",0,q,q+[0,0,-.045],grid[:,k,j],static)
    ids = support+base_control
    uu = (1040.5+np.arange(U+1)/U*992)/2048
    vv = (96.5+np.linspace(0,801,V))/1024
    uv = np.stack(np.meshgrid(uu,vv),axis=2)
    top_uv = np.column_stack((np.linspace(uu[0],uu[-1],len(belt)+1),np.full(len(belt)+1,.02)))
    attach(surface,v,ids0[first],wt0[first],belt,base[0],ids[0],strength[0],top_uv,uv[0])
    solid(surface,base,ids,strength,uv)

    # Reuse the donor foot, including its original UV islands. Only the hidden
    # ankle extension needs new geometry. Each sole is rigid during toe-off.
    a = -np.arange(32)*TAU/32
    for s,(loc,rotation,knee) in enumerate(feet):
        side = 1 if s==0 else -1
        sign = [side,1,1]
        ankle_id,toe_id = (11,12) if s==0 else (19,20)
        origin = pivot*sign
        joints[ankle_id] = origin
        tips[ankle_id] = origin+[0,-.121,-.029]
        joints[toe_id] = tips[ankle_id]
        tips[toe_id] = origin+[0,-.18,-.045]
        locations[ankle_id] = loc
        rotations[ankle_id] = rotation
        locations[toe_id] = loc+rotation@(joints[toe_id]-origin)
        rotations[toe_id] = rotation
        cap = origin+[0,0,.26]
        target = loc+(knee-loc)*((.355-loc[:,2])/(knee[:,2]-loc[:,2]))[:,None]
        calf = add("Calf."+("L" if s==0 else "R"),ankle_id-1,cap,cap+[0,0,.07],target,static)
        foot_ids = np.zeros_like(ids0)
        foot_w = np.zeros_like(wt0)
        foot_ids[:,0] = ankle_id
        foot_w[:,0] = 1
        surface.cut(raw*sign,tex,foot_ids,foot_w,faces[:,::side],foot)
        ring = np.stack((side*.049*np.cos(a),.058*np.sin(a),np.full_like(a,.044)),axis=1)+origin
        rid = np.tile([ankle_id,calf,0,0],(len(a),1))
        rw = np.tile([1.,0,0,0],(len(a),1))
        if side>0:
            foot_uv, ankle_uv = ankle_patch(atlas,tex,v,first,ankle,ring)
        attach(surface,v*sign,foot_ids[first],foot_w[first],ankle,ring,rid,rw,
               foot_uv,ankle_uv,mirror=side<0)
        f = np.linspace(0,1,6)[:,None,None]
        tube = ring[None]*(1-f)+f*(cap+(ring-origin-[0,0,.044])*.95)[None]
        influence = np.tile(rw,(len(f),1,1))
        influence[:,:,1] = f[:,:,0]
        influence[:,:,0] = 1-f[:,:,0]
        calf_uv = np.tile(ankle_uv,(len(f),1,1))
        calf_uv[:,:,1] += smooth(f[:,:,0]*2.2)*42/1024
        surface.strips(close_loop(tube),calf_uv,
                       np.tile(rid[:1],(len(f),len(a)+1,1)),close_loop(influence),flip=side<0)
        lid = np.vstack((tube[-1],cap))
        lid_faces = np.array([[j,len(a),(j+1)%len(a)] for j in range(len(a))])
        surface.append(lid,np.tile(calf_uv[-1,0],(len(lid),1)),np.tile([calf,0,0,0],(len(lid),1)),
                       np.tile([1.,0.,0.,0.],(len(lid),1)),lid_faces[:,::side])

    poses = np.stack(locations,axis=1)
    world = np.stack(rotations,axis=1)
    relative = poses.copy()
    local = world.copy()
    parent_rot = world[:,parents[1:]].transpose(0,1,3,2)
    relative[:,1:] = (parent_rot @ (poses[:,1:]-poses[:,parents[1:]])[...,None])[...,0]
    local[:,1:] = parent_rot @ world[:,1:]
    if len(names)>256:
        raise ValueError("Too many joints for the byte joint indices")
    output.mkdir(exist_ok=True,parents=True)
    export = output/model.name
    with TemporaryDirectory(dir=output) as tmp:
        base_mesh = Path(tmp)/"robe.glb"
        indices,weights = surface.pack(atlas,base_mesh)
        stage = Path(tmp)/"raw.glb"
        write_rig(base_mesh,stage,names,parents,np.asarray(joints),np.asarray(tips),indices,
                  weights,local,poses[:,0],fit["frame_ms"],label="Priest",translations=relative)
        normalize(stage,export)
    write_json(output/"fit.json",dict(model_sha256=sha256(export),source_sha256=sha256(model),
               bones=names, frames=F, frame_ms=fit["frame_ms"],elevation=fit["elevation"],
               texture_phase=frame,robe_stations=N,robe_levels=len(LEVELS)))
    print("Exported",len(names),"bones",export)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cycle",type=Path)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--texture-phase",type=int,default=2)
    args = cli.parse_args()
    build(args.cycle,args.source,args.output,args.texture_phase)
