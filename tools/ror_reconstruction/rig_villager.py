"""Anatomical landmarks and skin binding for the reconstructed unarmed villager (metres, Z up)."""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components, dijkstra

NAMES = ["Hips", "Spine", "Chest", "Neck", "Head"]
PARENTS = [-1, 0, 1, 2, 3]
for side in ("L", "R"):
    for name, parent in (("Clavicle", "Chest"), ("UpperArm", "Clavicle"), ("Forearm", "UpperArm"),
                         ("Hand", "Forearm"), ("Thigh", "Hips"), ("Shin", "Thigh"),
                         ("Foot", "Shin"), ("Toe", "Foot")):
        PARENTS.append(NAMES.index(parent if parent in ("Chest", "Hips") else parent+"."+side))
        NAMES.append(name+"."+side)
for side in ("L", "R"):
    for panel in ("Front", "Back"):
        PARENTS.append(0)
        NAMES.append(f"Skirt{panel}.{side}")
INDEX = {name: i for i, name in enumerate(NAMES)}
PARENTS = np.asarray(PARENTS)


def middle(points):
    if not len(points):
        raise ValueError("Anatomical section contains no surface samples")
    return np.mean(np.quantile(points, [0.07, 0.93], axis=0), axis=0)


def observe(p, c):
    z = p[:, 2]
    dz = np.quantile(z, 0.9997) - 1.72
    rgb = c.astype(float)
    blue = (rgb[:, 2] > 1.10 * rgb[:, 0]) & (rgb[:, 2] > 1.10 * rgb[:, 1])
    cx = np.median(p[(z > .78+dz) & (z < .94+dz) & blue, 0])
    def section(height, mask):
        band = mask & (np.abs(z-height) < .024)
        xy = middle(p[band, :2])
        return np.r_[xy, height]

    core = np.abs(p[:, 0]-cx) < .145
    nodes = {}
    tips = {}
    for name, h in (("Hips",.915), ("Spine",1.046), ("Chest",1.195),
                    ("Neck",1.434), ("Head",1.505)):
        nodes[name] = section(h+dz, core)
    tips["Head"] = section(1.688+dz, core)
    for name, nxt in (("Hips","Spine"), ("Spine","Chest"), ("Chest","Neck"), ("Neck","Head")):
        tips[name] = nodes[nxt]
    for side, sign in (("L",1),("R",-1)):
        def key(n):
            return n+"."+side
        outward = sign * (p[:, 0]-cx)
        limb = (outward > .172) & ~blue
        def arm_at(height):
            slab = p[limb & (np.abs(z-height)<.026)]
            edge = np.quantile(sign*slab[:, 0], .97)
            selected = slab[sign*slab[:, 0] > edge-.107]
            return np.r_[middle(selected[:, :2]), height]
        fingers = limb & (outward>.205) & (z>.60+dz) & (z<.86+dz)
        tip_z = np.quantile(z[fingers], .018) + .008
        wrist = arm_at(tip_z+.154)
        shoulder_z = 1.363+dz
        shoulder = section(shoulder_z, np.abs(outward-.200)<.044)
        shoulder[0] = cx+sign*.199
        collar = nodes["Neck"]*.28 + nodes["Chest"]*.72
        collar[0] += sign*.042
        collar[2] = shoulder_z+.018
        elbow = arm_at(shoulder_z - .51*(shoulder_z-wrist[2]))
        for name, value in (("Clavicle",collar),("UpperArm",shoulder),("Forearm",elbow),("Hand",wrist)):
            nodes[key(name)] = value
        tips[key("Clavicle")], tips[key("UpperArm")], tips[key("Forearm")] = shoulder, elbow, wrist
        tips[key("Hand")] = arm_at(tip_z+.009)

        leg = (sign*p[:, 0] > .013) & (z < .57) & ~blue
        low = np.quantile(z[leg], .001)
        foot = p[leg & (z < low+.245)]
        toe_y = np.quantile(foot[foot[:, 2]<low+.115, 1], .016)
        yy = np.arange(.025, .172, .017) + toe_y
        sole = []
        for y in yy:
            near = foot[np.abs(foot[:, 1]-y)<.014, 2]
            sole.append(np.quantile(near, .075) if len(near)>7 else np.nan)
        sole = np.asarray(sole)
        valid = np.isfinite(sole) & (sole<low+.16)
        slope = np.polyfit(yy[valid], sole[valid], 1)[0] if valid.sum()>=3 else 0
        angle = np.arctan(np.clip(slope, -.50, 2.3))
        back = np.array([0, np.cos(angle), np.sin(angle)])
        up = np.array([0, -np.sin(angle), np.cos(angle)])
        toe_points = foot[(foot[:, 1]<toe_y+.05) & (foot[:, 2]<low+.115)]
        toe_end = np.array([np.median(toe_points[:, 0]), toe_y+.011, np.quantile(toe_points[:, 2], .32)])
        ball = toe_end + .052*back
        ankle = ball + .142*back + .066*up
        ankle[0] = section(max(.105, ankle[2]+.025), leg)[0]
        knee_z = .453 + .40 * (ankle[2]-.11) + .35*dz
        lower = section(.335, leg)
        upper = section(.404, leg)
        knee = upper + np.clip((knee_z-.404)/.069, 0, 1.6)*(upper-lower)
        knee[2] = knee_z
        hip = nodes["Hips"].copy()
        hip += [sign*.099, .14*(knee[1]-hip[1]), -.052]
        for name, value in (("Thigh",hip),("Shin",knee),("Foot",ankle),("Toe",ball)):
            nodes[key(name)] = value
        tips[key("Thigh")], tips[key("Shin")], tips[key("Foot")], tips[key("Toe")] = knee, ankle, ball, toe_end
        for panel, fb in (("Front",-1),("Back",1)):
            name = key("Skirt"+panel)
            pivot = nodes["Hips"].copy() + [sign*.083, fb*.065, .012]
            cloth = p[blue & (z>.40) & (z<.66+dz) & (outward>0)]
            direction = sign*(cloth[:, 0]-cx) + fb*(cloth[:, 1]-nodes["Hips"][1])
            edge = cloth[direction>np.quantile(direction,.52)]
            hem = edge[edge[:, 2] < np.quantile(edge[:, 2], .31)]
            nodes[name], tips[name] = pivot, np.median(hem, axis=0)
    return np.array([nodes[n] for n in NAMES]), np.array([tips[n] for n in NAMES])


def smoothstep(a, b, x):
    u = np.clip((x-a)/(b-a), 0, 1)
    return u*u*(3-2*u)


def chain(p, joints, end, widths):
    """Blend adjacent rigid segments smoothly across each hinge."""
    poly = np.vstack((joints,end))
    lines = np.diff(poly,axis=0)
    length = np.linalg.norm(lines,axis=1)
    t = np.clip(np.einsum("nsk,sk->ns",p[:,None]-poly[:-1], lines)/(length*length),0,1)
    distance = np.linalg.norm(p[:,None]-poly[:-1]-t[:,:,None]*lines,axis=2)
    which = distance.argmin(axis=1)
    stations = np.r_[0,np.cumsum(length)]
    s = stations[which]+t[np.arange(len(p)),which]*length[which]
    trans = [smoothstep(stations[i]-w,stations[i]+w,s) for i,w in enumerate(widths,1)]
    return np.stack([np.ones(len(p)),*trans],axis=1)-np.stack([*trans,np.zeros(len(p))],axis=1)


def bind_weights(vertices, faces, uv, image, joints, tips):
    p, inverse = np.unique(vertices.round(6), axis=0, return_inverse=True)
    t = inverse[faces]
    edges = np.unique(np.sort(np.concatenate([t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]]),axis=1),axis=0)
    edges = np.vstack((edges,edges[:,::-1]))
    lengths = np.linalg.norm(p[edges[:,0]] - p[edges[:,1]],axis=1).clip(1e-6)
    graph = sparse.csr_matrix((lengths,edges.T),shape=(len(p),len(p)))
    tex = np.rint(uv * [image.shape[1]-1,image.shape[0]-1]).astype(int)
    rgb = image[tex[:,1].clip(0,image.shape[0]-1),tex[:,0].clip(0,image.shape[1]-1)].astype(float)
    blue = smoothstep(.5,14,rgb[:,2]-np.maximum(rgb[:,0],rgb[:,1]))
    blue = np.bincount(inverse,weights=blue)/np.bincount(inverse)
    z = p[:,2]
    center = joints[0]
    upper = np.zeros((len(p),len(NAMES)))
    arms = np.zeros((len(p),len(NAMES)))
    lower = np.zeros((len(p),len(NAMES)))
    cloth = np.zeros((len(p),len(NAMES)))
    upper[:,:5] = chain(p,joints[:5],tips[4],[.10,.10,.060,.038])
    cut = joints[2,2]-.109
    below = np.flatnonzero(z<cut)
    _, components = connected_components(graph[below][:,below],directed=False)
    trunk = np.bincount(components).argmax()
    core_dist = dijkstra(graph,indices=below[components==trunk],min_only=True,directed=False)
    arm_share = np.zeros(len(p))
    for side,sign in (("L",1),("R",-1)):
        def ids(names):
            return [INDEX[n+"."+side] for n in names]
        a = ids(("Clavicle","UpperArm","Forearm","Hand"))
        near = np.linalg.norm(p[below]-joints[a[-1]],axis=1).argmin()
        group = components[near]
        if group==trunk:
            raise ValueError("Bind pose hand touches the trunk below the weight partition")
        limb_dist = dijkstra(graph,indices=below[components==group],min_only=True,directed=False)
        finite = np.isfinite(core_dist) & np.isfinite(limb_dist)
        delta = np.zeros(len(p))
        np.subtract(core_dist,limb_dist,out=delta,where=finite)
        share = smoothstep(-.075,.075,delta) * (1-smoothstep(1.40,1.49,z))
        share[below] = components==group
        share *= smoothstep(-.02,.08,sign*(p[:,0]-center[0]))
        arms[:,a] = share[:,None]*chain(p,joints[a],tips[a[-1]],[.095,.072,.052])
        arm_share += share
        leg = ids(("Thigh","Shin","Foot","Toe"))
        lateral = smoothstep(-.030,.030,sign*(p[:,0]-.003))
        lower[:,leg] = lateral[:,None]*chain(p,joints[leg],tips[leg[-1]],[.087,.053,.036])
        for panel,fb in (("Front",-1),("Back",1)):
            col = INDEX["Skirt"+panel+"."+side]
            w = smoothstep(-.105,.105,sign*(p[:,0]-center[0]))*smoothstep(-.12,.12,fb*(p[:,1]-center[1]))
            cloth[:,col] = w
    cloth_share = np.maximum(blue,smoothstep(.53,.69,z)) * (1-smoothstep(.935,1.04,z))
    legs_share = (1-cloth_share) * (1-smoothstep(.61,.86,z))
    swing = (1-smoothstep(.59,.96,z))[:,None]
    cloth = swing*cloth + (1-swing)*upper
    body = upper*(1-cloth_share-legs_share)[:,None] + cloth*cloth_share[:,None] + lower*legs_share[:,None]
    weights = arms + body*(1-arm_share.clip(0,1))[:,None]
    # Surface diffusion across welded position indices also keeps both sides of UV seams identical.
    avg = graph.copy()
    avg.data = 1/avg.data.clip(.004)
    avg = sparse.diags(1/np.asarray(avg.sum(axis=1)).ravel().clip(1e-8)) @ avg
    for _ in range(5):
        weights = .55*weights + .45*(avg @ weights)
    weights = weights[inverse].clip(0)
    indices = np.argsort(weights,axis=1)[:,-4:][:,::-1].copy()
    weights = np.take_along_axis(weights,indices,axis=1)
    weights /= weights.sum(axis=1,keepdims=True)
    return indices.astype(np.uint8),weights.astype(np.float32)
