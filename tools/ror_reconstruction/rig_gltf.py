"""Read the indexed pilot mesh and add a real glTF skin without re-encoding its atlas."""
from io import BytesIO
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

# Game and Blender are Z-up. glTF is Y-up.
TO_GLTF = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64)
TYPES = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
DIMS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def read_glb(path):
    with Path(path).open("rb") as stream:
        magic, version, total, length, kind = struct.unpack("<4s4I", stream.read(20))
        if magic != b"glTF" or version != 2 or kind != 0x4E4F534A:
            raise ValueError(f"Expected a binary glTF 2.0 asset: {path}")
        tree = json.loads(stream.read(length))
        size, kind = struct.unpack("<II", stream.read(8))
        data = stream.read(size)
        if kind != 0x004E4942 or len(data) != size or stream.tell() != total:
            raise ValueError(f"Incomplete GLB: {path}")
    return tree, data


def accessor(tree, binary, index):
    info = tree["accessors"][index]
    view = tree["bufferViews"][info["bufferView"]]
    dtype, dims = np.dtype(TYPES[info["componentType"]]), DIMS[info["type"]]
    offset = view.get("byteOffset", 0) + info.get("byteOffset", 0)
    return np.ndarray((info["count"], dims), dtype, buffer=binary, offset=offset,
                      strides=(view.get("byteStride", dims * dtype.itemsize), dtype.itemsize))


def read_mesh(path):
    tree, binary = read_glb(path)
    mesh, = tree["meshes"]
    primitive, = mesh["primitives"]
    attr = primitive["attributes"]
    vertices = accessor(tree, binary, attr["POSITION"]) @ TO_GLTF
    normals = accessor(tree, binary, attr["NORMAL"]) @ TO_GLTF
    faces = accessor(tree, binary, primitive["indices"]).reshape(-1, 3).astype(np.int32)
    uv = accessor(tree, binary, attr["TEXCOORD_0"])
    mat = tree["materials"][primitive["material"]]["pbrMetallicRoughness"]
    image = tree["images"][tree["textures"][mat["baseColorTexture"]["index"]]["source"]]
    view = tree["bufferViews"][image["bufferView"]]
    start = view.get("byteOffset", 0)
    with Image.open(BytesIO(binary[start:start + view["byteLength"]])) as tex:
        color = np.asarray(tex.convert("RGB"))
    return vertices.astype(np.float32), normals.astype(np.float32), faces, uv, color


def write_rig(source, destination, names, parents, joints, tips, indices, weights, local_rotation,
              root_positions, frame_ms, *, label="Villager", translations=None):
    tree, original = read_glb(source)
    binary = bytearray(original)
    mesh, = tree["meshes"]
    primitive, = mesh["primitives"]

    def add(values, kind, component=5126, bounds=False, target=None):
        data = np.ascontiguousarray(values, dtype=TYPES[component])
        view = {"buffer": 0, "byteOffset": len(binary), "byteLength": data.nbytes}
        if target is not None:
            view["target"] = target
        entry = {"bufferView": len(tree["bufferViews"]), "componentType": component,
                 "type": kind, "count": len(data)}
        if bounds:
            flat = data.reshape(len(data), -1)
            entry.update(min=flat.min(axis=0).tolist(), max=flat.max(axis=0).tolist())
        binary.extend(data.tobytes())
        binary.extend(bytes((-len(binary)) % 4))
        tree["bufferViews"].append(view)
        tree["accessors"].append(entry)
        return len(tree["accessors"]) - 1

    primitive["attributes"]["JOINTS_0"] = add(indices, "VEC4", 5121, target=34962)
    primitive["attributes"]["WEIGHTS_0"] = add(weights, "VEC4", target=34962)
    lengths = np.linalg.norm(tips - joints, axis=1)
    bone_y = tips - joints
    bone_y /= lengths[:, None]
    ref = np.tile([1., 0, 0], (len(names), 1))
    ref[np.abs(bone_y[:, 0]) > 0.88] = [0, 1., 0]
    bone_z = np.cross(ref, bone_y)
    bone_z /= np.linalg.norm(bone_z, axis=1, keepdims=True)
    orient = np.stack((np.cross(bone_y, bone_z), bone_y, bone_z), axis=2)
    binds = np.tile(np.eye(4), (len(names), 1, 1))
    binds[:, :3, :3] = TO_GLTF @ orient
    binds[:, :3, 3] = joints @ TO_GLTF.T
    nodes = [{"name": label, "children": [1, 2]},
             {"name": label+" skin", "mesh": 0, "skin": 0}]
    for j, name in enumerate(names):
        parent = parents[j]
        relative = binds[j] if parent < 0 else np.linalg.solve(binds[parent], binds[j])
        children = [i + 2 for i, p in enumerate(parents) if p == j]
        node = {"name": name, "extras": {"length_m": float(lengths[j])}, "translation": relative[:3, 3].tolist(),
                "rotation": Rotation.from_matrix(relative[:3, :3]).as_quat().tolist()}
        if children:
            node["children"] = children
        nodes.append(node)
    tree["nodes"] = nodes
    tree["scenes"] = [{"name": label, "nodes": [0]}]
    tree["scene"] = 0
    tree["skins"] = [{"name": label+" skeleton", "skeleton": 2,
                      "joints": list(range(2, 2 + len(names))),
                      "inverseBindMatrices": add(np.linalg.inv(binds).transpose(0, 2, 1), "MAT4")}]
    mesh["name"] = label
    times = np.arange(len(root_positions) + 1, dtype=np.float32) * np.float32(frame_ms / 1000)
    timeline = add(times, "SCALAR", bounds=True)
    clip = {"name": "Walk", "channels": [], "samplers": []}

    def channel(joint, prop, data, kind):
        data = np.concatenate((data, data[:1]), axis=0)
        if prop == "rotation":
            for i in range(1, len(data)):
                if np.dot(data[i - 1], data[i]) < 0:
                    data[i] *= -1
        output = add(data, kind)
        clip["channels"].append({"sampler": len(clip["samplers"]),
                                 "target": {"node": joint + 2, "path": prop}})
        clip["samplers"].append({"input": timeline, "output": output, "interpolation": "LINEAR"})

    channel(0, "translation", root_positions @ TO_GLTF.T, "VEC3")
    for j, parent in enumerate(parents):
        base = TO_GLTF if parent < 0 else orient[parent].T
        if translations is not None and parent >= 0:
            channel(j, "translation", translations[:, j] @ orient[parent], "VEC3")
        rot = base @ local_rotation[:, j] @ orient[j]
        channel(j, "rotation", Rotation.from_matrix(rot).as_quat(), "VEC4")
    tree["animations"] = [clip]
    save_glb(tree, binary, destination)


def save_glb(tree, binary, destination):
    tree["buffers"] = [{"byteLength": len(binary)}]
    header = json.dumps(tree, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    header += b" " * ((-len(header)) % 4)
    content = (struct.pack("<4s4I", b"glTF", 2, 28 + len(header) + len(binary), len(header), 0x4E4F534A)
               + header + struct.pack("<II", len(binary), 0x004E4942) + binary)
    Path(destination).write_bytes(content)


def joint_frames(tree, data):
    skin, = tree["skins"]
    clip, = tree["animations"]
    joints = skin["joints"]
    parents = {child:parent for parent,node in enumerate(tree["nodes"]) for child in node.get("children",[])}
    samplers = { (c["target"]["node"],c["target"]["path"]): clip["samplers"][c["sampler"]]
                 for c in clip["channels"]}
    count = len(accessor(tree,data,clip["samplers"][0]["input"]))-1
    global_ = {}
    for j in joints:
        node=tree["nodes"][j]
        transform=np.tile(np.eye(4),(count,1,1))
        transform[:,:3,3]=node["translation"]
        key=(j,"translation")
        if key in samplers:
            transform[:,:3,3]=accessor(tree,data,samplers[key]["output"])[:-1]
        rotation=accessor(tree,data,samplers[j,"rotation"]["output"])[:-1]
        transform[:,:3,:3]=Rotation.from_quat(rotation).as_matrix()
        parent=parents.get(j)
        global_[j]=global_[parent]@transform if parent in global_ else transform
    bind_inv=accessor(tree,data,skin["inverseBindMatrices"]).reshape(-1,4,4).transpose(0,2,1)
    tx=np.stack([global_[j] for j in joints],axis=1)@bind_inv[None]
    return (TO_GLTF.T@tx[:,:,:3,:3]@TO_GLTF).astype(np.float32), (tx[:,:,:3,3]@TO_GLTF).astype(np.float32)
