"""
Writes the shapes of a compiled MuJoCo model to a USD stage: one Xform per body, named
after the body, holding a mesh per geom in the body's frame, coloured as in MuJoCo.

usage: export_usd.py <model.mjb> <output.usda>
"""
import sys

import mujoco
import numpy as np
from pxr import Gf, Sdf, Tf, Usd, UsdGeom, Vt

model = mujoco.MjModel.from_binary_path(sys.argv[1])
stage = Usd.Stage.CreateNew(sys.argv[2])
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
root = UsdGeom.Xform.Define(stage, "/Recorded")
stage.SetDefaultPrim(root.GetPrim())


def body_path(body):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body) or ("world" if body == 0 else f"body_{body}")
    return f"/Recorded/{Tf.MakeValidIdentifier(name)}"


def box_mesh(half):
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half
    faces = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    return corners, faces


def sphere_mesh(radius, rings=10, segments=16):
    points, faces = [], []
    for i in range(rings + 1):
        theta = np.pi * i / rings
        for j in range(segments):
            phi = 2 * np.pi * j / segments
            points.append([radius * np.sin(theta) * np.cos(phi), radius * np.sin(theta) * np.sin(phi), radius * np.cos(theta)])
    for i in range(rings):
        for j in range(segments):
            a, b = i * segments + j, i * segments + (j + 1) % segments
            faces.append([a, b, b + segments, a + segments])
    return np.array(points), faces


def cylinder_mesh(radius, half_height, segments=20):
    points = [[radius * np.cos(2 * np.pi * j / segments), radius * np.sin(2 * np.pi * j / segments), z] for z in (-half_height, half_height) for j in range(segments)]
    faces = [[j, (j + 1) % segments, (j + 1) % segments + segments, j + segments] for j in range(segments)]
    faces += [list(range(segments))[::-1], list(range(segments, 2 * segments))]
    return np.array(points), faces


for body in range(model.nbody):
    visual_only = any(model.geom_contype[g] == 0 for g in range(model.ngeom) if model.geom_bodyid[g] == body)
    xform = UsdGeom.Xform.Define(stage, body_path(body))
    xform.AddTranslateOp()
    xform.AddOrientOp()
    for geom in range(model.ngeom):
        if model.geom_bodyid[geom] != body or (visual_only and model.geom_contype[geom] != 0):
            continue
        kind, size = model.geom_type[geom], model.geom_size[geom]
        normals = None
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            mesh_id = model.geom_dataid[geom]
            start, count = model.mesh_vertadr[mesh_id], model.mesh_vertnum[mesh_id]
            points = model.mesh_vert[start:start + count]
            face_start, face_count = model.mesh_faceadr[mesh_id], model.mesh_facenum[mesh_id]
            faces = model.mesh_face[face_start:face_start + face_count].tolist()
            normal_start = model.mesh_normaladr[mesh_id]
            normal_index = model.mesh_facenormal[face_start:face_start + face_count].reshape(-1)
            normals = model.mesh_normal[normal_start + normal_index]
        elif kind == mujoco.mjtGeom.mjGEOM_BOX:
            points, faces = box_mesh(size)
        elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            points, faces = sphere_mesh(size[0])
        elif kind in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
            points, faces = cylinder_mesh(size[0], size[1])
        else:
            continue
        rgba = model.geom_rgba[geom]
        if rgba[3] < 0.05:
            continue
        mesh = UsdGeom.Mesh.Define(stage, f"{body_path(body)}/geom_{geom}")
        mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in points]))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray([len(f) for f in faces]))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([int(i) for f in faces for i in f]))
        if normals is not None:
            mesh.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, n)) for n in normals]))
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, rgba[:3]))]))
        mesh.AddTranslateOp().Set(Gf.Vec3d(*map(float, model.geom_pos[geom])))
        w, x, y, z = map(float, model.geom_quat[geom])
        mesh.AddOrientOp().Set(Gf.Quatf(w, x, y, z))
        mesh.GetPrim().CreateAttribute("mujoco:contype", Sdf.ValueTypeNames.Int).Set(int(model.geom_contype[geom]))
stage.GetRootLayer().Save()
print("EXPORTED", sys.argv[2], model.nbody - 1, "bodies")
