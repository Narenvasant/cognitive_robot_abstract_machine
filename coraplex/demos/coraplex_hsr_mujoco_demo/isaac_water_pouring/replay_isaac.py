"""
Replays a recorded MuJoCo pour in Isaac Sim with a PhysX particle fluid in the cup:
every recorded body follows its recorded pose, the cup becomes a moving collider holding
the fluid, the bowl and counter are static colliders, and the frames are rendered.

usage: replay_isaac.py <recording.npz> <scene.usda> <output dir> [particle spacing] [render every n physics steps]
"""
import sys

from isaacsim import SimulationApp

RECORDING, SCENE, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
SPACING = float(sys.argv[4]) if len(sys.argv) > 4 else 0.004
RENDER_EVERY = int(sys.argv[5]) if len(sys.argv) > 5 else 4
app = SimulationApp({"headless": True, "width": 1280, "height": 720})

import subprocess

import carb
import numpy as np
import omni.replicator.core as rep
import omni.usd
from isaacsim.core.api import World
from omni.physx.scripts import particleUtils, physicsUtils
from pxr import Gf, PhysxSchema, Sdf, Tf, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt

PHYSICS_RATE = 120.0
carb.settings.get_settings().set_bool("/physics/updateParticlesToUsd", True)
world = World(stage_units_in_meters=1.0, physics_dt=1 / PHYSICS_RATE, rendering_dt=1 / PHYSICS_RATE)
world.get_physics_context().enable_gpu_dynamics(True)
world.get_physics_context().set_broadphase_type("GPU")
stage = omni.usd.get_context().get_stage()
UsdLux.DomeLight.Define(stage, "/World/sky").CreateIntensityAttr(1000.0)
sun = UsdLux.DistantLight.Define(stage, "/World/sun")
sun.CreateIntensityAttr(2500.0)
UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(-40, 20, 0))

scene = stage.DefinePrim("/World/Recorded", "Xform")
scene.GetReferences().AddReference(SCENE)
recording = np.load(RECORDING, allow_pickle=True)
times = recording["time"]
positions = recording["body_position"]
orientations = recording["body_quaternion_wxyz"]
names = [str(name) for name in recording["body_names"]]


def prim_of(name):
    return stage.GetPrimAtPath(f"/World/Recorded/{Tf.MakeValidIdentifier(name)}")


bodies = {index: prim_of(name) for index, name in enumerate(names) if prim_of(name).IsValid()}
cup_index, bowl_index, counter_index = names.index("cup"), names.index("bowl"), names.index("counter")


def colliders(prim, kinematic):
    if kinematic:
        UsdPhysics.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr(True)
    for child in prim.GetChildren():
        if child.IsA(UsdGeom.Mesh):
            UsdPhysics.CollisionAPI.Apply(child)
            UsdPhysics.MeshCollisionAPI.Apply(child).CreateApproximationAttr("convexHull")


colliders(bodies[cup_index], kinematic=True)
colliders(bodies[bowl_index], kinematic=False)
colliders(bodies[counter_index], kinematic=False)
for index, name in enumerate(names):
    if name.startswith("drop_") and index in bodies:
        UsdGeom.Imageable(bodies[index]).MakeInvisible()

xform_cache = {}


def place(index, position, wxyz):
    prim = bodies[index]
    if index not in xform_cache:
        xform_cache[index] = (prim.GetAttribute("xformOp:translate"), prim.GetAttribute("xformOp:orient"))
    translate, orient = xform_cache[index]
    translate.Set(Gf.Vec3d(*map(float, position)))
    orient.Set(Gf.Quatf(*map(float, wxyz)))


def pose_at(t):
    """Body positions and quaternions at time t, interpolated between recorded samples."""
    i = int(np.clip(np.searchsorted(times, t) - 1, 0, len(times) - 2))
    a = float(np.clip((t - times[i]) / (times[i + 1] - times[i]), 0, 1))
    p = (1 - a) * positions[i] + a * positions[i + 1]
    q0, q1 = orientations[i], orientations[i + 1]
    q1 = np.where((np.sum(q0 * q1, axis=1) < 0)[:, None], -q1, q1)
    q = (1 - a) * q0 + a * q1
    return p, q / np.linalg.norm(q, axis=1, keepdims=True)


p0, q0 = pose_at(times[0])
for index in bodies:
    place(index, p0[index], q0[index])

# the fluid, filling the cup's inside two thirds up, in the cup's starting frame
system_path = "/World/fluid"
contact = SPACING / 0.6 / 2 * 1.2
particleUtils.add_physx_particle_system(
    stage, system_path, contact_offset=contact * 1.5, rest_offset=contact * 0.99, particle_contact_offset=contact,
    solid_rest_offset=contact * 0.99, fluid_rest_offset=SPACING / 2, solver_position_iterations=int(sys.argv[6]) if len(sys.argv) > 6 else 6,
    simulation_owner=world.get_physics_context().prim_path,
)
particleUtils.add_pbd_particle_material(stage, "/World/water_physics", cohesion=0.02, viscosity=0.01, surface_tension=0.01, friction=0.1, damping=0.0)
physicsUtils.add_physics_material_to_prim(stage, stage.GetPrimAtPath(system_path), "/World/water_physics")
PhysxSchema.PhysxParticleIsosurfaceAPI.Apply(stage.GetPrimAtPath(system_path)).CreateIsosurfaceEnabledAttr(True)
look = UsdShade.Material.Define(stage, "/World/water_look")
shader = UsdShade.Shader.Define(stage, "/World/water_look/shader")
shader.CreateIdAttr("UsdPreviewSurface")
shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.12, 0.4, 0.95))
shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.7)
shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.05)
look.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(system_path)).Bind(look)

cup_mesh_points = np.concatenate([
    np.array(UsdGeom.Mesh(child).GetPointsAttr().Get()) + np.array(child.GetAttribute("xformOp:translate").Get())
    for child in bodies[cup_index].GetChildren() if child.IsA(UsdGeom.Mesh)
])
low, high = cup_mesh_points.min(axis=0), cup_mesh_points.max(axis=0)
wall = 0.006
xs = np.arange(low[0] + wall + SPACING, high[0] - wall - SPACING / 2, SPACING)
ys = np.arange(low[1] + wall + SPACING, high[1] - wall - SPACING / 2, SPACING)
zs = np.arange(low[2] + wall + SPACING, low[2] + (high[2] - low[2]) * 0.75, SPACING)
local = np.array([[x, y, z] for x in xs for y in ys for z in zs])
w, x, y, z = q0[cup_index]
rotation = Gf.Rotation(Gf.Quatd(float(w), Gf.Vec3d(float(x), float(y), float(z))))
start = [Gf.Vec3f(*(np.array(rotation.TransformDir(Gf.Vec3d(*map(float, point)))) + p0[cup_index])) for point in local]
particleUtils.add_physx_particleset_points(
    stage, "/World/water", Vt.Vec3fArray(start), Vt.Vec3fArray([Gf.Vec3f(0)] * len(start)), [SPACING] * len(start),
    system_path, self_collision=True, fluid=True, particle_group=0, particle_mass=1000.0 * SPACING**3, density=0.0,
)
UsdGeom.Imageable(stage.GetPrimAtPath("/World/water")).MakeInvisible()
print(f"REPLAY particles {len(start)}, recording {times[0]:.1f}..{times[-1]:.1f} s")

bowl_position = p0[bowl_index]
camera = UsdGeom.Camera.Define(stage, "/World/view")
camera.CreateFocalLengthAttr(24.0)
camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))
camera_transform = UsdGeom.Xformable(camera).AddTransformOp()
cup_start = p0[cup_index]
WIDE = (np.array([1.9, -1.5, 1.55]), np.array([0.55, -0.05, 0.75]))
CLOSE = (bowl_position + np.array([0.5, -0.72, 0.6]), bowl_position + np.array([-0.06, 0.03, 0.08]))


def aim(t):
    """The wide shot until shortly before the tilt, then a smooth move to the close shot of the pour."""
    move_start, move_end = tilt_time - 3.0, tilt_time - 0.5
    a = float(np.clip((t - move_start) / (move_end - move_start), 0, 1))
    a = a * a * (3 - 2 * a)
    eye = (1 - a) * WIDE[0] + a * CLOSE[0]
    target = (1 - a) * WIDE[1] + a * CLOSE[1]
    camera_transform.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse())


if RENDER_EVERY:
    product = rep.create.render_product("/World/view", (1920, 1080))
    writer = rep.WriterRegistry.get("BasicWriter")
    writer.initialize(output_dir=OUT, rgb=True)
    writer.attach([product])
ITERATIONS = int(sys.argv[6]) if len(sys.argv) > 6 else 6

tilts = []
for q_ in orientations[:, cup_index]:
    w_, x_, y_, z_ = q_
    tilts.append(1 - 2 * (x_ * x_ + y_ * y_))
tilt_time = times[int(np.argmax(np.array(tilts) < np.cos(np.radians(10))))]
tilt_start_step = int((tilt_time - times[0]) * PHYSICS_RATE)
world.reset()
import omni.physx
import omni.timeline

omni.timeline.get_timeline_interface().pause()
physx = omni.physx.get_physx_simulation_interface()
steps = int((times[-1] - times[0]) * PHYSICS_RATE)
for step in range(steps):
    p, q = pose_at(times[0] + step / PHYSICS_RATE)
    for index in bodies:
        place(index, p[index], q[index])
    render = bool(RENDER_EVERY) and step % RENDER_EVERY == 0
    physx.simulate(1 / PHYSICS_RATE, step / PHYSICS_RATE)
    physx.fetch_results()
    if step == tilt_start_step:
        held = np.array(UsdGeom.Points(stage.GetPrimAtPath("/World/water")).GetPointsAttr().Get())
        print(f"REPLAY left the cup before the pour {np.sum(np.linalg.norm(held - p[cup_index], axis=1) > 0.09)}/{len(held)}")
    if render:
        aim(times[0] + step / PHYSICS_RATE)
        rep.orchestrator.step(rt_subframes=2, pause_timeline=True)
points = np.array(UsdGeom.Points(stage.GetPrimAtPath("/World/water")).GetPointsAttr().Get())
bowl_low, bowl_high = bowl_position - (0.1, 0.1, 0.05), bowl_position + (0.1, 0.1, 0.05)
in_bowl = np.sum(np.all((points > bowl_low) & (points < bowl_high), axis=1))
memory = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
print(f"REPLAY in bowl {in_bowl}/{len(points)}, GPU memory {memory}")
app.close()
