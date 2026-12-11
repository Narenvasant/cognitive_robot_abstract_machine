"""
Prototype: the HSR picks a cup of small spheres off the counter and pours them into a
bowl with PouringAction, in MuJoCo, the cup held by finger contact only.

usage: pour_run.py <output json>
environment: FRICTION, TILT, SPHERES, VIDEO_DIR
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd() / "coraplex/demos/coraplex_hsr_mujoco_demo"))
sys.path.insert(0, str(Path(__file__).parent))
from demo import MilkTransportDemonstration, SceneBody  # noqa: E402

from coraplex.plans.context_extensions import RobotAccess  # noqa: E402
from coraplex.plans.failure_diagnosis.diagnosis import FailureDiagnoser  # noqa: E402
from coraplex.querying.grasp_closeness import GraspsByCloseness  # noqa: E402
from coraplex.robot_plans.actions.composite.tool_based import PouringAction  # noqa: E402
from coraplex.robot_plans.actions.core.navigation import NavigateAction  # noqa: E402
from coraplex.robot_plans.actions.core.pick_up import PickUpAction  # noqa: E402
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction, ParkArmsAction  # noqa: E402
from coraplex.robot_plans.plan_transformations import (  # noqa: E402
    CloseFingersToObjectWidth,
    LetContactCarryTheBodies,
    WatchThatTheGraspHoldsItsObject,
)
from cramph.composites import Sequence  # noqa: E402
from cramph.context import StatechartContext  # noqa: E402
from cramph.statechart import Statechart  # noqa: E402
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix3Dimensional, Pose3Dimensional  # noqa: E402
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional  # noqa: E402
from semantic_digital_twin.datastructures.definitions import TorsoState  # noqa: E402
from semantic_digital_twin.semantic_annotations.semantic_annotations import Bowl, PouringCup  # noqa: E402
from semantic_digital_twin.specifications.connections import Connection6DoFSpecification  # noqa: E402
from semantic_digital_twin.specifications.kinematic_structure_entities import BodySpecification  # noqa: E402
from semantic_digital_twin.world import World  # noqa: E402
from semantic_digital_twin.world_description.contact import ContactParameters  # noqa: E402
from semantic_digital_twin.world_description.geometry import Box, Color, Scale  # noqa: E402
from semantic_digital_twin.world_description.shape_collection import ShapeCollection  # noqa: E402


def open_box(*, name: str, outer: Scale, wall: float, color: Color, pose, free: bool = True) -> BodySpecification:
    """An open-topped box: a floor and four walls, as one free body."""
    x, y, z = outer.x, outer.y, outer.z
    T = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy
    boxes = [
        Box(scale=Scale(x=x, y=y, z=wall), origin=T(z=-z / 2 + wall / 2), color=color),
        Box(scale=Scale(x=wall, y=y, z=z), origin=T(x=-x / 2 + wall / 2), color=color),
        Box(scale=Scale(x=wall, y=y, z=z), origin=T(x=x / 2 - wall / 2), color=color),
        Box(scale=Scale(x=x, y=wall, z=z), origin=T(y=-y / 2 + wall / 2), color=color),
        Box(scale=Scale(x=x, y=wall, z=z), origin=T(y=y / 2 - wall / 2), color=color),
    ]
    return BodySpecification(
        name=name,
        shapes=ShapeCollection(shapes=boxes),
        parent_T_self=pose,
        connection_specification=Connection6DoFSpecification() if free else None,
    )


@dataclass(kw_only=True)
class CupPouringDemonstration(MilkTransportDemonstration):
    cup_friction: float = 0.3
    tilt_angle: float = 1.85
    sphere_count: int = 8
    sphere_radius: float = float(os.environ.get("RADIUS", "0.008"))
    squeeze: float = float(os.environ.get("SQUEEZE", "0.07"))
    cup_outer: Scale = field(default_factory=lambda: Scale(x=0.065, y=0.065, z=0.10))
    cup_position: tuple = (0.85, 0.12)
    bowl_position: tuple = (0.9, -0.18)
    executor: object = None
    pour_standing_distance: float = float(os.environ.get("POUR_DISTANCE", "0.5"))
    pour_standing_side: float = float(os.environ.get("POUR_SIDE", "0.0"))

    def is_scene_populated(self, *, world: World) -> bool:
        return world.is_kinematic_structure_entity_in_world_by_name(name="cup")

    def populate_scene(self, *, world: World) -> None:
        top = 0.75
        T = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy
        cup_spec = open_box(name="cup", outer=self.cup_outer, wall=0.005,
                            color=Color.from_red_green_blue(red=0.1, green=0.4, blue=0.95),
                            pose=T(x=self.cup_position[0], y=self.cup_position[1], z=top + self.cup_outer.z / 2 + 0.001))
        bowl_spec = open_box(name="bowl", outer=Scale(x=0.2, y=0.2, z=0.06), wall=0.006,
                             color=Color.from_red_green_blue(red=0.85, green=0.2, blue=0.2),
                             pose=T(x=self.bowl_position[0], y=self.bowl_position[1], z=top + 0.03 + 0.001), free=False)
        cup_body = cup_spec.spawn(world=world)
        bowl_body = bowl_spec.spawn(world=world)
        spheres = []
        per_side = 2
        spacing = 2.2 * self.sphere_radius
        for index in range(self.sphere_count):
            i, j, k = index % per_side, (index // per_side) % per_side, index // (per_side * per_side)
            spec = BodySpecification.sphere(
                name=f"drop_{index}", radius=self.sphere_radius, color=Color.from_red_green_blue(red=0.3, green=0.75, blue=1.0),
                parent_T_self=T(
                    x=self.cup_position[0] + (i - 0.5) * spacing,
                    y=self.cup_position[1] + (j - 0.5) * spacing,
                    z=top + 0.005 + self.sphere_radius + 0.002 + k * spacing,
                ),
                connection_specification=Connection6DoFSpecification(),
            )
            spheres.append(spec.spawn(world=world))
        with world.modify_world():
            world.add_semantic_annotation(semantic_annotation=PouringCup(root=cup_body))
            world.add_semantic_annotation(semantic_annotation=Bowl(root=bowl_body))
        wet = ContactParameters.create_for_grasped_object(sliding_friction=self.cup_friction)
        wet.apply_to(bodies=[cup_body])


    def build_simulated_world(self) -> World:
        """
        Differs from the base in also wetting the finger pads, once the robot is in the
        world, when WET_FINGERS is set: a wet cup makes both sides of the grip slippery.
        """
        world = super().build_simulated_world()
        if os.environ.get("WET_FINGERS"):
            fingers = [body for body in world.bodies if body.name.name in (
                "hand_l_distal_link", "hand_r_distal_link", "hand_l_spring_proximal_link", "hand_r_spring_proximal_link")]
            ContactParameters.create_for_grasped_object(sliding_friction=self.cup_friction).apply_to(bodies=fingers)
            print("WET fingers", [body.name.name for body in fingers], "friction", self.cup_friction)
        return world

    def build_statechart(self, *, context: StatechartContext) -> Statechart:
        world = context.world
        hsrb = context.require_extension(extension_type=RobotAccess).robot
        [cup] = world.get_semantic_annotations_by_type(semantic_annotation_type=PouringCup)
        [arm] = hsrb.all_arms
        bowl = world.get_body_by_name(name="bowl")
        standing = Pose2Dimensional.from_xy_yaw(x=self.cup_position[0] - 0.5, y=self.cup_position[1], yaw=0.0,
                                                reference_frame=world.root)
        [grasp] = GraspsByCloseness(graspable=cup, standing_position=standing, number_of_grasps=1)()
        statechart = Statechart(context=context)
        statechart.add_node(node=Sequence(nodes=[
            MoveTorsoAction(torso_state=TorsoState.HIGH),
            ParkArmsAction(arms=hsrb.all_arms),
            NavigateAction(planar_goal_pose=standing),
            PickUpAction(grasp_candidate=grasp, arm=arm),
            NavigateAction(planar_goal_pose=Pose2Dimensional.from_xy_yaw(
                x=self.bowl_position[0] - self.pour_standing_distance, y=self.bowl_position[1] + self.pour_standing_side,
                yaw=0.0, reference_frame=world.root)),
            PouringAction(target_container=bowl, source_container=cup, arm=arm, tilt_angle=self.tilt_angle,
                          pour_height=float(os.environ.get("POUR_HEIGHT", "0.13")),
                          pour_side=None if "POUR_SIDE_NAME" not in os.environ else __import__(
                              "coraplex.datastructures.enums", fromlist=["PouringSide"]).PouringSide[os.environ["POUR_SIDE_NAME"]]),
        ]))
        return statechart

    def create_executor(self, *, world: World):
        self.executor = super().create_executor(world=world)
        if os.environ.get("RECORD"):
            self._record_trajectory()
        if os.environ.get("VIDEO_DIR"):
            self._record_frames()
        return self.executor

    def _record_trajectory(self) -> None:
        """
        Keep, at RECORD_FPS, the time, every joint position and the world pose of every
        body (robot links, cup, bowl, spheres), for rendering the run later.
        """
        import mujoco
        model = self.simulation.simulator._mj_model
        data = self.simulation.simulator._mj_data
        self.trajectory = dict(time=[], qpos=[], xpos=[], xquat=[])
        self.body_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or f"body_{i}" for i in range(model.nbody)]
        self.joint_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) or f"joint_{i}" for i in range(model.njnt)]
        self.model_xml = Path(os.environ["RECORD"]).with_suffix(".mjb")
        mujoco.mj_saveModel(model, str(self.model_xml), None)
        step = self.executor.pacer.sleep
        last = [-1.0]
        fps = float(os.environ.get("RECORD_FPS", "30"))

        def recording_step():
            step()
            if data.time - last[0] < 1 / fps:
                return
            last[0] = data.time
            self.trajectory["time"].append(float(data.time))
            self.trajectory["qpos"].append(data.qpos.copy())
            self.trajectory["xpos"].append(data.xpos.copy())
            self.trajectory["xquat"].append(data.xquat.copy())

        self.executor.pacer.sleep = recording_step

    def tear_down(self) -> None:
        """
        Let the physics run on for AFTERMATH seconds, the robot holding its last
        commands, so the spheres and a dropped cup come to rest on the recording.
        """
        if self.simulation is not None and getattr(self, "trajectory", None) is not None:
            from datetime import timedelta
            data = self.simulation.simulator._mj_data
            for _ in range(int(float(os.environ.get("AFTERMATH", "3")) * 30)):
                self.simulation.step_simulation(duration=timedelta(seconds=1 / 30))
                self.trajectory["time"].append(float(data.time))
                self.trajectory["qpos"].append(data.qpos.copy())
                self.trajectory["xpos"].append(data.xpos.copy())
                self.trajectory["xquat"].append(data.xquat.copy())
        super().tear_down()

    def save_trajectory(self) -> None:
        if not getattr(self, "trajectory", None):
            return
        np.savez_compressed(
            os.environ["RECORD"],
            time=np.array(self.trajectory["time"]),
            qpos=np.array(self.trajectory["qpos"]),
            body_position=np.array(self.trajectory["xpos"]),
            body_quaternion_wxyz=np.array(self.trajectory["xquat"]),
            body_names=np.array(self.body_names),
            joint_names=np.array(self.joint_names),
        )
        print("TRAJECTORY", os.environ["RECORD"], len(self.trajectory["time"]), "samples; model", self.model_xml)

    def _record_frames(self):
        import mujoco
        from PIL import Image
        video_dir = Path(video_dir)
        video_dir.mkdir(parents=True, exist_ok=True)
        model = self.simulation.simulator._mj_model
        data = self.simulation.simulator._mj_data
        model.vis.global_.offwidth, model.vis.global_.offheight = 1280, 720
        renderer = mujoco.Renderer(model, 720, 1280)
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.distance, camera.azimuth, camera.elevation = float(os.environ.get("CAM_DIST", "1.6")), float(os.environ.get("CAM_AZ", "150")), -20.0
        hand = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hand_palm_link")
        cup = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cup")
        step = self.executor.pacer.sleep
        last, count = [-1.0], [0]
        fps = float(os.environ.get("FPS", "10"))

        def recording_step():
            step()
            if data.time - last[0] < 1 / fps:
                return
            last[0] = data.time
            camera.lookat[:] = 0.5 * (data.xpos[hand] + data.xpos[cup])
            renderer.update_scene(data, camera=camera)
            Image.fromarray(renderer.render()).save(video_dir / f"{count[0]:06d}.jpg", quality=88)
            count[0] += 1

        self.executor.pacer.sleep = recording_step

    def dump(self):
        import mujoco
        model = self.simulation.simulator._mj_model
        data = self.simulation.simulator._mj_data
        for name in ["base_footprint", "hand_palm_link", "cup", "bowl", "drop_0"]:
            body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            if body >= 0:
                print("STATE", name, np.round(data.xpos[body], 3), "quat", np.round(data.xquat[body], 3))


def _probe_pour_start() -> None:
    original = PouringAction.on_start

    def on_start(self):
        np.set_printoptions(precision=3, suppress=True)
        print("PROBE cup parent", type(self.source_container.root.parent_connection).__name__,
              self.source_container.root.parent_connection.parent.name.name)
        print("PROBE cup global\n", self.world.compute_forward_kinematics_np(root=self.world.root, tip=self.source_container.root))
        print("PROBE tool global\n", self.world.compute_forward_kinematics_np(root=self.world.root, tip=self.arm.end_effector.tool_frame))
        print("PROBE source_T_tool\n", self._source_T_tool_frame)
        original(self)
        for pose in self._pour_poses():
            print("PROBE goal\n", pose.to_coordinate_change().to_np())

    PouringAction.on_start = on_start


def main() -> None:
    if os.environ.get("PROBE"):
        _probe_pour_start()
    output = Path(sys.argv[1])
    demonstration = CupPouringDemonstration(
        headless=True,
        cup_friction=float(os.environ.get("FRICTION", "0.3")),
        tilt_angle=float(os.environ.get("TILT", "1.85")),
        sphere_count=int(os.environ.get("SPHERES", "8")),
        plan_adaptations=[
            CloseFingersToObjectWidth(squeeze=float(os.environ.get("SQUEEZE", "0.07"))),
            LetContactCarryTheBodies(),
            WatchThatTheGraspHoldsItsObject(),
        ],
    )
    started = time.perf_counter()
    error = None
    try:
        demonstration.run()
    except Exception as raised:
        error = raised
        print("FAILURE", type(error).__name__, str(error)[:600])
    diagnoses, mermaid = [], ""
    demonstration.save_trajectory()
    if os.environ.get("PROBE") and demonstration.executor is not None:
        np.set_printoptions(precision=3, suppress=True)
        world = demonstration.executor.context.world
        for name in ["hand_palm_link", "base_footprint", "cup"]:
            bodies = [b for b in world.bodies if b.name.name == name]
            for body in bodies:
                print("PROBE end", name, "\n", world.compute_forward_kinematics_np(root=world.root, tip=body))
    if demonstration.simulation is not None:
        demonstration.dump()
    if error is not None and demonstration.executor is not None:
        from coraplex.plans.failure_diagnosis.exceptions import GraspDidNotHoldObject
        sys.path.insert(0, str(Path(__file__).parent))
        from graph import mermaid_of
        found = FailureDiagnoser.from_statechart(statechart=demonstration.executor.statechart).diagnose_failure(failure=error)
        diagnoses = [d.error_message() for d in found]
        held = [d for d in found if isinstance(d, GraspDidNotHoldObject)]
        mermaid = mermaid_of(held[0]) if held else ""
        for message in diagnoses:
            print("DIAGNOSIS", message)
    print("RUN-DONE", type(error).__name__ if error else "ok", f"{time.perf_counter() - started:.0f}s")
    output.write_text(json.dumps(dict(error=None if error is None else f"{type(error).__name__}: {str(error)[:400]}",
                                      diagnoses=diagnoses, mermaid=mermaid,
                                      friction=demonstration.cup_friction, tilt=demonstration.tilt_angle,
                                      spheres=demonstration.sphere_count, radius=demonstration.sphere_radius,
                                      squeeze=demonstration.squeeze)))


if __name__ == "__main__":
    main()
