"""Shared scene binding and pre-grasp geometry for language-conditioned block tasks."""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from fable_robot.config import ConfigError, SceneProfile, WorkspaceProfile
from fable_robot.kinematics.transforms import rot_z, rotation_error, top_down_rotation
from fable_robot.planning.obstacle_map import Solid
from fable_robot.simulation.randomizer import COLORS, sample_placements, table_layout
from fable_robot.tasks.base import Task
from fable_robot.tasks.language import BlockCommand, ground_command
from fable_robot.types import Pose, quat_to_mat


@dataclass
class BlockTaskParams:
    instruction: str
    pregrasp_offset_m: float
    success_hold_steps: int
    max_episode_steps: int


@dataclass
class PerceivedTarget:
    """Target of the pick-and-place expert at a block pose measured by perception, in place of the simulator's pose:
    the members the expert reads from the task. The drop zone stays the scene's static map."""
    pose: Pose                         # khối đo được, hệ world: tâm (m) và yaw trục x của khối quanh z
    pregrasp_poses: list[Pose]         # tư thế tiền-gắp trên pose đo được, xếp theo lượng xoay cổ tay
    goal_m: np.ndarray                 # tâm khối khi nằm trong ô thả, lấy từ cấu hình cảnh
    closing_axis: np.ndarray | None

    def object_pose(self) -> Pose:
        return self.pose

    def goal_position_m(self) -> np.ndarray:
        return self.goal_m.copy()

    def release_closing_axis(self) -> np.ndarray | None:
        return self.closing_axis


class BlockTask(Task):
    def __init__(self, params: BlockTaskParams, scene: SceneProfile, workspace: WorkspaceProfile):
        self.p = params
        self.scene = scene
        unknown = [c for c in scene.colors if c not in COLORS]
        if unknown:
            raise ValueError(f"scene {scene.name}: unknown colours {unknown}; available {list(COLORS)}")
        self.size = np.asarray(scene.object_size_m, dtype=float)  # hộp [x, y, z]
        self.n_objects = 1 + scene.num_distractors               # khối màu chọn theo seed
        self.half_size = self.size / 2
        self.surface_z = workspace.surface_height_m
        layout = table_layout(scene, workspace)
        self.lo, self.hi, self.zones = layout.spawn_lo, layout.spawn_hi, layout.zones
        self.divider, self.obstacles = layout.divider, layout.obstacles  # profile vật cản trong hệ base robot
        if not scene.colors or len(set(scene.colors)) != len(scene.colors):
            raise ValueError(f"scene {scene.name}: block colours must uniquely identify objects")
        self.max_episode_steps, self.success_hold_steps = self.p.max_episode_steps, self.p.success_hold_steps
        if self.success_hold_steps < 1 or self.max_episode_steps < 1:
            raise ValueError(f"{self.name}: success_hold_steps and max_episode_steps must be positive")
        self.command: BlockCommand | None = None
        self.pregrasp_poses: list[Pose] = []

    def objects_xml(self) -> str:
        bodies = []
        hx, hy, hz = self.half_size
        for i in range(self.n_objects):
            bodies.append(
                f'    <body name="object_{i}" pos="0 0 {self.surface_z + hz + i}">\n'
                f'      <freejoint name="object_{i}_joint"/>\n'
                f'      <geom name="object_{i}_geom" type="box" size="{hx} {hy} {hz}" '
                f'mass="{self.scene.object_mass_kg}" friction="1 0.01 0.001"/>\n'
                f'    </body>')
        return "\n".join(bodies)

    def bind(self, sim, robot) -> None:
        self.sim, self.robot = sim, robot
        J = mujoco.mjtObj.mjOBJ_JOINT
        joints = [sim.id_of(J, f"object_{i}_joint") for i in range(self.n_objects)]
        self._qadr = [int(sim.model.jnt_qposadr[j]) for j in joints]
        self._vadr = [int(sim.model.jnt_dofadr[j]) for j in joints]
        self._geoms = [sim.id_of(mujoco.mjtObj.mjOBJ_GEOM, f"object_{i}_geom") for i in range(self.n_objects)]
        # Vật cản cố định trong thế giới: loại thể tích của chúng khỏi vị trí khối ngẫu nhiên với mọi yaw.
        sim.forward()
        self._obstacles = [Solid.from_geom(sim.model, sim.data, sim.model.geom(f"obstacle_{ob.name}").id)
                           for ob in self.obstacles]

    def spawn_free(self, xy: np.ndarray) -> bool:
        """A block centred at ``xy`` stays clear of the fixed obstacles (divider, walls) at any yaw."""
        center = np.r_[xy, self.surface_z + self.size[2] / 2]
        radius = np.linalg.norm(self.size) / 2
        return all(s.distance(center) > radius for s in self._obstacles)

    def check_layout(self, layout: list[dict]) -> tuple[list[str], list[tuple[np.ndarray, float]]]:
        """Colours and (xy, yaw) placements of an explicit layout, one {color, x_m, y_m, yaw_rad} per block on the
        table in the robot base frame; blocks must be distinct colours of the scene, apart, on the table and clear of
        obstacles."""
        if not isinstance(layout, (list, tuple)) or len(layout) != self.n_objects:
            raise ConfigError(f"{self.name}: a layout needs {self.n_objects} blocks")
        colors, placements = [], []
        for i, block in enumerate(layout):
            try:
                color, yaw = str(block["color"]), float(block["yaw_rad"])
                xy = np.array([block["x_m"], block["y_m"]], float)
            except (KeyError, TypeError, ValueError):
                raise ConfigError(f"{self.name}: layout block {i} needs color, x_m, y_m and yaw_rad") from None
            if color not in self.scene.colors:
                raise ConfigError(f"{self.name}: layout colour {color!r} is not one of {self.scene.colors}")
            if not np.all(np.isfinite([*xy, yaw])):
                raise ConfigError(f"{self.name}: layout block {i} has a non-finite pose")
            if self._obstacles and not self.spawn_free(xy):
                raise ConfigError(f"{self.name}: the {color} block intersects an obstacle")
            table = self.scene.table
            # tâm khối cách mép bàn ít nhất nửa đường chéo: khối không bao giờ thò ra ngoài, với mọi yaw
            half = np.linalg.norm(self.size[:2]) / 2
            if table is not None and np.any(np.abs(xy - table.center_m) > np.asarray(table.size_m) / 2 - half):
                raise ConfigError(f"{self.name}: the {color} block is not on the table")
            colors.append(color)
            placements.append((xy, yaw))
        if len(set(colors)) != len(colors):
            raise ConfigError(f"{self.name}: layout colours must be distinct")
        for i, (a, _) in enumerate(placements):
            for j in range(i):
                if np.linalg.norm(a - placements[j][0]) < np.linalg.norm(self.size[:2]):  # chồng nhau ở một yaw nào đó
                    raise ConfigError(f"{self.name}: the {colors[i]} and {colors[j]} blocks overlap")
        return colors, placements

    def reset(self, rng: np.random.Generator, *, instruction: str | None = None,
              color: str | None = None, drop_zone: str | None = None, layout: list[dict] | None = None) -> None:
        self.command, self.target_geom_id, self.pregrasp_poses = None, None, []
        colors, placements = self._choose_colors(rng, layout)
        command = ground_command(self.name, self.p.instruction, colors, self.scene.place_zones,
                                 instruction=instruction, color=color, drop_zone=drop_zone)
        self._place(rng, colors, placements)
        self.object_colors, self.color = colors, command.target_color
        self.command = command
        self.target_geom_id = self._geoms[command.target_index]
        self.pregrasp_poses = self._pregrasp_poses(command.target_index)

    def _choose_colors(self, rng: np.random.Generator,
                       layout: list[dict] | None) -> tuple[list[str], list[tuple[np.ndarray, float]] | None]:
        """Colours in slot order and, for an explicit layout, the placements (None: drawn by ``_place``)."""
        # bố trí theo seed giữ đúng thứ tự gọi rng (màu, rồi vị trí) như ARM-vla: cùng seed cho cùng cảnh
        if layout is None:
            return [str(c) for c in rng.choice(self.scene.colors, size=self.n_objects, replace=False)], None
        return self.check_layout(layout)

    def _place(self, rng: np.random.Generator, colors: list[str],
               placements: list[tuple[np.ndarray, float]] | None) -> None:
        """Write the objects' poses (drawn from ``rng`` when ``placements`` is None) and colours to the simulation."""
        m, sc = self.sim.model, self.scene
        self.custom_layout = placements is not None
        if placements is None:
            spacing = max(sc.min_object_spacing_m, 2.5 * float(self.size[:2].max()))
            placements = sample_placements(rng, self.lo, self.hi, self.n_objects, spacing, sc.random_yaw,
                                           allowed=self.spawn_free if self._obstacles else None)
        self.placements = [{"color": c, "x_m": float(p[0][0]), "y_m": float(p[0][1]), "yaw_rad": float(p[1])}
                           for c, p in zip(colors, placements, strict=True)]
        for i, (xy, yaw) in enumerate(placements):
            m.geom_rgba[self._geoms[i]] = COLORS[colors[i]]
            self._write_pose(i, xy, yaw, self.surface_z + self.half_size[2])
        self.sim.forward()

    def _write_pose(self, i: int, xy: np.ndarray, yaw: float, z: float) -> None:
        d, a = self.sim.data, self._qadr[i]
        d.qpos[a:a + 3] = [xy[0], xy[1], z]
        d.qpos[a + 3:a + 7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        d.qvel[self._vadr[i]:self._vadr[i] + 6] = 0.0

    def object_pose(self, i: int | None = None) -> Pose:
        if i is None:
            if self.command is None:
                raise RuntimeError(f"{self.name}: reset before reading the target object")
            i = self.command.target_index
        q, a = self.sim.data.qpos, self._qadr[i]
        return Pose(q[a:a + 3].copy(), q[a + 3:a + 7].copy())

    def _goal_rotations(self, yaw: float) -> list[np.ndarray]:
        """Equivalent top-down grasp yaws: fingers (TCP x) close across the narrower horizontal side; a square
        footprint gives four, a rectangular one two."""
        sx, sy = self.size[:2]
        if np.isclose(sx, sy):
            return [top_down_rotation(yaw + k * np.pi / 2) for k in range(4)]
        base = yaw if sx < sy else yaw + np.pi / 2
        return [top_down_rotation(base + k * np.pi) for k in range(2)]

    def _pregrasp_poses(self, index: int) -> list[Pose]:
        return self.pregrasp_poses_at(self.object_pose(index))

    def pregrasp_poses_at(self, obj: Pose) -> list[Pose]:
        """Equivalent top-down pre-grasp poses above a block at ``obj``, ordered by wrist rotation from the TCP."""
        r = quat_to_mat(obj.quat)
        current = self.robot.tcp_pose().rot
        rotations = sorted(self._goal_rotations(np.arctan2(r[1, 0], r[0, 0])),
                           key=lambda g: np.linalg.norm(rotation_error(current, g)))
        xyz = obj.pos + [0., 0., self.p.pregrasp_offset_m]
        return [Pose.from_matrix(xyz, rot) for rot in rotations]

    def perceived_target(self, position_m, yaw_rad: float) -> PerceivedTarget:
        """Expert target for the current command at a block pose measured by perception (world frame, m; yaw of the
        block's x axis about z, rad); pre-grasp poses ordered from the TCP as it is now."""
        pos = np.asarray(position_m, dtype=float)
        if pos.shape != (3,) or not np.all(np.isfinite([*pos, yaw_rad])):
            raise ValueError(f"{self.name}: a perceived block pose needs a finite position (3,) and yaw")
        pose = Pose.from_matrix(pos, rot_z(float(yaw_rad)))
        return PerceivedTarget(pose, self.pregrasp_poses_at(pose), self.goal_position_m(),
                               self.release_closing_axis())

    def pregrasp_for(self, color: str) -> tuple[int, int, list[Pose]]:
        """Object index, geom ID and equivalent grasp poses ordered by wrist rotation."""
        if color not in self.object_colors:
            raise ValueError(f"no {color!r} block in this scene; available: {', '.join(self.object_colors)}")
        index = self.object_colors.index(color)
        return index, self._geoms[index], self._pregrasp_poses(index)

    def reachability_targets(self) -> list[list[Pose]]:
        """Pre-grasp poses at the spawn-region corners and above the drop-zone centres."""
        z = self.surface_z + self.size[2] / 2 + self.p.pregrasp_offset_m
        points = [(x, y) for x in (self.lo[0], self.hi[0]) for y in (self.lo[1], self.hi[1])]
        points += [tuple(centre) for _, centre, _ in self.zones]
        return [[Pose.from_matrix([x, y, z], r) for r in self._goal_rotations(0.0)] for x, y in points]

    def release_closing_axis(self) -> np.ndarray | None:
        """World direction the jaws should close along when releasing; None keeps the grasp's own alignment."""
        return None

    def place_zones(self) -> list[tuple[str, np.ndarray, np.ndarray]]:
        """(colour, centre xy, size xy) of the drop zones on the surface, robot base frame."""
        return self.zones

    def describe(self) -> dict:
        """Describe the grounded task and its world-frame goal after reset."""
        command = self.command
        if command is None:
            raise RuntimeError(f"{self.name}: reset before reading the task")
        return {
            "task": command.task,
            "instruction": command.instruction,
            "target_object": f"object_{command.target_index}",
            "target_color": command.target_color,
            "drop_zone": command.drop_zone,
            "goal_position_m": self.goal_position_m().tolist(),
            "layout": self.placements,  # bố trí lúc reset
            "custom_layout": self.custom_layout,
        }

    def instruction(self) -> str:
        if self.command is None:
            raise RuntimeError(f"{self.name}: reset before reading the instruction")
        return self.command.instruction

    def target_tcp_pose(self) -> Pose:
        if not self.pregrasp_poses:
            raise RuntimeError(f"{self.name}: reset before reading the pre-grasp pose")
        return self.pregrasp_poses[0]

    def marked_goal_m(self) -> np.ndarray | None:
        return self.goal_position_m() if self.command is not None and self.command.drop_zone else None
