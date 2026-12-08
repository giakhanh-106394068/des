"""Privileged multistage pick-and-place expert. Each stage is planned from the measured state after the
previous one has run and is served as action chunks through the shared runtime (validator, controller,
recorder); A* or RRT only changes the route of the free-space stages."""
from __future__ import annotations

import copy
import logging
from collections.abc import Callable, Iterable, Iterator
from dataclasses import replace
from itertools import chain

import mujoco
import numpy as np

from fable_robot.config import ConfigError
from fable_robot.kinematics.transforms import rot_z
from fable_robot.policies.base import EpisodeAborted, Policy, StageContext
from fable_robot.policies.expert import PlanningError
from fable_robot.tasks.pick_place import GRASP_FLOOR_M
from fable_robot.types import Observation, Pose

log = logging.getLogger("fable_robot")

STAGES = ("pre-grasp", "descend", "close", "lift", "transfer", "lower", "open", "retreat")

# Gần mặt bàn: TCP xuống tới sàn kẹp của task, ngón cách vật 2 mm; chỉ hai má đã cấu hình được chạm phôi.
LOCAL_CLEARANCE_M = 0.002
LOCAL_SPEED_SCALE = 0.30
SLIP_TOLERANCE_M = 0.012       # phôi lệch khỏi vị trí kẹp đo lúc nâng quá mức này là tuột
GRIPPER_RAMP_STEPS = 15        # đổi lệnh gripper dần trong 0,6 s ở 25 Hz
CLOSE_HOLD_S, OPEN_HOLD_S = 0.64, 0.5
SETTLE_S = 0.5                 # sau khi rút lui, thời gian tối đa để phôi đứng yên trong ô
DROP_HEIGHT_M = 0.008          # tâm vật được thả cao hơn tâm nó khi nằm trong ô
# Điểm thả dời theo trục má đóng, thử khi mọi hướng ở tâm đích bị chặn: vùng thả pick_place chỉ rộng hơn khối
# 5 mm mỗi bên (ô khay 14,5 mm), nên dời tối đa 3 mm.
RELEASE_SHIFTS_M = (0.0, 0.003, -0.003)


def gripper_ramp(start: float, end: float, hold_steps: int) -> np.ndarray:
    """Commands of a gripper stage: ``start`` -> ``end`` over GRIPPER_RAMP_STEPS, then ``hold_steps`` at ``end``."""
    return np.r_[np.linspace(start, end, GRIPPER_RAMP_STEPS + 1)[1:], np.full(hold_steps, end)]


def _violation(collision, data: mujoco.MjData) -> str | None:
    """What the local stages' live check would stop on in ``data``: a forbidden contact or clearance below 2 mm (the
    clearance when it first drops below, not the minimum, and the closest pair)."""
    hits = collision.forbidden_contacts(data)
    if hits:
        return f"contact {hits}"
    d = collision.clearance_in(data)
    if d >= LOCAL_CLEARANCE_M:
        return None
    return f"clearance {d * 1000:.2f} mm < {LOCAL_CLEARANCE_M * 1000:g} mm ({collision.closest_pair(data)})"


class StaleTarget(RuntimeError):
    """The object is no longer where its grasp was planned (checked at the pre-grasp pose); nothing was grasped."""


class PickPlaceExpertPolicy(Policy):
    def __init__(self, cfg, env):
        if cfg.task.name != "pick_place":
            raise ConfigError(f"the pick_place expert cannot run task {cfg.task.name!r}")
        if cfg.planner.cartesian is None:
            raise ConfigError(f"planner={cfg.planner.name!r}: the pick_place expert needs cartesian_astar or "
                              "bidirectional_rrt")
        self.env, self.cfg = env, cfg
        # pose phôi, các pose tiền-gắp và tâm ô thả để lập kế hoạch: của task (đặc quyền) hoặc PerceivedTarget
        # (pose khối do perception đo; web UI đặt khi chạy kết quả VLM)
        self.target = env.task
        self.chunk_size = cfg.policy.chunk_size
        self.local_safety = replace(cfg.safety, min_tcp_height_m=GRASP_FLOOR_M)
        c = cfg.planner.cartesian
        local = replace(c, lower_m=[*c.lower_m[:2], env.task.surface_z + GRASP_FLOOR_M], inflation_m=LOCAL_CLEARANCE_M)
        self.local_profile = replace(cfg.planner, cartesian=local, min_clearance_m=LOCAL_CLEARANCE_M,
                                     speed_scale=LOCAL_SPEED_SCALE)
        self.traces: dict[str, dict] | None = None  # web UI đặt {} để nhận dữ liệu tìm kiếm của các giai đoạn tự do
        # behavior tree đặt: kiểm tra vật ở tư thế tiền-gắp trước khi hạ xuống; trả lý do khi vật đã dời
        self.verify_target: Callable[[], str | None] | None = None
        self.reset()

    def reset(self) -> None:
        self.script: Iterator | None = None
        self.context: StageContext | None = None
        self.actions: np.ndarray | None = None
        self.start_step = 0
        self.done_step: int | None = None
        self.grasp = None
        self.holding = False
        self.grip = 0.
        self.routes: dict[str, dict] = {}
        self.release_info: dict = {}  # hướng thả đã chọn và lý do bỏ các hướng trước nó
        self.plan_info: dict = {"planner": self.cfg.planner.name}
        self.goal: tuple[str, Pose, bool] | None = None  # giai đoạn chuyển động đang chạy: tên, pose đích, cục bộ
        self.replan_after: bool = False                   # sau đoạn dừng: lập lại giai đoạn đang chạy

    def stage_context(self) -> StageContext | None:
        return self.context

    def finished(self) -> bool:
        return self.done_step is not None

    def predict_action_chunk(self, obs: Observation) -> np.ndarray:
        env = self.env
        if self.script is None:
            self.script = self._script()
        # chỉ số theo bước mô phỏng: đúng cả khi queue chỉ chạy một phần chunk
        while self.actions is None or env.step_count - self.start_step >= len(self.actions):
            if self.done_step is not None:
                return self._hold_after_release()
            if self.replan_after:
                self.replan_after = False
                self.context, self.actions = self._plan_again()
            else:
                try:
                    self.context, self.actions = next(self.script)
                except StopIteration:
                    self.done_step = env.step_count
                    self.actions = self.actions[-1:]
            self.start_step = env.step_count
        t = env.step_count - self.start_step
        return self.actions[t:t + self.chunk_size]  # không vượt ranh giới giai đoạn: giai đoạn sau lập từ state đo

    def remaining(self) -> np.ndarray | None:
        """References of the running motion stage not served yet (None outside a motion stage)."""
        if self.goal is None or self.actions is None or self.replan_after:
            return None
        return self.actions[self.env.step_count - self.start_step:]

    def interrupt(self, stop: np.ndarray) -> None:
        """Serve ``stop`` (references that halt the arm on the running path) in place of the rest of the stage, then
        plan the stage again from the measured state in the scene as it is then."""
        if self.goal is None:
            raise RuntimeError("pick_place expert: only a motion stage can be interrupted")
        self.actions, self.start_step, self.replan_after = np.asarray(stop, np.float32), self.env.step_count, True

    def _plan_again(self) -> tuple[StageContext, np.ndarray]:
        env = self.env
        name, pose, local = self.goal
        context, profile = self._stage(name, local)
        planner = env.make_planner(profile, context.safety, context.collision)
        plan = planner.plan_to_pose(env.robot.read_state().q, pose, env.rng, gripper=self.grip, straight=local)
        if not plan.success:
            raise PlanningError({"reason": f"{name} replanned after a stop: {plan.info['reason']}", "stage": name})
        self.routes[f"{name}_replanned"] = {"planner": "straight approach" if local else plan.info["route"],
                                            "references": len(plan.trajectory),
                                            "planning_time_s": plan.info["planning_time_s"]}
        log.info("%s: replanned from the stop (%d references)", name, len(plan.trajectory))
        return context, plan.trajectory.actions

    def _hold_after_release(self) -> np.ndarray:
        task = self.env.task
        limit = round(SETTLE_S / self.env.dt) + task.success_hold_steps
        if self.env.step_count - self.done_step > limit:
            raise EpisodeAborted("expert_failed", f"release: placement not stable after {limit} steps: "
                                                  f"{task.evaluate()}")
        self.start_step = self.env.step_count
        return np.repeat(self.actions[-1:], self.chunk_size, axis=0)

    def _stage(self, name: str, local: bool) -> tuple[StageContext, object]:
        profile = self.local_profile if local else self.cfg.planner
        safety = self.local_safety if local else self.cfg.safety
        collision = self.env.scene_collision if self.grasp is None else self.grasp
        context = StageContext(name, safety, collision, profile.min_clearance_m, self._check_physics)
        return context, profile

    def _check_physics(self) -> str | None:
        env, c = self.env, self.context
        hits = c.collision.forbidden_contacts(env.sim.data)
        if hits:
            return f"unexpected contact {hits}"
        if c.collision.clearance() < c.min_clearance_m:
            return f"clearance below {c.min_clearance_m:g} m"
        if self.holding:
            tcp = env.robot.tcp_pose()
            want = tcp.pos + tcp.rot @ self.grasp.offset
            if np.linalg.norm(env.task.object_pose().pos - want) > SLIP_TOLERANCE_M:
                return "the block slipped from the measured grasp"
        return None

    def _move(self, name: str, pose: Pose, *, local: bool = False, alternatives: Iterable[Pose] = ()):
        """Plan and serve one stage to ``pose`` or, when the planner fails, to the first of ``alternatives`` it reaches
        (taken one at a time, so a generator may check each before it is tried); return the pose reached."""
        env = self.env
        context, profile = self._stage(name, local)
        planner = env.make_planner(profile, context.safety, context.collision)
        start = env.robot.read_state().q
        failures = []
        for candidate in chain((pose,), alternatives):
            trace = {} if self.traces is not None and not local else None
            plan = planner.plan_to_pose(start, candidate, env.rng, gripper=self.grip, straight=local, trace=trace)
            if plan.success:
                if trace:
                    self.traces[name] = trace
                break
            failures.append(plan.info["reason"])
        else:
            raise PlanningError({"reason": f"{name}:{','.join(failures)}", "stage": name})
        route = {"planner": "straight approach" if local else plan.info["route"], "references": len(plan.trajectory),
                 "planning_time_s": plan.info["planning_time_s"]}
        if failures:
            route["failed"] = failures  # lý do của các đích thử trước mà planner không tới được
        if not local:
            direct = planner.snapshot().segment_free(env.robot.tcp_pose().pos, candidate.pos)
            route.update(direct_blocked=not direct, waypoints=plan.info["waypoints"])
        self.routes[name] = route
        log.debug("%s: %s", name, route)
        self.goal = (name, candidate, local)
        yield context, plan.trajectory.actions
        self.goal = None
        return candidate

    def _gripper(self, name: str, value: float, seconds: float):
        context, _ = self._stage(name, local=True)
        hold = self.actions[-1, :-1]  # giữ reference cuối, không nhảy theo sai số tracking
        g = gripper_ramp(self.grip, value, round(seconds / self.env.dt))
        self.grip = value
        yield context, np.column_stack([np.repeat(hold[None], len(g), axis=0), g]).astype(np.float32)

    def _carry(self, *, supported: bool) -> None:
        try:
            self.grasp.set_carry(supported=supported)
        except ValueError as e:
            raise EpisodeAborted("expert_failed", str(e)) from e

    def _release_options(self) -> list[tuple[Pose, Pose]]:
        """(above, release) TCP poses that set the held object's centre over its drop point with its edges parallel to
        the target's, for the four wrist turns by 90 deg (the jaws closing along the task's release axis first, then
        the least wrist rotation), then the same turns with the drop point shifted along the closing axis
        (RELEASE_SHIFTS_M)."""
        drop_center = self.target.goal_position_m() + [0., 0., DROP_HEIGHT_M]
        obj_rot, tcp_rot = self.target.object_pose().rot, self.env.robot.tcp_pose().rot
        yaw = np.arctan2(obj_rot[1, 0], obj_rot[0, 0])
        aligned = rot_z(round(yaw / (np.pi / 2)) * np.pi / 2 - yaw) @ tcp_rot
        axis = self.target.release_closing_axis()
        # má kẹp đóng theo trục x của TCP; sắp xếp ổn định nên khi bằng nhau giữ lượt quay nhỏ trước
        turns = sorted((rot_z(k * np.pi / 2) @ aligned for k in range(4)),
                       key=lambda r: (-round(abs(r[:, 0] @ axis), 6) if axis is not None else 0.,
                                      -np.trace(r @ tcp_rot.T)))
        rise = [0., 0., self.env.task.p.pregrasp_offset_m]
        options = []
        for shift in RELEASE_SHIFTS_M:
            for r in turns:
                release = Pose.from_matrix(drop_center + shift * r[:, 0] - r @ self.grasp.offset, r)
                options.append((Pose(release.pos + rise, release.quat), release))
        return options

    def _release_blocked(self, above: Pose, release: Pose) -> str | None:
        """Why lowering from ``above`` to ``release``, opening the jaws there and retreating would stop on the local
        stages' live checks in the scene as it is now, or None (scratch data only; the stages are still planned and
        checked when they run)."""
        kin = self.env.kinematics
        q = self.env.robot.read_state().q
        n = max(1, int(np.ceil(np.linalg.norm(above.pos - release.pos) / self.cfg.planner.cartesian.interpolation_m)))
        down = []
        for i in range(n + 1):
            pose = Pose(above.pos + (release.pos - above.pos) * i / n, release.quat)
            result = kin.inverse(pose, q)
            if not result.success:
                return f"lower: no IK at {np.round(pose.pos, 3).tolist()} ({result.reason})"
            q = result.q
            if self.grasp.checked_clearance(q) < LOCAL_CLEARANCE_M:
                return f"lower: {_violation(self.grasp, self.grasp.data)}"  # dữ liệu nháp của checker vẫn ở q
            down.append(q)
        return self._opening_blocked(down[-1], down[::-1])

    def _opening_blocked(self, q: np.ndarray, retreat: list[np.ndarray]) -> str | None:
        """Run the open stage on private physics data, the arm held at ``q`` with the object carried there, under the
        contact rules after release, then the retreat through ``retreat`` (joint configurations, kinematic): why the
        live check would stop it, or None. A linkage gripper (2F-85) swings parts outward past its jaws as it opens."""
        env, robot, m = self.env, self.env.robot, self.env.sim.model
        data = copy.copy(env.sim.data)  # dữ liệu nháp: không ghi trạng thái mô phỏng thật
        data.qpos[robot.qpos_adr] = q
        data.qvel[:] = 0.
        mujoco.mj_forward(m, data)
        self.grasp.carry_along(data)
        released = copy.copy(self.grasp)  # cùng hình học, quy tắc sau khi nhả (má được rời vật)
        released.release()
        data.ctrl[robot.act_ids] = q.astype(np.float32)  # controller nhận action float32
        substeps = round(env.dt / m.opt.timestep)
        for g in gripper_ramp(self.grip, 0., round(OPEN_HOLD_S / env.dt)).astype(np.float32):
            data.ctrl[robot.gripper.act_ids] = robot.gripper.to_ctrl(float(g))
            for _ in range(substeps):
                mujoco.mj_step(m, data)
                why = _violation(released, data)
                if why:
                    return f"open: {why}"
        for qr in retreat:
            data.qpos[robot.qpos_adr] = qr
            mujoco.mj_forward(m, data)
            why = _violation(released, data)
            if why:
                return f"retreat: {why}"
        return None

    def _passing(self, options: list[tuple[Pose, Pose]], blocked: list[str]) -> Iterator[Pose]:
        """Above poses of the ``options`` whose release passes the checks, each checked only when asked for; the
        reasons of the others are appended to ``blocked``."""
        for above, release in options:
            why = self._release_blocked(above, release)
            if why is None:
                yield above
            else:
                blocked.append(why)

    def _to_release(self, options: list[tuple[Pose, Pose]], blocked: list[str]):
        """Transfer above the first option whose release passes and that the planner reaches; return that option."""
        passing = self._passing(options, blocked)
        first = next(passing, None)
        if first is None:
            raise PlanningError({"reason": f"transfer: every release is blocked ({'; '.join(blocked)})",
                                 "stage": "transfer"})
        try:
            above = yield from self._move("transfer", first, alternatives=passing)
        except PlanningError as e:
            reason = f"{e.info['reason']} (releases blocked: {'; '.join(blocked) or 'none'})"
            raise PlanningError({**e.info, "reason": reason}) from e
        return next(o for o in options if o[0] is above)

    def _transfer(self):
        """Carry the object above the first release whose lowering, opening and retreat pass the checks (in the order
        of ``_release_options``); on arrival check it again (the scene may have changed meanwhile) and move to the
        next one that passes."""
        options = self._release_options()
        blocked: list[str] = []
        chosen = yield from self._to_release(options, blocked)
        unreached = self.routes["transfer"].get("failed", [])
        why = self._release_blocked(*chosen)
        if why is not None:
            log.info("release blocked on arrival (%s): moving to another release", why)
            blocked.append(why)
            first = self.routes["transfer"]
            chosen = yield from self._to_release([o for o in options if o is not chosen], blocked)
            unreached = unreached + self.routes["transfer"].get("failed", [])
            self.routes["transfer_realigned"], self.routes["transfer"] = self.routes["transfer"], first
        index = next(i for i, o in enumerate(options) if o is chosen)
        self.release_info = {"option": index, "turn": index % 4, "shift_m": RELEASE_SHIFTS_M[index // 4],
                             "blocked": blocked, "unreached": unreached}
        if index:
            log.info("release option %d; blocked before it: %s; transfer not planned to: %s", index, blocked,
                     unreached)
        return chosen

    def _script(self):
        env, task = self.env, self.env.task
        poses = self.target.pregrasp_poses
        obj0 = self.target.object_pose().pos
        start_z = float(task.object_pose().pos[2])  # độ cao thật, chỉ để kiểm tra độ nâng
        pre = yield from self._move("pre-grasp", poses[0], alternatives=tuple(poses[1:]))
        if self.verify_target is not None:
            reason = self.verify_target()
            if reason:
                raise StaleTarget(f"pre-grasp: {reason}")
        self.grasp = task.grasp  # từ đây hai má được chạm phôi, mọi tiếp xúc khác vẫn bị cấm
        grip_point = obj0.copy()
        grip_point[2] += 0.25 * task.size[2]  # nửa trên của khối, đầu ngón cách bàn
        yield from self._move("descend", Pose(grip_point, pre.quat), local=True)
        yield from self._gripper("close", 1., CLOSE_HOLD_S)
        self._carry(supported=True)  # cần tiếp xúc cả hai má
        self.holding = True
        yield from self._move("lift", pre, local=True)
        lift = float(task.object_pose().pos[2] - start_z)
        if lift < task.p.min_lift_m or not self.grasp.grasped(env.sim.data):
            raise EpisodeAborted("expert_failed", f"lift: expected {task.p.min_lift_m:g} m with both jaws, "
                                                  f"measured {lift:.3f} m")
        self._carry(supported=False)
        above, release = yield from self._transfer()
        self._carry(supported=True)
        yield from self._move("lower", release, local=True)
        if not self.grasp.grasped(env.sim.data):
            raise EpisodeAborted("expert_failed", "lower: lost bilateral grasp before release")
        self.holding = False
        self.grasp.release()
        yield from self._gripper("open", 0., OPEN_HOLD_S)
        yield from self._move("retreat", above, local=True)
        self.plan_info.update(lift_m=lift, release=self.release_info,
                              planning_time_s=sum(r["planning_time_s"] for r in self.routes.values()),
                              **{f"{k}_waypoints": r["waypoints"] for k, r in self.routes.items() if "waypoints" in r},
                              transfer_direct_blocked=self.routes["transfer"]["direct_blocked"])
