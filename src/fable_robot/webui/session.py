"""Simulation session behind the web UI. One thread owns the Environment (MuJoCo state and GL renderers) and runs
every command; the web server only queues commands and reads the snapshots published here."""
from __future__ import annotations

import concurrent.futures
import copy
import json
import logging
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import urlsplit

import mujoco
import numpy as np

from fable_robot.config import ConfigError, RunConfig, available, deep_merge, dump_config, facing_sign, load_config
from fable_robot.kinematics.transforms import compose, invert, matrix_from_rpy, rpy_from_matrix
from fable_robot.planning.trajectory import timed_segment
from fable_robot.policies import create_policy
from fable_robot.policies.expert import PlanningError
from fable_robot.policies.pick_place_expert import GRIPPER_RAMP_STEPS
from fable_robot.runtime import edge_client, edge_local
from fable_robot.runtime.inference import run_episode
from fable_robot.runtime.runner import make_loop, make_safety
from fable_robot.simulation.environment import Environment
from fable_robot.tasks.language import example_instructions
from fable_robot.tasks.plan import baseline_plan
from fable_robot.types import Pose, Trajectory
from fable_robot.webui.drawing import add_axes, add_points, add_polyline, add_solids, draw_search, encode_jpeg

log = logging.getLogger("fable_robot.webui")

PROFILE_CHOICES = ("scene", "task", "planner", "kinematics", "camera")
MOTION_COMMANDS = ("move_joints", "move_flange", "home", "gripper", "execute_plan")
PLANNER_PARAMS = {"speed_scale", "min_clearance_m", "via_height_m"}
CARTESIAN_PARAMS = {"timeout_s", "resolution_m", "inflation_m", "attempts"}
MESSAGES_KEPT = 30
VIEW_ACTIONS = {"rotate": mujoco.mjtMouse.mjMOUSE_ROTATE_V, "pan": mujoco.mjtMouse.mjMOUSE_MOVE_V,
                "zoom": mujoco.mjtMouse.mjMOUSE_ZOOM}
TASK_TARGET_RGBA = (1.0, 1.0, 1.0, 0.9)  # trắng: khác màu trục và đường plan trong khung nhìn
# nơi chạy VLM -> (tên hiển thị, trường URL của service edge trong WebUIProfile)
VLM_BACKENDS = {"laptop": ("laptop", "vlm_laptop_url"), "uno_q": ("Arduino UNO Q", "vlm_board_url")}
VLM_PUBLIC = ("id", "state", "phase", "backend", "label", "url", "instruction", "steps", "rule_steps", "objects",
              "warnings", "timings_ms", "model", "error", "round_trip_s", "startup_s", "motion")
# khối kỹ năng của chuỗi gắp-thả (popup VLM) -> giai đoạn của expert gắp-thả; "home" do web UI nối sau khi thả
PICK_PLACE_SKILLS = {"approach": ("pre-grasp",), "pick": ("descend", "close", "lift"), "transfer": ("transfer",),
                     "place": ("lower", "open", "retreat"), "home": ("home",)}
SKILL_OF_STAGE = {stage: skill for skill, stages in PICK_PLACE_SKILLS.items() for stage in stages}


class CommandError(ValueError):
    """A refused command; the message is shown to the operator."""


class BusyError(CommandError):
    """A command that needs a resting robot arrived during a motion."""


class PlanFailed(CommandError):
    """A pick-and-place dry run that failed; ``skill`` is the PICK_PLACE_SKILLS block it failed in."""

    def __init__(self, message: str, skill: str):
        super().__init__(message)
        self.skill = skill


@dataclass
class Command:
    name: str
    args: dict
    future: concurrent.futures.Future


def jsonable(value):
    """Plain JSON types for numpy scalars and arrays inside dicts and lists."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def numbers(args: dict, key: str, n: int) -> np.ndarray:
    """``n`` finite numbers from ``args[key]``."""
    value = args.get(key)
    if not isinstance(value, (list, tuple)) or len(value) != n or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
        raise CommandError(f"{key} must be a list of {n} numbers")
    out = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(out)):
        raise CommandError(f"{key} must contain finite numbers")
    return out


def plan_failure(name: str, info: dict) -> str:
    """Refusal text of a failed plan: the planner's reason, then every candidate route's reason in the order tried."""
    text = f"planning with {name} failed: {info.get('reason')}"
    tried = list(dict.fromkeys(info.get("candidate_reasons", [])))
    return f"{text} (candidate routes: {', '.join(tried)})" if tried else text


def operator_velocity(env, scale: float) -> np.ndarray:
    """Joint speed of operator moves: ``scale`` of the robot limits, at most half of the steady speed each simulated
    actuator holds against its joint damping (UR3e wrists: 9 N m against 8 N m s/rad, about 1.1 rad/s)."""
    m, robot = env.sim.model, env.robot
    limited = m.actuator_forcelimited[robot.act_ids].astype(bool)
    force = np.where(limited, m.actuator_forcerange[robot.act_ids, 1], np.inf)
    damping = m.dof_damping[robot.dof_adr]
    held = np.full(robot.dof, np.inf)
    moving = damping > 0
    held[moving] = (force[moving] - m.dof_frictionloss[robot.dof_adr][moving]) / damping[moving]
    return np.minimum(robot.max_velocity * scale, 0.5 * held)


def search_counts(searches: list[dict]) -> dict:
    """Size of the kept Cartesian searches for the plan summary: RRT tree nodes and A* expanded voxels."""
    out = {}
    nodes = sum(len(edges) + 1 for s in searches for edges in s.get("rrt_trees", []))
    expanded = sum(len(s["astar_expanded"]) for s in searches if "astar_expanded" in s)
    if nodes:
        out["rrt_nodes"] = nodes
    if expanded:
        out["astar_expanded"] = expanded
    return out


def flange_target(args: dict) -> Pose:
    """J6 flange pose in the base frame from ``xyz_mm`` and ``rpy_deg`` (roll, pitch, yaw about fixed x, y, z)."""
    xyz = numbers(args, "xyz_mm", 3) / 1000.0
    rpy = np.radians(numbers(args, "rpy_deg", 3))
    return Pose.from_matrix(xyz, matrix_from_rpy(rpy))


def selection_of(cfg: RunConfig) -> dict:
    """Profile names and seed that rebuild ``cfg`` from its source."""
    return {"scene": cfg.scene.name, "task": cfg.task.name, "planner": cfg.planner.name,
            "kinematics": cfg.kinematics.name, "camera": cfg.camera.name, "seed": cfg.seed}


def planner_params(cfg: RunConfig) -> dict:
    p = cfg.planner
    out = {k: getattr(p, k) for k in sorted(PLANNER_PARAMS)}
    out["cartesian"] = {k: getattr(p.cartesian, k) for k in sorted(CARTESIAN_PARAMS)} if p.cartesian else None
    return out


class SimSession:
    """Environment of the web UI, owned by one thread; other threads submit commands and read snapshots."""

    def __init__(self, cfg: RunConfig, source: tuple, run_dir: Path | None = None, *, realtime: bool = True):
        """``realtime`` False runs control steps as fast as possible (tests); the web UI keeps wall-clock pace."""
        self.cfg, self.source, self.run_dir, self.realtime = cfg, source, run_dir, realtime
        self.web = cfg.webui
        self.selection = selection_of(cfg)
        self.tweaks: dict = {}  # ghi đè trường giữ qua các lần dựng lại: tham số planner
        self.env: Environment | None = None
        self.safety = None
        self.rules = None
        self.renderer: mujoco.Renderer | None = None
        self.camera, self.view_ready = mujoco.MjvCamera(), False
        self.seed, self.episode_command = cfg.seed, {}
        self.reset_blocks: np.ndarray | None = None  # vị trí khối ngay sau reset của episode đang chạy
        self.motion: deque[np.ndarray] = deque()
        self.motion_label = ""
        self.motion_plan: dict | None = None    # kế hoạch đang thực thi: ghi tiến độ vào plan["run"]
        self.planning_skill: str | None = None  # khối kỹ năng đang chạy thử (lập kế hoạch gắp-thả)
        self.state, self.halted = "starting", False
        self.messages: deque[dict] = deque(maxlen=MESSAGES_KEPT)
        self.plan: dict | None = None
        self.episode_id = 0          # tăng mỗi lần reset/dựng lại: kết quả VLM về muộn biết cảnh đã đổi
        self.vlm: dict | None = None  # request VLM gần nhất và kết quả của nó (thread sở hữu)
        self.vlm_count = 0
        self.laptop_edge = edge_local.local_edge(self.web, run_dir)  # tiến trình VLM do web UI chạy trên laptop
        self.rtf, self.rtf_wall, self.rtf_sim, self.next_t = 0.0, 0.0, 0.0, 0.0
        # chia sẻ giữa các thread: chỉ đọc/ghi dưới self.lock, hoặc là hàng đợi/Event an toàn luồng
        self.lock = threading.Lock()
        self.commands: queue.Queue[Command] = queue.Queue()
        self.vlm_results: queue.Queue[dict] = queue.Queue()  # worker HTTP -> thread sở hữu
        self.stop_requested = threading.Event()
        self.quit = threading.Event()
        self.view_events: deque[tuple[str, float, float]] = deque()
        self.target: Pose | None = None
        self.overlay = {"plan": True, "s2": False, "task": True, "search": True}
        self.clients = 0
        self.version = 0
        self.info: dict = {"version": 0, "selection": dict(self.selection), "options": self._options()}
        self.telemetry: tuple[int, str] = (0, "")
        self.frames: dict[str, tuple[int, bytes]] = {}
        self.seq = 0
        self.due = {"telemetry": 0.0, "viewer": 0.0, "cameras": 0.0}
        self.thread: threading.Thread | None = None

    # --- gọi từ thread khác ---

    def start(self) -> None:
        self.thread = threading.Thread(target=self._main, name="sim-session", daemon=True)
        self.thread.start()

    def close(self, timeout_s: float = 10.0) -> None:
        self.quit.set()
        if self.thread is not None:
            self.thread.join(timeout_s)
            if self.thread.is_alive():
                log.warning("simulation thread did not stop within %.0f s", timeout_s)

    def submit(self, name: str, args: dict | None = None) -> concurrent.futures.Future:
        """Queue a command for the owner thread; the future resolves to its result or a CommandError."""
        future: concurrent.futures.Future = concurrent.futures.Future()
        if not isinstance(name, str) or not (args is None or isinstance(args, dict)):
            future.set_exception(CommandError("a command needs a name and an object of arguments"))
            return future
        self.commands.put(Command(name, dict(args or {}), future))
        return future

    def request_stop(self) -> None:
        """Software stop: cancel queued motions, drop the running motion, hold the measured joints."""
        self.stop_requested.set()

    def add_view_event(self, action: str, dx: float, dy: float) -> None:
        """Mouse drag or wheel on the viewer, as a fraction of the image height."""
        if action in VIEW_ACTIONS and np.isfinite(dx) and np.isfinite(dy):
            self.view_events.append((action, float(np.clip(dx, -1, 1)), float(np.clip(dy, -1, 1))))

    def set_target(self, args: dict | None) -> None:
        """Flange target drawn in the viewer; None or an incomplete entry clears it."""
        try:
            pose = None if not args else flange_target(args)
        except CommandError:  # ô nhập đang gõ dở: chỉ bỏ hình xem trước, không có lệnh nào bị ảnh hưởng
            pose = None
        with self.lock:
            self.target = pose

    def set_overlay(self, plan: bool, s2: bool, task: bool = True, search: bool = True) -> None:
        with self.lock:
            self.overlay = {"plan": bool(plan), "s2": bool(s2), "task": bool(task), "search": bool(search)}

    def add_client(self, delta: int) -> None:
        with self.lock:
            self.clients += delta

    def snapshot(self) -> tuple[tuple[int, str], dict[str, tuple[int, bytes]]]:
        with self.lock:
            return self.telemetry, dict(self.frames)

    def describe(self) -> dict:
        with self.lock:
            return self.info

    # --- thread sở hữu: vòng chính ---

    def _main(self) -> None:
        self.open()
        self.next_t = self.rtf_wall = time.perf_counter()
        while not self.quit.is_set():
            try:
                self.tick()
            except Exception:  # lỗi lập trình: dừng vật lý và báo; vẫn nhận lệnh cấu hình lại để thoát trạng thái này
                log.exception("simulation step failed")
                self.motion.clear()
                self._end_plan_run("error", "simulation step failed")
                self.halted = True
                self._set_state("error", "simulation step failed and physics is halted; see the server log", "error")
            self._pace()
        self.shutdown()

    def open(self) -> None:
        """Build the first environment (owner thread); after a failure the session waits for another configuration."""
        try:
            self._build(self.cfg)
        except (ConfigError, ValueError, NotImplementedError) as e:
            self._set_state("error", f"cannot build the simulation: {e}", "error")
            self._update_info()
        self._publish(force=True)

    def tick(self) -> None:
        """One control period: VLM answers, queued commands, one validated reference, then snapshots (owner thread)."""
        self._collect_vlm()
        self._run_commands()
        if self.env is not None and not self.halted:
            self._control_step()
        self._publish()

    def _pace(self) -> None:
        """Hold the loop to wall clock (one control period per step) and measure the real-time factor."""
        now = time.perf_counter()
        sim = self.env.sim.time() if self.env is not None else 0.0
        if now - self.rtf_wall >= 1.0 or sim < self.rtf_sim:
            self.rtf = max(0.0, (sim - self.rtf_sim) / (now - self.rtf_wall)) if sim >= self.rtf_sim else 0.0
            self.rtf_wall, self.rtf_sim = now, sim
        self.next_t += self.env.dt if self.env is not None else 0.04
        delay = self.next_t - time.perf_counter()
        if delay > 0 and self.realtime:
            time.sleep(delay)
        elif delay < -0.5:  # sau một việc dài (lập kế hoạch) không chạy bù: tiếp tục từ lúc này
            self.next_t = time.perf_counter()

    def shutdown(self) -> None:
        """Fail queued commands, release the renderer and the environment (owner thread)."""
        while not self.commands.empty():
            cmd = self.commands.get_nowait()
            if cmd.future.set_running_or_notify_cancel():
                cmd.future.set_exception(CommandError("the session is closing"))
        edge_local.stop(self.laptop_edge)
        self._close_env()

    def _close_env(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
        if self.env is not None:
            self.env.close()
            self.env = None

    def _note(self, text: str, level: str = "info") -> None:
        self.messages.append({"time": time.strftime("%H:%M:%S"), "level": level, "text": text})
        {"error": log.error, "warn": log.warning}.get(level, log.info)("%s", text)

    def _set_state(self, state: str, text: str | None = None, level: str = "info") -> None:
        self.state = state
        if text:
            self._note(text, level)

    # --- lệnh ---

    def _run_commands(self) -> None:
        while not self.commands.empty():
            cmd = self.commands.get_nowait()
            if not cmd.future.set_running_or_notify_cancel():
                continue
            try:
                if self.stop_requested.is_set() and cmd.name in MOTION_COMMANDS:
                    raise CommandError("cancelled by STOP")
                result = self._execute(cmd.name, cmd.args)
            except CommandError as e:
                self._note(f"{cmd.name}: {e}", "error")
                cmd.future.set_exception(e)
            except Exception as e:  # lỗi lập trình: ghi traceback, báo cho trình duyệt; robot giữ reference cuối
                log.exception("command %s failed", cmd.name)
                self.motion.clear()
                self._end_plan_run("error", f"command {cmd.name} failed")
                if self.state == "planning":
                    self.state = "ready"
                self._note(f"{cmd.name}: internal error {type(e).__name__}: {e}", "error")
                cmd.future.set_exception(e)
            else:
                cmd.future.set_result(jsonable(result))

    def _execute(self, name: str, args: dict):
        handlers = {
            "configure": self._configure, "reset": self._reset, "instruction": self._instruction,
            "move_joints": self._move_joints, "move_flange": self._move_flange, "home": self._home,
            "gripper": self._gripper, "set_planner": self._set_planner, "plan": self._plan,
            "execute_plan": self._execute_plan, "clear_plan": self._clear_plan,
            "compare_planners": self._compare_planners, "vlm_plan": self._vlm_plan, "plan_vlm": self._plan_vlm,
        }
        handler = handlers.get(name)
        if handler is None:
            raise CommandError(f"unknown command {name!r}; available: {sorted(handlers)}")
        if self.env is None and name != "configure":
            raise CommandError("no simulation is running; apply a configuration first")
        if self.motion:
            raise BusyError("the robot is moving; press STOP or wait for the motion to finish")
        if self.halted and name in MOTION_COMMANDS:
            raise CommandError("physics is halted after an error; reset the scene or apply a configuration")
        try:
            return handler(args)
        except ConfigError as e:  # cấu hình không hợp lệ: báo lý do, không đổi gì
            raise CommandError(str(e)) from None

    # --- cấu hình ---

    def _load(self, selection: dict | None = None, tweaks: dict | None = None) -> RunConfig:
        """Config from the source with the session's profile choices and field tweaks."""
        path, overrides = self.source
        cli = deep_merge(overrides, {"overrides": self.tweaks if tweaks is None else tweaks})
        cli = deep_merge(cli, self.selection if selection is None else selection)
        try:
            return load_config(path, cli)
        except ConfigError as e:
            raise CommandError(f"configuration refused: {e}") from None

    def _selection_from(self, args: dict) -> dict:
        """Current selection updated with ``args``."""
        allowed = set(PROFILE_CHOICES) | {"seed"}
        unknown = sorted(set(args) - allowed)
        if unknown:
            raise CommandError(f"unknown configuration field(s) {unknown}; allowed: {sorted(allowed)}")
        for key in PROFILE_CHOICES:
            if key in args and (not isinstance(args[key], str) or not args[key]):
                raise CommandError(f"{key} must name a profile")
        seed = args.get("seed", 0)
        if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**31:
            raise CommandError("seed must be an integer in 0..2147483647")
        return {**self.selection, **args}

    def _configure(self, args: dict) -> dict:
        selection = self._selection_from(args)
        # tham số planner chỉ giữ khi vẫn dùng planner đó
        tweaks = copy.deepcopy(self.tweaks) if selection["planner"] == self.selection["planner"] else {}
        cfg = self._load(selection, tweaks=tweaks)
        command = {k: v for k, v in self.episode_command.items() if k == "instruction"}
        try:
            self._build(cfg, command)
        except (ConfigError, ValueError, NotImplementedError) as e:  # cảnh không dựng được: giữ phiên đang chạy
            raise CommandError(f"configuration refused: {e}") from None
        self.tweaks = tweaks
        self._update_info()
        return self.describe()

    def _build(self, cfg: RunConfig, command: dict | None = None) -> None:
        env = Environment(cfg, render=True)
        try:
            renderer = mujoco.Renderer(env.sim.model, cfg.webui.viewer_height, cfg.webui.viewer_width)
        except Exception:
            env.close()
            raise
        self._close_env()
        self.env, self.renderer, self.cfg, self.web = env, renderer, cfg, cfg.webui
        self.selection, self.halted, self.plan = selection_of(cfg), False, None
        with self.lock:
            self.frames = {}  # camera đã tắt không còn khung hình cũ
        if not self.view_ready:  # giữ góc nhìn người dùng đã chỉnh qua các lần dựng lại
            self._default_view()
            self.view_ready = True
        try:
            self._start_episode(cfg.seed, command or {})
        except ConfigError as e:
            self._note(f"previous instruction dropped: {e}", "warn")
            self._start_episode(cfg.seed, {})
        if self.run_dir is not None:
            (self.run_dir / "config.yaml").write_text(dump_config(cfg))
            (self.run_dir / "scene.xml").write_text(env.scene_mjcf)
        self._set_state("ready", f"{cfg.robot.name} + {cfg.gripper.name}, scene {cfg.scene.name}, task {cfg.task.name}, "
                                 f"planner {cfg.planner.name}, cameras {list(cfg.camera.cameras)}")

    def _default_view(self) -> None:
        """Free camera in front of the robot, slightly to the side, framing the arm, the blocks and the drop zones."""
        ws = self.cfg.robot.workspace
        xs, ys = [*ws.x, *ws.place_x], [*ws.y, *ws.place_y]
        ahead = facing_sign(ws) > 0  # robot quay mặt về +x
        mujoco.mjv_defaultFreeCamera(self.env.sim.model, self.camera)
        # nhìn vào giữa đế robot và mép xa của vùng làm việc, từ phía trước robot; góc chọn từ ảnh render thử
        self.camera.lookat[:] = [(max(xs) if ahead else min(xs)) / 2.0, (min(ys) + max(ys)) / 2.0,
                                 ws.surface_height_m + 0.22]
        self.camera.distance, self.camera.azimuth, self.camera.elevation = 1.45, 200.0 if ahead else 20.0, -24.0

    def _set_planner(self, args: dict) -> dict:
        """Planner and its main parameters, applied without rebuilding the scene."""
        name = args.get("name", self.selection["planner"])
        params = args.get("params") or {}
        if name not in available("planner"):
            raise CommandError(f"unknown planner {name!r}; available: {available('planner')}")
        if not isinstance(params, dict) or not set(params) <= PLANNER_PARAMS | {"cartesian"}:
            raise CommandError(f"planner params: allowed {sorted(PLANNER_PARAMS)} and cartesian")
        cart = params.get("cartesian")
        if cart is not None and (not isinstance(cart, dict) or not set(cart) <= CARTESIAN_PARAMS):
            raise CommandError(f"planner cartesian params: allowed {sorted(CARTESIAN_PARAMS)}")
        tweaks = copy.deepcopy(self.tweaks)
        tweaks.pop("planner", None)
        clean = {k: v for k, v in params.items() if k != "cartesian" or v}
        if clean:
            tweaks["planner"] = clean
        cfg = self._load({**self.selection, "planner": name}, tweaks=tweaks)
        env = self.env
        # dựng planner trước khi đổi gì: vùng tìm kiếm không chứa home hoặc đích của robot thì bị từ chối
        planner = env.make_planner(cfg.planner, collision=env.scene_collision)
        self.tweaks, self.cfg, self.env.cfg = tweaks, cfg, cfg
        self.selection["planner"] = name
        env.collision = env.scene_collision
        env.planner = planner  # expert reaching lập kế hoạch bằng env.planner
        self._new_validator()  # ngưỡng clearance của validator theo planner Cartesian
        self.plan = None
        self._update_info()
        self._note(f"planner {name} {planner_params(cfg)}")
        return {"planner": name, "params": planner_params(cfg)}

    # --- cảnh ---

    def _start_episode(self, seed: int, command: dict) -> None:
        self.motion.clear()
        self.episode_id += 1
        self.env.reset(seed, **command)
        self.reset_blocks = self._object_positions()
        self._new_validator()
        self.seed, self.episode_command, self.plan = seed, dict(command), None
        self.selection["seed"] = seed
        self._update_info()

    def _episode(self, seed: int, command: dict) -> dict:
        """Start an episode; an instruction the task refuses restores the previous one."""
        previous = (self.seed, self.episode_command)
        try:
            self._start_episode(seed, command)
        except ConfigError as e:
            self._start_episode(*previous)
            raise CommandError(str(e)) from None
        self.halted = False
        self._set_state("ready", f"scene seed {seed}: {self.env.task.instruction()}")
        return self.describe()

    def _new_validator(self) -> None:
        """Manual-control validator holding the measured joints and the applied gripper command, under the task's
        contact rules."""
        env = self.env
        env.collision = env.scene_collision  # mặc định của validator là luật của cảnh; luật của task đặt sau
        self.safety = make_safety(self.cfg, env)
        self.safety.reset(gripper=env.gripper.commanded())
        self._apply_rules()

    def _apply_rules(self) -> None:
        """Operator motions run under the task's contact rules (only the named block may be grasped by the jaw pads,
        TCP floor above the table)."""
        self.rules = self.env.task.contact_rules()
        if self.rules is not None:
            checker, floor = self.rules
            self.env.collision = checker
            self.safety.configure(replace(self.cfg.safety, min_tcp_height_m=floor), checker, None)

    def _reset(self, args: dict) -> dict:
        seed = args.get("seed", self.seed)
        if args.get("random"):
            seed = int(np.random.default_rng().integers(0, 2**31 - 1))
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise CommandError("seed must be a non-negative integer")
        return self._episode(seed, self.episode_command)

    def _instruction(self, args: dict) -> dict:
        text = args.get("text", "")
        if not isinstance(text, str):
            raise CommandError("text must be a sentence")
        return self._episode(self.seed, {"instruction": text.strip()} if text.strip() else {})

    # --- chuyển động thủ công ---

    def _start_motion(self, actions: np.ndarray, label: str, plan: dict | None = None) -> None:
        """Queue ``actions``; ``plan`` (the kept plan being executed) records how far its execution got."""
        self.motion = deque(np.asarray(actions, dtype=np.float32))
        self.motion_label = label
        self.motion_plan = plan
        if plan is not None:
            plan["run"] = {"done": 0, "end": None, "reason": ""}  # end: done | rejected | stopped | error
        self._set_state("moving", f"{label}: {len(actions)} steps ({len(actions) * self.env.dt:.1f} s)")

    def _end_plan_run(self, end: str, reason: str = "") -> None:
        if self.motion_plan is not None:
            self.motion_plan["run"].update(end=end, reason=reason)
            self.motion_plan = None

    def _joint_motion(self, q: np.ndarray, label: str) -> dict:
        env, s, w = self.env, self.safety, self.web
        names = self.cfg.robot.joint_names
        outside = [n for n, v, lo, hi in zip(names, q, s.lo, s.hi) if not lo <= v <= hi]
        if outside:
            raise CommandError(f"joint target outside the software limits (margin included): {', '.join(outside)}")
        # nối tiếp reference đang giữ để vận tốc và gia tốc lệnh liên tục
        path = timed_segment(s.last[:-1], q, operator_velocity(env, w.joint_speed_scale),
                             env.robot.max_acceleration * w.joint_speed_scale, self.cfg.controller.frequency_hz,
                             w.min_motion_s)
        hit = env.collision.path_collision(path)
        if hit.in_collision:
            raise CommandError(f"joint path in collision: {hit.contacts[:3]}")
        self._start_motion(Trajectory(path, np.full(len(path), float(s.last[-1])), env.dt).actions, label)
        return {"steps": len(path), "duration_s": len(path) * env.dt}

    def _move_joints(self, args: dict) -> dict:
        return self._joint_motion(np.radians(numbers(args, "q_deg", self.env.robot.dof)), "joint move")

    def _home(self, args: dict) -> dict:
        return self._joint_motion(self.env.robot.home.copy(), "home")

    def _flange_to_tcp(self, target: Pose) -> Pose:
        flange, tcp = self.env.robot.flange_pose(), self.env.robot.tcp_pose()
        # TCP gắn cứng với flange: đích TCP = đích flange * flange_T_tcp đo trên model
        flange_T_tcp = compose(*invert(flange.pos, flange.quat), tcp.pos, tcp.quat)
        return Pose(*compose(target.pos, target.quat, *flange_T_tcp))

    def _planned(self, profile, target: Pose, label: str, trace: dict | None = None):
        """Plan from the measured joints under the validator's contact rules and TCP floor; the simulation waits for
        the planner. ``trace`` receives a Cartesian search."""
        env, s = self.env, self.safety
        self._set_state("planning", f"{label} with {profile.name}")
        self._publish(force=True)
        planner = env.make_planner(profile, s.cfg, env.collision)
        extra = {"trace": trace} if trace is not None and profile.cartesian is not None else {}
        try:
            plan = planner.plan_to_pose(env.robot.read_state().q, target, env.rng, gripper=float(s.last[-1]), **extra)
        finally:
            self.state = "ready"
        return plan, planner

    def _plan_summary(self, plan, name: str) -> dict:
        out = {"planner": name, "success": plan.success}
        out.update({k: v for k, v in plan.info.items() if isinstance(v, (bool, int, float, str))})
        if not plan.success and plan.info.get("candidate_reasons"):
            out["candidates"] = ", ".join(dict.fromkeys(plan.info["candidate_reasons"]))
        if plan.success:
            tcp = np.array([self.env.kinematics.forward(q).pos for q in plan.trajectory.joints])
            out.update(steps=len(plan.trajectory), duration_s=len(plan.trajectory) * self.env.dt,
                       tcp_path_m=float(np.linalg.norm(np.diff(tcp, axis=0), axis=1).sum()))
        return out

    def _move_flange(self, args: dict) -> dict:
        target = self._flange_to_tcp(flange_target(args))
        name = self.cfg.planner.name
        plan, _ = self._planned(self.cfg.planner, target, "planning a flange move")
        if self.stop_requested.is_set():
            raise CommandError("cancelled by STOP")
        if not plan.success:
            raise CommandError(plan_failure(name, plan.info))
        self._start_motion(plan.trajectory.actions, f"flange move ({name})")
        return {"plan": self._plan_summary(plan, name), "steps": len(plan.trajectory),
                "duration_s": len(plan.trajectory) * self.env.dt}

    def _gripper(self, args: dict) -> dict:
        value = args.get("value")
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0.0 <= value <= 1.0:
            raise CommandError("gripper value must be a number in [0, 1] (0 = open, 1 = closed)")
        if value and not self.cfg.gripper.actuators:
            raise CommandError(f"gripper {self.cfg.gripper.name} is a rigid tool: it cannot close")
        s = self.safety
        g = np.linspace(float(s.last[-1]), float(value), GRIPPER_RAMP_STEPS + 1)[1:]
        q = np.repeat(s.last[None, :-1], len(g), axis=0)
        self._start_motion(Trajectory(q, g, self.env.dt).actions, f"gripper to {value:g}")
        return {"steps": len(g), "duration_s": len(g) * self.env.dt}

    def _control_step(self) -> None:
        env, s = self.env, self.safety
        if self.stop_requested.is_set():
            self.stop_requested.clear()
            self.motion.clear()
            self._end_plan_run("stopped", "STOP")
            env.robot.stop()
            s.resync()
            self._set_state("ready", "STOP: motion dropped, holding the measured joints", "warn")
        action = None
        if self.motion:
            candidate = self.motion.popleft()
            if self.rules is not None:
                env.task.track_contacts()  # trạng thái kẹp đo trước khi kiểm tra action
            verdict = s.check(candidate)
            if verdict.ok:
                action = candidate
                if self.motion_plan is not None:
                    self.motion_plan["run"]["done"] += 1
                if not self.motion:
                    s.register_hold()
                    self._end_plan_run("done")
                    self._set_state("ready", f"{self.motion_label}: done")
            else:
                self.motion.clear()
                self._end_plan_run("rejected", verdict.reason)
                s.register_hold()
                self._set_state("ready", f"{self.motion_label}: action rejected ({verdict.reason}); holding the last "
                                         "accepted reference", "error")
        env.step(s.hold_action() if action is None else action)

    # --- lập kế hoạch ---

    def _plan_target(self, args: dict) -> Pose:
        if args.get("target", "flange") == "task":
            return self.env.task.target_tcp_pose()  # tư thế tiền-gắp của khối đích
        return self._flange_to_tcp(flange_target(args))

    def _object_positions(self) -> np.ndarray:
        task = self.env.task
        return np.array([task.object_pose(i).pos for i in range(task.n_objects)])

    def _plan(self, args: dict) -> dict:
        """Plan to the flange target or the task's pre-grasp pose and keep it for display and execution; the task
        target of pick/place is the whole grasp-and-place chain."""
        if args.get("target", "flange") == "task" and self.env.task.name == "pick_place":
            return self._plan_pick_place()
        target = self._plan_target(args)
        name = self.cfg.planner.name
        search: dict = {}
        plan, planner = self._planned(self.cfg.planner, target, "planning a preview", trace=search)
        summary = self._plan_summary(plan, name)
        if not plan.success:
            self.plan = None
            raise CommandError(plan_failure(name, plan.info))
        cartesian = self.cfg.planner.cartesian
        self.plan = {"actions": plan.trajectory.actions, "summary": summary,
                     "tcp": np.array([self.env.kinematics.forward(q).pos for q in plan.trajectory.joints]),
                     "route": np.array(plan.info.get("cartesian_waypoints_m", [])),
                     "raw": np.array(plan.info.get("raw_waypoints_m", [])), "p1": plan.info.get("p1_m"),
                     "solids": planner.snapshot().solids if cartesian is not None else (),
                     "margin": cartesian.inflation_m if cartesian is not None else 0.0,
                     "start_q": self.env.robot.read_state().q.copy(), "objects": self._object_positions(),
                     "executed": False, "search": [search] if search else []}
        summary.update(search_counts(self.plan["search"]))
        self._note(f"plan ({name}): {summary.get('steps')} steps, {summary.get('planning_time_s', 0):.2f} s planning")
        return summary

    def _plan_pick_place(self, command: dict | None = None, perceived: tuple | None = None) -> dict:
        """Whole pick-and-place: the stage-wise expert (each stage planned from the measured state) runs once from the
        reset scene while the simulation waits, its accepted references are kept and the scene is reset again.
        ``command`` (reset arguments) defaults to the episode's; ``perceived`` = (position_m, yaw_rad) of the target
        block as perception measured it replaces the simulator's pose as the expert's grasp target."""
        env, name = self.env, self.cfg.planner.name
        seed, command = self.seed, dict(self.episode_command if command is None else command)
        policy = create_policy(self.cfg, env)  # planner khớp (expert) bị từ chối: các giai đoạn cần A* hoặc RRT
        env.collision = env.scene_collision  # như episode: validator bắt đầu từ luật của cảnh
        _, queue, safety = make_loop(self.cfg, env, policy)
        policy.traces = {}  # cây RRT / ô A* của các giai đoạn tự do (pre-grasp, transfer)
        actions, tcp, stages = [], [], []

        def record() -> bool:
            # stop_on_rejection: mọi bước đã chạy đều là action được chấp nhận, đúng bằng safety.last
            context = policy.stage_context()
            actions.append(safety.last.copy())
            tcp.append(env.robot.tcp_pose().pos.copy())
            stages.append(context.name if context is not None else "")
            skill = SKILL_OF_STAGE.get(stages[-1])
            if skill is not None and skill != self.planning_skill:
                self.planning_skill = skill
                self._publish(force=True)  # trang thấy khối kỹ năng đang được chạy thử
            return not (self.stop_requested.is_set() or self.quit.is_set())

        def failed_in() -> str:
            # khối của bước cuối đã chạy thử: nơi expert dừng (tuột khối, kẹp trượt, thả không ổn định...)
            return SKILL_OF_STAGE.get(stages[-1], "approach") if stages else "approach"

        self._set_state("planning", f"dry run of the whole pick-and-place with {name}")
        self.planning_skill = "approach"
        self._publish(force=True)
        t0 = time.perf_counter()
        try:
            if perceived is not None:
                # dựng đích sau reset của đúng episode sẽ chạy thử: hướng kẹp xếp theo TCP ở tư thế reset, như đích task
                env.reset(seed, **command)
                policy.target = env.task.perceived_target(*perceived)
            result = run_episode(env, queue, safety, seed, command=command, on_step=record, stop_on_rejection=True,
                                 max_steps=self.cfg.policy.max_episode_steps)
            if result.success:  # thả xong thì về home; kiểm tra với cảnh như lúc vừa thả
                try:
                    home = self._home_after_place(actions[-1])
                except CommandError as e:
                    raise PlanFailed(str(e), "home") from None
                actions.extend(home)
                tcp.extend(env.kinematics.forward(a[:-1]).pos for a in home)
                stages.extend(["home"] * len(home))
        except PlanningError as e:
            result, error = None, e.info
        finally:
            self._start_episode(seed, command)  # cảnh về đúng trạng thái reset mà lần chạy thử bắt đầu
            self.state, self.planning_skill = "ready", None
        dry_run_s = time.perf_counter() - t0
        if result is None:  # "<giai đoạn>:<lý do của từng tư thế thử>"
            stage, _, reasons = str(error.get("reason")).partition(":")
            tried = reasons.split(",") if reasons else [stage]
            stage = error.get("stage", stage)
            raise PlanFailed(f"planning with {name} failed: {tried[-1]} (stage {stage}; candidate routes: "
                             f"{', '.join(tried)})", SKILL_OF_STAGE.get(stage, failed_in()))
        if result.termination == "operator_stop":
            self.stop_requested.clear()  # STOP đã dùng để hủy lần chạy thử, không áp lên chuyển động sau
            raise PlanFailed("cancelled by STOP", failed_in())
        if not result.success:
            raise PlanFailed(f"the pick-and-place dry run with {name} did not succeed: {result.termination} "
                             f"({result.error or result.final})", failed_in())
        counts = {}
        for stage in stages:
            counts[stage] = counts.get(stage, 0) + 1
        tcp = np.array(tcp)
        starts = [i for i in range(len(stages)) if i == 0 or stages[i] != stages[i - 1]]
        summary = {"planner": name, "success": True, "route": f"pick_place expert ({name})", "steps": len(actions),
                   "grasp_target": "perception" if perceived is not None else "simulator",
                   "duration_s": len(actions) * env.dt,
                   "tcp_path_m": float(np.linalg.norm(np.diff(tcp, axis=0), axis=1).sum()),
                   "planning_time_s": float(policy.plan_info.get("planning_time_s", 0.0)), "dry_run_s": dry_run_s,
                   "stages": ", ".join(f"{k} {v}" for k, v in counts.items()), "lift_m": policy.plan_info.get("lift_m"),
                   "min_clearance_m": result.min_clearance_m, "skills": self._skill_blocks(stages, policy)}
        self.plan = {"actions": np.asarray(actions, dtype=np.float32), "summary": summary, "tcp": tcp,
                     "route": np.empty((0, 3)), "raw": np.empty((0, 3)), "p1": None, "marks": tcp[starts],
                     "solids": (), "margin": 0.0, "start_q": env.robot.read_state().q.copy(),
                     "objects": self._object_positions(), "executed": False, "reset": (seed, dict(command)),
                     "search": list(policy.traces.values()), "skills": [SKILL_OF_STAGE.get(s, "") for s in stages]}
        summary.update(search_counts(self.plan["search"]))
        self._note(f"plan ({name}): whole pick-and-place, {len(actions)} steps, dry run {dry_run_s:.1f} s")
        return summary

    def _skill_blocks(self, stages: list[str], policy) -> list[dict]:
        """One entry per PICK_PLACE_SKILLS block of a dry run: its range in the actions (start, steps), duration,
        planning time and what the page shows about it (free-space route, lift, release)."""
        routes, info = policy.routes, policy.plan_info
        blocks = []
        for key, members in PICK_PLACE_SKILLS.items():
            index = [i for i, stage in enumerate(stages) if stage in members]
            # transfer_realigned: transfer lập lại khi điểm thả bị chặn lúc tới nơi
            own = [routes[k] for stage in members for k in (stage, f"{stage}_realigned") if k in routes]
            block = {"key": key, "start": index[0] if index else len(stages), "steps": len(index),
                     "duration_s": len(index) * self.env.dt, "planning_time_s": sum(r["planning_time_s"] for r in own)}
            if key in ("approach", "transfer") and own:
                block.update(route=own[0]["planner"], waypoints=own[0].get("waypoints"))
            elif key == "pick":
                block["lift_m"] = info.get("lift_m")
            elif key == "place" and info.get("release"):
                block.update(turn_deg=90 * info["release"]["turn"], shift_m=info["release"]["shift_m"])
            elif key == "home":
                block["route"] = "joint"
            blocks.append(block)
        return blocks

    def _home_after_place(self, last: np.ndarray) -> np.ndarray:
        """Joint-space return home from the last accepted reference of a place (gripper kept open), at the operator
        joint speed and checked against the scene as the place left it."""
        env, w = self.env, self.web
        path = timed_segment(last[:-1], env.robot.home, operator_velocity(env, w.joint_speed_scale),
                             env.robot.max_acceleration * w.joint_speed_scale, self.cfg.controller.frequency_hz,
                             w.min_motion_s)
        hit = env.scene_collision.path_collision(path)
        if hit.in_collision:
            raise CommandError(f"the return home after the place is in collision: {hit.contacts[:3]}")
        return Trajectory(path, np.full(len(path), float(last[-1])), env.dt).actions

    def _execute_plan(self, args: dict) -> dict:
        p = self.plan
        if p is None:
            raise CommandError("no plan to execute: plan first")
        if "vlm_id" in args and p.get("vlm_id") != args["vlm_id"]:  # popup VLM chỉ chạy kế hoạch của kết quả nó hiện
            raise CommandError("the current plan is not the plan of this VLM answer: plan it again")
        moved = np.abs(self.env.robot.read_state().q - p["start_q"]).max() > 1e-3
        if moved or np.abs(self._object_positions() - p["objects"]).max() > 1e-3:
            self.plan = None
            raise CommandError("the plan is stale (the robot or a block moved since planning): plan again")
        if p.get("reset") is not None:
            # chuỗi gắp-thả là action vòng hở: bắt đầu lại đúng cảnh reset của lần chạy thử để vật lý trùng khớp
            self._start_episode(*p["reset"])
            self.plan = p
        self._start_motion(p["actions"], f"planned move ({p['summary']['planner']})", plan=p)
        p["executed"] = True  # vẫn vẽ đường đã chạy; lần thực thi sau sẽ bị từ chối vì điểm đầu đã cũ
        return {"steps": len(p["actions"]), "duration_s": len(p["actions"]) * self.env.dt}

    def _clear_plan(self, args: dict) -> dict:
        self.plan = None
        return {}

    def _compare_planners(self, args: dict) -> dict:
        """Plan to the same target with every planner profile at its default parameters; nothing moves."""
        target = self._plan_target(args)
        rows = []
        tweaks = {k: v for k, v in self.tweaks.items() if k != "planner"}
        for name in available("planner"):
            cfg = self._load({**self.selection, "planner": name}, tweaks=tweaks)
            plan, _ = self._planned(cfg.planner, target, f"comparing planners ({name})")
            rows.append(self._plan_summary(plan, name))
            if self.stop_requested.is_set():
                break
        self._note(f"compared {len(rows)} planners")
        return {"rows": rows}

    # --- VLM trên service edge (laptop hoặc Arduino UNO Q) ---

    def _vlm_plan(self, args: dict) -> dict:
        """Send the eih frame and an English instruction to the edge service of ``backend``; the answer arrives later
        (``_collect_vlm``) while the simulation keeps running."""
        backend = args.get("backend")
        if backend not in VLM_BACKENDS:
            raise CommandError(f"backend must be one of {sorted(VLM_BACKENDS)}")
        text = args.get("instruction")
        if not isinstance(text, str) or not text.strip():
            raise CommandError("instruction must be a sentence")
        text = text.strip()
        if not text.isascii():
            raise CommandError("the VLM takes English sentences only")
        if self.vlm is not None and self.vlm["state"] == "running":
            raise CommandError("a VLM request is already running; wait for its answer")
        label, field = VLM_BACKENDS[backend]
        url = getattr(self.web, field)
        self.vlm_count += 1
        try:
            parts = edge_client.frame_parts(self.env, text, f"webui-{self.vlm_count}")
        except ValueError as e:
            raise CommandError(str(e)) from None
        self.vlm = {"id": self.vlm_count, "state": "running", "phase": "request", "backend": backend, "label": label,
                    "url": url, "instruction": text, "started": time.perf_counter(), "episode": self.episode_id,
                    "q": self.env.robot.read_state().q.copy(), "blocks": self._object_positions()}
        # request vài giây: worker riêng gửi đi, không chạm Environment; thread này tiếp tục mô phỏng
        threading.Thread(target=self._vlm_worker, args=(self.vlm_count, backend, url, parts),
                         name=f"vlm-{self.vlm_count}", daemon=True).start()
        self._note(f"VLM on {label} ({url}): {text}")
        return {"id": self.vlm_count, "backend": backend, "url": url}

    def _vlm_worker(self, vlm_id: int, backend: str, url: str, parts: dict) -> None:
        """One VLM call (worker thread): start the laptop service if needed, then the HTTP request. Progress and the
        result go back through ``vlm_results`` only."""
        startup_s, t0 = 0.0, time.perf_counter()
        try:
            if backend == "laptop" and self.web.vlm_laptop_autostart:
                startup_s = edge_local.ensure_running(
                    self.laptop_edge, lambda: self.vlm_results.put({"id": vlm_id, "phase": "starting"}))
                if startup_s:
                    self.vlm_results.put({"id": vlm_id, "phase": "request"})
            t0 = time.perf_counter()
            reply = edge_client.read_reply(edge_client.post(url, "/v1/plan", parts, self.web.vlm_timeout_s),
                                           need_plan=True)
            result = {"reply": reply, "error": None}
        except edge_client.EdgeClientError as e:
            result = {"reply": None, "error": str(e)}
        except Exception as e:  # lỗi lập trình: ghi traceback, vẫn trả lỗi để request không treo ở "running"
            log.exception("VLM request %d failed", vlm_id)
            result = {"reply": None, "error": f"internal error {type(e).__name__}: {e}"}
        self.vlm_results.put({"id": vlm_id, **result, "round_trip_s": time.perf_counter() - t0,
                              "startup_s": startup_s})

    def _collect_vlm(self) -> None:
        """Progress and answers of VLM requests, answers checked against the scene (owner thread)."""
        while not self.vlm_results.empty():
            item = self.vlm_results.get_nowait()
            v = self.vlm
            if v is None or v["id"] != item["id"]:
                continue
            if "phase" in item:
                v["phase"] = item["phase"]
                if item["phase"] == "starting":
                    self._note(f"starting the VLM on {v['label']} (llama-server + edge service)")
                continue
            v.update(phase=None, round_trip_s=item["round_trip_s"], startup_s=item["startup_s"])
            if item["error"] is not None:
                v.update(state="error", error=item["error"])
                self._note(f"VLM on {v['label']}: {item['error']}", "error")
                continue
            # detected: pose khối của perception (m, rad), là đích gắp khi lập kế hoạch theo kết quả này
            v.update(state="done", detected=item["reply"]["objects"], **self._vlm_review(item["reply"], v))
            steps = ", ".join(f"{s['color']} -> {s['zone']}" for s in v["steps"])
            self._note(f"VLM on {v['label']} ({item['round_trip_s']:.1f} s): {steps}")
            for w in v["warnings"]:
                self._note(f"VLM plan: {w}", "warn")

    def _vlm_review(self, reply: dict, v: dict) -> dict:
        """Plan steps and detected blocks of a VLM answer with the checks against the scene. Errors against the
        simulator's true block poses are for display only; nothing here moves the robot."""
        env = self.env
        warnings = []
        same = (env is not None and v["episode"] == self.episode_id
                and np.abs(env.robot.read_state().q - v["q"]).max() <= 1e-3
                and np.abs(self._object_positions() - v["blocks"]).max() <= 1e-3)
        if not same:
            warnings.append("the scene or the robot changed since the frame was taken")
        task = env.task if env is not None else None
        colors = list(task.object_colors) if task is not None else []
        zones = list(self.cfg.scene.place_zones)
        seen = [o["color"] for o in reply["objects"]]
        for s in reply["steps"]:
            if s["color"] not in colors:
                warnings.append(f"no {s['color']} block in the scene")
            elif s["color"] not in seen:
                warnings.append(f"the {s['color']} block was not detected in the frame")
            if s["zone"] not in zones:
                warnings.append(f"no {s['zone']} drop zone in the scene")
        moved = [s["color"] for s in reply["steps"]]
        if len(set(moved)) != len(moved):
            warnings.append("the plan moves the same block twice")
        # cách đọc theo luật (baseline giai đoạn A) của cùng câu, chỉ để so sánh; câu ngoài các dạng mẫu thì không có
        profile = self.cfg.task.params.get("instruction", "") if self.cfg.task.name == "pick_place" else ""
        try:
            rule_steps = [{"color": c, "zone": z} for c, z in baseline_plan(v["instruction"], colors, zones, profile)]
        except ConfigError:
            rule_steps = None
        if rule_steps is not None and rule_steps != reply["steps"]:
            rule = ", ".join(f"{s['color']} -> {s['zone']}" for s in rule_steps)
            warnings.append(f"the rule-based reading of the sentence is {rule}; the VLM answered differently")
        if task is not None and len(seen) != task.n_objects:
            warnings.append(f"perception found {len(seen)} of {task.n_objects} blocks")
        objects = []
        for o in reply["objects"]:
            x, y, z = o["position_m"]
            error_mm = None
            if same and o["color"] in colors:  # cảnh giai đoạn A: mỗi màu một khối
                truth = task.object_pose(colors.index(o["color"])).pos
                error_mm = float(np.hypot(x - truth[0], y - truth[1]) * 1000.0)
            objects.append({"color": o["color"], "x_mm": x * 1000.0, "y_mm": y * 1000.0, "z_mm": z * 1000.0,
                            "yaw_deg": float(np.degrees(o["yaw_rad"])), "error_mm": error_mm})
        return {"steps": reply["steps"], "rule_steps": rule_steps, "objects": objects, "warnings": warnings,
                "timings_ms": reply["timings_ms"], "model": reply["model"]}

    def _plan_vlm(self, args: dict) -> dict:
        """Pick-and-place plan of the VLM answer ``id``: the block and drop zone the VLM chose, grasped where perception
        measured it (not at the simulator's pose; the zone comes from the scene profile). Dry-run like the task plan and
        executed with execute_plan. One-step plans only: there is no multi-step executor yet."""
        v = self.vlm
        if v is None or v["state"] != "done" or args.get("id") != v["id"]:
            raise CommandError("no finished VLM answer with this id: run the VLM again")
        if self.cfg.task.name != "pick_place":
            raise CommandError("a VLM plan runs with the pick_place task only")
        if len(v["steps"]) != 1:
            raise CommandError(f"the VLM plan has {len(v['steps'])} steps; only one-step plans run (no multi-step "
                               "executor yet)")
        step = v["steps"][0]
        if step["color"] not in self.env.task.object_colors or step["zone"] not in self.cfg.scene.place_zones:
            raise CommandError(f"no {step['color']} block or no {step['zone']} drop zone in the scene")
        seen = [o for o in v["detected"] if o["color"] == step["color"]]
        if len(seen) != 1:
            raise CommandError(f"perception found {len(seen)} {step['color']} blocks in the frame; the plan needs one")
        # lần chạy thử và lần thực thi bắt đầu từ cảnh reset: khối phải nằm đúng chỗ reset đặt, lúc chụp lẫn bây giờ
        frame, now = np.asarray(v["blocks"]), self._object_positions()
        if frame.shape != self.reset_blocks.shape or max(np.abs(frame - self.reset_blocks).max(),
                                                         np.abs(now - self.reset_blocks).max()) > 1e-3:
            raise CommandError("the blocks are not where the scene reset put them (when the frame was taken or now): "
                               "reset the scene and run the VLM again")
        previous = dict(self.episode_command)
        command = {"color": step["color"], "drop_zone": step["zone"]}
        try:
            summary = self._plan_pick_place(command, (seen[0]["position_m"], seen[0]["yaw_rad"]))
        except PlanFailed as e:
            v["motion"] = {"state": "failed", "error": str(e), "skill": e.skill}
            self._start_episode(self.seed, previous)  # lệnh của episode trở lại như trước khi thử kế hoạch VLM
            raise
        self.plan["vlm_id"] = v["id"]
        target = next(o for o in v["objects"] if o["color"] == step["color"])
        v["motion"] = {"state": "planned", "summary": summary, "target": {**target, "zone": step["zone"]}}
        return summary

    def _vlm_backends(self) -> list[dict]:
        """Where the VLM runs, for the page: address, whether the web UI starts it, and the commands that start it
        by hand (shown when it cannot be reached)."""
        w = self.web
        board_port = urlsplit(w.vlm_board_url).port or 80
        board = [{"key": "board_llama", "command": "cd ~/edge_vlm && bash edge/setup/run_server.sh"},
                 {"key": "board_edge", "command": "cd ~/edge_vlm && python3 -m edge.server"},
                 {"key": "forward_adb", "command": f"adb forward tcp:{board_port} tcp:8090"},
                 {"key": "forward_ssh", "command": f"ssh -N -L {board_port}:127.0.0.1:8090 arduino@<ip>"},
                 {"key": "check", "command": f"curl {w.vlm_board_url.rstrip('/')}/health"}]
        laptop = edge_local.manual_commands(self.laptop_edge) if w.vlm_laptop_autostart else [
            {"key": "check", "command": f"curl {w.vlm_laptop_url.rstrip('/')}/health"}]
        return [{"key": "laptop", "label": VLM_BACKENDS["laptop"][0], "url": w.vlm_laptop_url,
                 "autostart": w.vlm_laptop_autostart, "commands": laptop},
                {"key": "uno_q", "label": VLM_BACKENDS["uno_q"][0], "url": w.vlm_board_url, "autostart": False,
                 "commands": board}]

    def _vlm_public(self) -> dict | None:
        v = self.vlm
        if v is None:
            return None
        out = {k: v[k] for k in VLM_PUBLIC if k in v}
        if v["state"] == "running":
            out["elapsed_s"] = time.perf_counter() - v["started"]
        # kế hoạch đang giữ là của kết quả này: trang dùng trạng thái thực thi của "plan" trong telemetry
        out["plan_current"] = self.plan is not None and self.plan.get("vlm_id") == v["id"]
        return out

    # --- trạng thái gửi trình duyệt ---

    def _options(self) -> dict:
        return {k: (["default"] if k == "camera" else []) + available(k) for k in PROFILE_CHOICES}

    def _update_info(self) -> None:
        cfg, env = self.cfg, self.env
        info = {"selection": dict(self.selection), "options": self._options(),
                "vlm": {"backends": self._vlm_backends()}}
        if env is not None:
            s, task = self.safety, env.task
            zones = list(cfg.scene.place_zones)
            info.update({
                "robot": {"name": cfg.robot.name, "dof": env.robot.dof, "gripper": cfg.gripper.name,
                          "joints": [{"name": n, "lo_deg": lo, "hi_deg": hi} for n, lo, hi in
                                     zip(cfg.robot.joint_names, np.degrees(s.lo), np.degrees(s.hi))],
                          "home_deg": np.degrees(env.robot.home)},
                "cameras": list(cfg.camera.cameras),
                "planner": {"name": cfg.planner.name, "algorithm": cfg.planner.algorithm,
                            "params": planner_params(cfg)},
                "task": {"name": task.name, "criteria": task.success_criteria(), "described": task.describe(),
                         "examples": example_instructions(task.name, task.object_colors, zones),
                         "colors": list(task.object_colors), "zones": zones},
                "rates": {"control_hz": cfg.controller.frequency_hz, "physics_hz": 1.0 / cfg.scene.physics.timestep_s,
                          "viewer_fps": self.web.viewer_fps, "camera_fps": self.web.camera_fps},
                "run_dir": str(self.run_dir) if self.run_dir else None})
        self.version += 1
        info["version"] = self.version
        with self.lock:
            self.info = jsonable(info)

    def _telemetry(self) -> dict:
        out = {"type": "telemetry", "state": self.state, "version": self.version, "messages": list(self.messages),
               "vlm": self._vlm_public(), "planning_skill": self.planning_skill}
        env = self.env
        if env is None:
            return out
        s, task = self.safety, env.task
        state, flange = env.robot.read_state(), env.robot.flange_pose()
        blocks = []
        for i, color in enumerate(task.object_colors):
            pose = task.object_pose(i)
            blocks.append({"color": color, "x_mm": pose.pos[0] * 1000.0, "y_mm": pose.pos[1] * 1000.0,
                           "yaw_deg": float(np.degrees(rpy_from_matrix(pose.rot)[2]))})
        out.update({
            "sim_time_s": state.timestamp, "rtf": self.rtf, "seed": self.seed, "halted": self.halted,
            "q_deg": np.degrees(state.q), "q_ref_deg": np.degrees(s.last[:-1]),
            "gripper": state.gripper, "gripper_cmd": float(s.last[-1]),
            "flange": {"xyz_mm": flange.pos * 1000.0, "rpy_deg": np.degrees(rpy_from_matrix(flange.rot))},
            "tracking_error_deg": float(np.degrees(np.abs(s.last[:-1] - state.q).max())),
            "contacts": env.collision.forbidden_contacts(env.sim.data), "collision_steps": env.collision_events,
            "safety": dict(s.stats),
            "motion": {"label": self.motion_label, "remaining_s": len(self.motion) * env.dt} if self.motion else None,
            "task": {**task.describe(), "metrics": task.evaluate(), "pregrasp_mm": task.target_tcp_pose().pos * 1000.0},
            "blocks": blocks,
            "plan": self._plan_public(),
        })
        return out

    def _plan_public(self) -> dict | None:
        """Kept plan for the page: summary, whether it ran and, once executed, how far (``run.skill`` is the
        PICK_PLACE_SKILLS block of the next action while it runs)."""
        p = self.plan
        if p is None:
            return None
        out = {**p["summary"], "executed": p["executed"]}
        run, skills = p.get("run"), p.get("skills")
        if run is not None:
            running = run["end"] is None and skills is not None and run["done"] < len(skills)
            out["run"] = {**run, "total": len(p["actions"]), "skill": skills[run["done"]] if running else None}
        return out

    def _publish(self, force: bool = False) -> None:
        now, w = time.perf_counter(), self.web
        if force or now >= self.due["telemetry"]:
            self.due["telemetry"] = now + 1.0 / w.telemetry_hz
            text = json.dumps(jsonable(self._telemetry()))
            with self.lock:
                self.seq += 1
                self.telemetry = (self.seq, text)
        if self.env is None or self.clients == 0 or force:
            return
        if now >= self.due["viewer"]:
            self.due["viewer"] = now + 1.0 / w.viewer_fps
            self._store("viewer", self._render_viewer())
        if self.env.cameras is not None and now >= self.due["cameras"]:
            self.due["cameras"] = now + 1.0 / w.camera_fps
            for key, image in self.env.cameras.capture(depth=False).images.items():
                self._store(key, encode_jpeg(image, w.jpeg_quality))

    def _store(self, name: str, data: bytes) -> None:
        with self.lock:
            self.seq += 1
            self.frames[name] = (self.seq, data)

    def _draw_task_target(self, scene) -> None:
        """Target block to its pre-grasp TCP point and, for pick/place, the drop zone goal (white)."""
        task = self.env.task
        target = task.object_pose()
        if target is None:
            return
        pregrasp = task.target_tcp_pose().pos  # tính lúc reset: không theo khối bị dời
        add_polyline(scene, [target.pos, pregrasp], TASK_TARGET_RGBA, radius=0.0015)
        add_points(scene, [pregrasp], TASK_TARGET_RGBA, radius=0.008)
        goal = task.marked_goal_m()
        if goal is not None:
            add_polyline(scene, [goal, goal + [0.0, 0.0, task.p.pregrasp_offset_m]], TASK_TARGET_RGBA, radius=0.0015)
            add_points(scene, [goal], TASK_TARGET_RGBA, radius=0.008)

    def _render_viewer(self) -> bytes:
        r, model = self.renderer, self.env.sim.model
        while self.view_events:
            action, dx, dy = self.view_events.popleft()
            mujoco.mjv_moveCamera(model, VIEW_ACTIONS[action], dx, dy, self.camera)
        r.update_scene(self.env.sim.data, camera=self.camera)
        flange = self.env.robot.flange_pose()
        add_axes(r.scene, flange.pos, flange.rot, 1.0)
        with self.lock:
            target, overlay = self.target, dict(self.overlay)
        if target is not None:
            add_axes(r.scene, target.pos, target.rot, 0.4)
        if overlay["task"]:
            self._draw_task_target(r.scene)
        p = self.plan
        if p is not None and overlay["plan"]:
            add_polyline(r.scene, p["tcp"], (0.1, 0.85, 1.0, 0.95))  # đường TCP của quỹ đạo khớp sẽ chạy
            if len(p["raw"]) > 1:
                add_polyline(r.scene, p["raw"], (1.0, 0.55, 0.1, 0.8), radius=0.002)  # đường tìm kiếm thô
            if len(p["route"]) > 1:
                add_polyline(r.scene, p["route"], (1.0, 0.9, 0.15, 0.9), radius=0.0025)  # sau khi rút gọn
                add_points(r.scene, p["route"], (1.0, 0.9, 0.15, 0.9), radius=0.006)
            if p["p1"] is not None:
                add_points(r.scene, [p["p1"]], (1.0, 0.25, 1.0, 0.95))
            if p.get("marks") is not None:
                add_points(r.scene, p["marks"], (1.0, 0.9, 0.15, 0.9), radius=0.006)  # đầu mỗi giai đoạn gắp-thả
            if overlay["s2"]:
                add_solids(r.scene, p["solids"], p["margin"], (1.0, 0.3, 0.3, 0.18))
        if p is not None and overlay["search"]:  # bật riêng: tắt "vẽ plan" để nhìn cây tìm kiếm không bị đường che
            draw_search(r.scene, p.get("search", []))
        return encode_jpeg(r.render(), self.web.jpeg_quality)
