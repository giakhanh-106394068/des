"""Web UI: session commands go through the safety validator, configuration switches rebuild the run, and the HTTP /
WebSocket server serves the page, commands and frames."""
import json
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from fable_robot.config import ConfigError, deep_merge, load_config
from fable_robot.kinematics.transforms import compose, invert, matrix_from_rpy, rotation_error, rpy_from_matrix
from fable_robot.tasks.language import example_instructions, ground_command
from fable_robot.types import Pose
from fable_robot.webui.session import BusyError, CommandError, SimSession

TEMPLATES = {"reaching": "Move above the {color} block",
             "pick_place": "Pick up the {color} block and place it in the {zone} zone"}


def session_source(tmp_path, robot="ur3e", **over) -> dict:
    from conftest import J6_KEYS

    # profile cố định: test không phụ thuộc lựa chọn đang sửa trong config.yaml
    return deep_merge({"robot": robot, "mode": "webui", "task": "reaching", "planner": "expert",
                       "scene": "rgb_sorting_table", "kinematics": "analytic", "e2h_camera": True, "seed": 42,
                       "J6_frames": {k: [] for k in J6_KEYS}, "runtime": {"headless": True},
                       "output_dir": str(tmp_path / "runs")}, over)


def new_session(tmp_path, robot="ur3e", realtime=True, **over) -> SimSession:
    """Session (not yet opened) whose source rebuilds the same test configuration."""
    source = session_source(tmp_path, robot, **over)
    return SimSession(load_config("config.yaml", source), ("config.yaml", source), realtime=realtime)


@pytest.fixture
def make_session(tmp_path):
    """Sessions driven from the test thread (``tick()`` replaces the owner thread), without wall-clock pacing."""
    sessions = []

    def make(robot="ur3e", **over):
        session = new_session(tmp_path, robot, realtime=False, **over)
        session.open()
        sessions.append(session)
        return session

    yield make
    for s in sessions:
        s.shutdown()


def run(session, name, args=None):
    """Submit a command, execute it in this thread and tick until its motion or episode has finished."""
    future = session.submit(name, args)
    session.tick()
    result = future.result(timeout=0)
    while session.motion:
        session.tick()
    return result


def settle(session, steps=25):
    for _ in range(steps):
        session.tick()


def flange_args(s, tcp: Pose) -> dict:
    """Flange target (mm, RPY deg) that puts the TCP at ``tcp`` through the measured flange-to-TCP transform."""
    f, t = s.env.robot.flange_pose(), s.env.robot.tcp_pose()
    pos, quat = compose(tcp.pos, tcp.quat, *compose(*invert(t.pos, t.quat), f.pos, f.quat))
    return {"xyz_mm": (pos * 1000).tolist(), "rpy_deg": np.degrees(rpy_from_matrix(Pose(pos, quat).rot)).tolist()}


def shifted(s, dz_m: float) -> dict:
    f = s.env.robot.flange_pose()
    return {"xyz_mm": ((f.pos + [0.0, 0.0, dz_m]) * 1000).tolist(),
            "rpy_deg": np.degrees(rpy_from_matrix(f.rot)).tolist()}


def test_rpy_matches_fixed_axis_rotations():
    def rx(a):
        return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])

    def ry(a):
        return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])

    def rz(a):
        return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])

    rng = np.random.default_rng(0)
    for roll, pitch, yaw in rng.uniform([-3.1, -1.5, -3.1], [3.1, 1.5, 3.1], (100, 3)):
        rot = matrix_from_rpy([roll, pitch, yaw])
        assert np.allclose(rot, rz(yaw) @ ry(pitch) @ rx(roll))  # quanh trục cố định x, rồi y, rồi z
        assert np.allclose(rpy_from_matrix(rot), [roll, pitch, yaw])


@pytest.mark.parametrize("robot", ["ur3e"])
def test_joint_flange_and_gripper_commands_reach_their_targets(make_session, robot):
    s = make_session(robot)
    q = s.env.robot.read_state().q + np.radians([10, -5, 5, 0, 0, 20])
    run(s, "move_joints", {"q_deg": np.degrees(q).tolist()})
    settle(s)
    assert np.degrees(np.abs(s.env.robot.read_state().q - q)).max() < 0.05

    start = s.env.robot.flange_pose()
    target_pos = start.pos + [0.0, 0.0, -0.04]
    result = run(s, "move_flange", {"xyz_mm": (target_pos * 1000).tolist(),
                                    "rpy_deg": np.degrees(rpy_from_matrix(start.rot)).tolist()})
    settle(s)
    flange = s.env.robot.flange_pose()
    assert result["plan"]["route"] in ("direct", "via")
    assert np.linalg.norm(flange.pos - target_pos) < 1e-3
    assert np.degrees(np.linalg.norm(rotation_error(flange.rot, start.rot))) < 0.2

    run(s, "gripper", {"value": 1.0})
    settle(s, 10)
    assert s.env.robot.read_state().gripper > 0.9
    assert not [k for k in s.safety.stats if k.startswith("rejected")]
    telemetry = s._telemetry()
    assert np.allclose(telemetry["flange"]["xyz_mm"], s.env.robot.flange_pose().pos * 1000)


@pytest.mark.parametrize("robot", ["ur3e"])
def test_operator_can_grasp_and_lift_the_named_block_with_cartesian_planning(make_session, robot):
    s = make_session(robot, task="pick_place", planner="cartesian_astar")
    task = s.env.task
    run(s, "move_flange", flange_args(s, task.target_tcp_pose()))
    settle(s)
    assert np.linalg.norm(s.env.robot.tcp_pose().pos - task.target_tcp_pose().pos) < 1e-3
    run(s, "move_flange", shifted(s, -0.078))
    run(s, "gripper", {"value": 1.0})
    settle(s)
    assert task.grasp.grasped(s.env.sim.data)
    # nâng khi đang kẹp: planner phải dùng luật tiếp xúc của task như validator, không dùng luật của cảnh
    run(s, "move_flange", shifted(s, 0.06))
    settle(s)
    assert task.evaluate()["lifted"] and task.max_grasp_lift_m > 0.05
    assert not [k for k in s.safety.stats if k.startswith("rejected")] and s.env.collision_events == 0


def test_stop_drops_the_motion_and_cancels_queued_motions(make_session):
    s = make_session()
    run(s, "gripper", {"value": 1.0})
    q = s.env.robot.read_state().q + np.radians([60, 0, 0, 0, 0, 0])
    s.submit("move_joints", {"q_deg": np.degrees(q).tolist()})
    for _ in range(6):
        s.tick()
    assert s.motion and s.state == "moving"
    with pytest.raises(BusyError):
        run(s, "home")
    s.request_stop()
    queued = s.submit("home")
    s.tick()
    with pytest.raises(CommandError, match="cancelled by STOP"):
        queued.result(timeout=0)
    assert not s.motion and s.state == "ready" and "STOP" in s.messages[-1]["text"]
    held = s.safety.hold_action()
    assert held[-1] == pytest.approx(1.0)  # lệnh kẹp giữ nguyên, không nới tay kẹp
    settle(s, 50)
    assert np.abs(s.env.robot.read_state().q - held[:-1]).max() < 0.02
    assert np.abs(s.env.robot.read_state().q - q).max() > 0.3  # dừng giữa đường, không chạy tiếp tới đích


def test_commands_are_checked_before_anything_moves(make_session):
    s = make_session()
    lo = np.degrees(s.safety.lo)
    with pytest.raises(CommandError, match="software limits"):
        run(s, "move_joints", {"q_deg": (lo - 1.0).tolist()})
    with pytest.raises(CommandError, match="list of 6 numbers"):
        run(s, "move_joints", {"q_deg": [0, 1]})
    with pytest.raises(CommandError, match="xyz_mm"):
        run(s, "move_flange", {"xyz_mm": [0, 0, "up"], "rpy_deg": [0, 0, 0]})
    with pytest.raises(CommandError, match=r"\[0, 1\]"):
        run(s, "gripper", {"value": 2})
    with pytest.raises(CommandError, match="unknown command"):
        run(s, "fly")
    with pytest.raises(CommandError, match="planning with expert failed"):
        run(s, "move_flange", {"xyz_mm": [3000, 0, 500], "rpy_deg": [180, 0, 0]})  # ngoài tầm với
    assert s.state == "ready" and s.safety.stats["accepted"] == 0


def test_instruction_selects_the_target_and_a_bad_sentence_restores_the_episode(make_session):
    s = make_session()
    blocks = [s.env.task.object_pose(i).pos.copy() for i in range(s.env.task.n_objects)]
    info = run(s, "instruction", {"text": "Move above the green block"})
    assert info["task"]["described"]["target_color"] == "green"
    # cùng seed, cùng cảnh; khối chỉ lún tiếp xúc rất nhỏ sau một bước vật lý
    assert all(np.allclose(s.env.task.object_pose(i).pos, p, atol=1e-3) for i, p in enumerate(blocks))
    with pytest.raises(CommandError, match="unrecognized"):
        run(s, "instruction", {"text": "fly to the moon"})
    assert s.env.task.instruction() == "Move above the green block"
    info = run(s, "reset", {"seed": 7})
    assert info["selection"]["seed"] == 7 and s.env.task.instruction() == "Move above the green block"


def test_example_instructions_are_understood_by_the_task_parser():
    colors = zones = ["red", "green", "blue"]
    assert len(example_instructions("reaching", colors, zones)) == 3 * 2
    assert len(example_instructions("pick_place", colors, zones)) == 9 * 3
    for task, template in TEMPLATES.items():
        for color in colors:
            for zone in zones if task == "pick_place" else [None]:
                for text in example_instructions(task, [color], [zone]):
                    command = ground_command(task, template, colors, zones, instruction=text)
                    assert (command.target_color, command.drop_zone) == (color, zone), text
    assert "Gắp khối đỏ và đặt vào ô xanh lá" in example_instructions("pick_place", ["red"], ["green"])


def test_a_refused_configuration_keeps_the_running_session(make_session):
    s = make_session()
    with pytest.raises(CommandError, match="Unknown scene"):
        run(s, "configure", {"scene": "nope"})
    with pytest.raises(CommandError, match="unknown configuration field"):
        run(s, "configure", {"colour": "red"})
    assert s.cfg.scene.name == "rgb_sorting_table" and s.state == "ready"
    run(s, "home")


def test_webui_config_is_loopback_only(make_cfg):
    assert make_cfg(mode="webui").webui.host == "127.0.0.1"
    with pytest.raises(ConfigError, match="loopback"):
        make_cfg(webui={"host": "0.0.0.0"})
    with pytest.raises(ConfigError, match="offscreen"):
        make_cfg(webui={"viewer_width": 4000})


def test_server_serves_page_commands_and_stream(tmp_path):
    pytest.importorskip("fastapi")
    uvicorn = pytest.importorskip("uvicorn")
    from websockets.sync.client import connect

    from fable_robot.webui.app import create_app

    s = new_session(tmp_path)
    s.start()  # thread sở hữu tự dựng môi trường và GL context của nó
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(create_app(s), host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    base = f"http://127.0.0.1:{port}"

    def post(path, body):
        req = urllib.request.Request(base + path, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    try:
        deadline = time.time() + 20
        while (not server.started or s.state == "starting") and time.time() < deadline:
            time.sleep(0.05)
        assert "Fable Robot" in urllib.request.urlopen(base + "/", timeout=10).read().decode()
        with urllib.request.urlopen(base + "/static/app.js", timeout=10) as r:
            assert r.headers["Cache-Control"] == "no-cache"  # bản code mới có hiệu lực khi tải lại trang bình thường
        info = json.loads(urllib.request.urlopen(base + "/api/session", timeout=10).read())
        assert info["robot"]["name"] == "ur3e"
        with connect(f"ws://127.0.0.1:{port}/ws") as ws:
            seen = {}
            while time.time() < deadline and not {"telemetry", "viewer"} <= set(seen):
                msg = ws.recv(timeout=10)
                if isinstance(msg, str):
                    seen["telemetry"] = json.loads(msg)
                else:
                    seen[msg[1:1 + msg[0]].decode()] = msg[1 + msg[0]:]
            assert seen["telemetry"]["state"] == "ready" and seen["viewer"][:2] == b"\xff\xd8"
            q = seen["telemetry"]["q_deg"]
            status, body = post("/api/command", {"name": "move_joints", "args": {"q_deg": [q[0] + 5, *q[1:]]}})
            assert status == 200 and body["ok"] and body["result"]["steps"] > 0
            assert post("/api/command", {"name": "fly"})[0] == 400
            assert post("/api/stop", {})[0] == 200
    finally:
        server.should_exit = True
        s.close()


def test_port_in_use_stops_before_the_simulation_starts(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("uvicorn")
    from types import SimpleNamespace

    from fable_robot.webui import app

    def no_session(*args, **kwargs):
        raise AssertionError("the simulation must not be built when the port is taken")

    monkeypatch.setattr(app, "SimSession", no_session)
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = busy.getsockname()[1]
        source = session_source(tmp_path, webui={"port": port})
        run_ = SimpleNamespace(cfg=load_config("config.yaml", source), source=("config.yaml", source), dir=tmp_path)
        with pytest.raises(ConfigError, match=f"cannot listen on http://127.0.0.1:{port}.*another web UI"):
            app.serve(run_)


def test_task_target_is_in_the_telemetry_and_drawn_in_the_viewer(make_session):
    s = make_session(task="pick_place")
    task = s.env.task
    described = s._telemetry()["task"]
    assert np.allclose(described["pregrasp_mm"], task.target_tcp_pose().pos * 1000)
    assert described["target_color"] in task.object_colors and described["drop_zone"] in s.cfg.scene.place_zones
    counts = {}
    for shown in (False, True):
        s.set_overlay(plan=True, s2=False, task=shown)
        s._render_viewer()
        counts[shown] = s.renderer.scene.ngeom
    assert counts[True] - counts[False] >= 4  # đường + điểm tới điểm tiền-gắp, đường + điểm ở ô thả


def test_plan_preview_executes_until_stale_and_planners_compare_without_rebuild(make_session):
    s = make_session()
    summary = run(s, "plan", {"target": "task"})
    assert summary["success"] and s.plan is not None and len(s.plan["tcp"]) == summary["steps"]
    assert s._telemetry()["plan"]["executed"] is False
    run(s, "execute_plan")
    assert np.linalg.norm(s.env.robot.tcp_pose().pos - s.env.task.target_tcp_pose().pos) < 0.01
    assert s._telemetry()["plan"]["executed"] is True  # trang khóa nút Thực thi
    with pytest.raises(CommandError, match="stale"):
        run(s, "execute_plan")
    rows = run(s, "compare_planners", {"target": "task"})["rows"]
    assert {r["planner"] for r in rows} == {"expert", "cartesian_astar", "bidirectional_rrt"}
    env = s.env
    out = run(s, "set_planner", {"name": "cartesian_astar", "params": {"speed_scale": 0.5,
                                                                       "cartesian": {"timeout_s": 20}}})
    assert s.env is env and s.cfg.planner.cartesian.timeout_s == 20 and out["params"]["speed_scale"] == 0.5
    with pytest.raises(CommandError, match="allowed"):
        run(s, "set_planner", {"name": "cartesian_astar", "params": {"hold_steps": 3}})
    run(s, "home")
    summary = run(s, "plan", {"target": "task"})
    assert summary["route"] == "cartesian_astar" and len(s.plan["solids"]) > 0 and s.plan["margin"] > 0


def test_the_pick_place_plan_is_the_whole_chain_and_executes_under_the_task_rules(make_session):
    s = make_session(task="pick_place", planner="bidirectional_rrt")
    run(s, "instruction", {"text": "Pick up the red block and place it in the green zone"})
    summary = run(s, "plan", {"target": "task"})
    stages = [part.split()[0] for part in summary["stages"].split(", ")]
    assert stages == ["pre-grasp", "descend", "close", "lift", "transfer", "lower", "open", "retreat", "home"]
    assert summary["rrt_nodes"] >= 2 and len(s.plan["search"]) == 2  # cây RRT của pre-grasp và transfer
    assert len(s.plan["actions"]) == summary["steps"] and not s.env.task.evaluate()["success"]  # cảnh đã reset lại
    run(s, "execute_plan")
    settle(s, 40)
    assert s.env.task.evaluate()["success"] and s.env.collision_events == 0
    assert not [k for k in s.safety.stats if k.startswith("rejected")]  # mọi action qua validator với luật của task
    assert np.degrees(np.abs(s.env.robot.read_state().q - s.env.robot.home)).max() < 0.1  # thả xong thì về home
    assert s._telemetry()["plan"]["executed"] is True


def test_plans_keep_their_search_for_the_viewer(make_session):
    s = make_session(planner="bidirectional_rrt")
    summary = run(s, "plan", {"target": "task"})
    start_tree, goal_tree = s.plan["search"][0]["rrt_trees"]
    assert summary["rrt_nodes"] == len(start_tree) + len(goal_tree) + 2 and start_tree.shape[1:] == (2, 3)
    counts = {}
    for shown in (False, True):
        s.set_overlay(plan=True, s2=False, task=True, search=shown)
        s._render_viewer()
        counts[shown] = s.renderer.scene.ngeom
    assert counts[True] > counts[False]
    run(s, "set_planner", {"name": "cartesian_astar"})
    summary = run(s, "plan", {"target": "task"})
    assert summary["astar_expanded"] == len(s.plan["search"][0]["astar_expanded"]) > 0


def test_operator_joint_moves_stay_within_what_the_wrist_actuators_can_track(make_session):
    from fable_robot.webui.session import operator_velocity

    s = make_session()
    speed = operator_velocity(s.env, s.web.joint_speed_scale)
    assert speed[5] < 0.6 < s.env.robot.max_velocity[5] * s.web.joint_speed_scale  # cổ tay UR3e: 9 N m, damping 8
    q = s.env.robot.read_state().q + np.radians([0, 0, 0, 0, 0, -130])
    run(s, "move_joints", {"q_deg": np.degrees(q).tolist()})
    run(s, "home")
    settle(s)
    assert np.degrees(np.abs(s.env.robot.read_state().q - s.env.robot.home)).max() < 0.05
    assert not [k for k in s.safety.stats if k.startswith("rejected")]


def test_a_failed_plan_names_every_candidate_route(make_session):
    # seed 42: khối đỏ xa đế nhất (458 mm); đường thẳng ở tốc độ 0.65 dài hơn 150 bước của một episode reaching
    s = make_session(planner="cartesian_astar")
    run(s, "instruction", {"text": "Move above the red block"})
    with pytest.raises(CommandError, match=r"failed: \w+ \(candidate routes: trajectory_exceeds_episode, "):
        run(s, "plan", {"target": "task"})
    run(s, "set_planner", {"name": "cartesian_astar", "params": {"speed_scale": 1.0}})
    assert run(s, "plan", {"target": "task"})["steps"] <= s.env.task.max_episode_steps


@pytest.fixture
def edge_service():
    """Edge service (edge/server.py) on a free loopback port in front of the stub llama-server."""
    from llama_stub import start_stub, url

    from edge.server import make_server

    llama = start_stub()
    edge = make_server("127.0.0.1", 0, url(llama), vlm_timeout_s=10)
    threading.Thread(target=edge.serve_forever, daemon=True).start()
    yield llama, f"http://127.0.0.1:{edge.server_address[1]}"
    for s in (edge, llama):
        s.shutdown()
        s.server_close()


def finish_vlm(session, timeout_s=30.0) -> dict:
    """Tick the owner loop until the VLM answer is in; the entry the page shows in its popup."""
    deadline = time.monotonic() + timeout_s
    while session.vlm["state"] == "running" and time.monotonic() < deadline:
        session.tick()
        time.sleep(0.01)
    return session._telemetry()["vlm"]


def test_vlm_plan_runs_beside_the_simulation_and_is_checked_against_the_scene(make_session, edge_service):
    from llama_stub import perfect

    llama, edge_url = edge_service
    s = make_session(task="pick_place", planner="bidirectional_rrt", webui={"vlm_laptop_url": edge_url})
    backends = s.info["vlm"]["backends"]
    assert [b["key"] for b in backends] == ["laptop", "uno_q"] and backends[0]["url"] == edge_url
    task = s.env.task
    color, zone = task.object_colors[-1], s.cfg.scene.place_zones[0]
    sentence = f"Pick up the {color} block and place it in the {zone} zone"
    gate = threading.Event()
    llama.answer = lambda *a: perfect(*a) if gate.wait(10) else "timeout"  # giữ VLM "đang chạy" tới khi test mở

    result = run(s, "vlm_plan", {"backend": "laptop", "instruction": sentence})
    assert result["url"] == edge_url and s._telemetry()["vlm"]["state"] == "running"
    with pytest.raises(CommandError, match="already running"):
        run(s, "vlm_plan", {"backend": "uno_q", "instruction": sentence})
    t0 = s.env.sim.time()
    settle(s, 10)
    assert s.env.sim.time() > t0  # mô phỏng vẫn chạy trong lúc chờ VLM
    gate.set()
    v = finish_vlm(s)
    assert v["state"] == "done", v
    assert v["steps"] == [{"color": color, "zone": zone}] == v["rule_steps"] and v["warnings"] == []
    assert sorted(o["color"] for o in v["objects"]) == sorted(task.object_colors)
    assert all(o["error_mm"] < 5.0 for o in v["objects"])
    assert {"decode", "perception", "vlm", "total"} <= set(v["timings_ms"]) and v["model"]["prompt_version"]
    assert llama.requests[-1]["messages"][0]["content"][-1]["text"] == f"Instruction: {sentence}"
    assert any(m["text"].startswith("VLM on laptop") and f"{color} -> {zone}" in m["text"] for m in s.messages)

    # kết quả về sau khi cảnh đã reset: vẫn hiện nhưng bị đánh dấu, không so sai số với cảnh mới
    gate.clear()
    run(s, "vlm_plan", {"backend": "laptop", "instruction": sentence})
    run(s, "reset", {"seed": 5})
    gate.set()
    v = finish_vlm(s)
    assert v["state"] == "done" and v["id"] == 2
    assert "the scene or the robot changed since the frame was taken" in v["warnings"]
    assert all(o["error_mm"] is None for o in v["objects"])

    # VLM đọc nhầm ô thả: kết quả vẫn hiện, kèm cảnh báo so với cách đọc theo luật của cùng câu
    color = s.env.task.object_colors[0]
    other = next(z for z in s.cfg.scene.place_zones if z != zone)
    llama.answer = lambda *_: json.dumps({"steps": [{"color": color, "zone": other}]})
    run(s, "vlm_plan", {"backend": "laptop", "instruction": f"Place the {color} block in the {zone} zone"})
    v = finish_vlm(s)
    assert v["state"] == "done" and v["steps"] == [{"color": color, "zone": other}]
    assert v["rule_steps"] == [{"color": color, "zone": zone}]
    assert v["warnings"] == [f"the rule-based reading of the sentence is {color} -> {zone}; the VLM answered "
                             "differently"]


def test_a_vlm_answer_is_planned_and_executed_as_a_pick_and_place(make_session, edge_service):
    _, edge_url = edge_service
    s = make_session(task="pick_place", planner="bidirectional_rrt", webui={"vlm_laptop_url": edge_url})
    with pytest.raises(CommandError, match="no finished VLM answer"):
        run(s, "plan_vlm", {"id": 1})
    task = s.env.task
    # VLM chọn khối và ô khác lệnh hiện tại của episode: robot làm theo VLM, không theo lệnh cũ
    color = next(c for c in task.object_colors if c != task.color)
    zone = next(z for z in s.cfg.scene.place_zones if z != task.command.drop_zone)
    sentence = f"Pick up the {color} block and place it in the {zone} zone"
    run(s, "vlm_plan", {"backend": "laptop", "instruction": sentence})
    v = finish_vlm(s)
    assert v["state"] == "done" and v["steps"] == [{"color": color, "zone": zone}] and v["warnings"] == []
    with pytest.raises(CommandError, match="no finished VLM answer"):
        run(s, "plan_vlm", {"id": v["id"] + 1})

    published = []  # khối kỹ năng trang thấy trong lúc chạy thử
    publish = s._publish
    s._publish = lambda force=False: (published.append(s.planning_skill), publish(force))[1]
    summary = run(s, "plan_vlm", {"id": v["id"]})
    s._publish = publish
    skills = ["approach", "pick", "transfer", "place", "home"]
    assert [k for k in dict.fromkeys(published) if k] == skills[:4] and s.planning_skill is None
    assert summary["grasp_target"] == "perception" and s.plan["vlm_id"] == v["id"]
    assert (task.color, task.command.drop_zone) == (color, zone)
    blocks = summary["skills"]
    assert [b["key"] for b in blocks] == skills and blocks[0]["start"] == 0
    assert all(b["start"] + b["steps"] == n["start"] for b, n in zip(blocks, blocks[1:], strict=False))
    assert blocks[-1]["start"] + blocks[-1]["steps"] == summary["steps"] and blocks[0]["route"] and blocks[2]["route"]
    v = s._telemetry()["vlm"]
    assert v["motion"]["state"] == "planned" and v["plan_current"] and v["motion"]["target"]["color"] == color
    with pytest.raises(CommandError, match="not the plan of this VLM answer"):
        run(s, "execute_plan", {"vlm_id": v["id"] + 1})

    # DỪNG khi đang tiếp cận: tiến độ dừng ở khối đó; khối chưa bị chạm nên lập kế hoạch lại được
    future = s.submit("execute_plan", {"vlm_id": v["id"]})
    settle(s, 20)
    future.result(timeout=0)
    assert s._telemetry()["plan"]["run"]["skill"] == "approach"
    s.request_stop()
    settle(s, 2)
    progress = s._telemetry()["plan"]["run"]
    assert progress["end"] == "stopped" and progress["skill"] is None and 0 < progress["done"] < blocks[0]["steps"]
    run(s, "plan_vlm", {"id": v["id"]})
    future = s.submit("execute_plan", {"vlm_id": v["id"]})
    s.tick()
    future.result(timeout=0)
    order = []
    while s.motion:
        order.append(s._telemetry()["plan"]["run"]["skill"])
        s.tick()
    assert list(dict.fromkeys(order)) == skills
    progress = s._telemetry()["plan"]["run"]
    assert progress["end"] == "done" and progress["done"] == progress["total"] == summary["steps"]
    settle(s, 40)
    assert task.evaluate()["success"] and s.env.collision_events == 0
    assert not [k for k in s.safety.stats if k.startswith("rejected")]  # mọi action qua validator với luật của task
    # khối đã rời chỗ reset đặt: khung hình VLM cũ không còn dùng để lập kế hoạch
    with pytest.raises(CommandError, match="not where the scene reset put them"):
        run(s, "plan_vlm", {"id": v["id"]})


def test_a_vlm_plan_grasps_where_perception_saw_the_block_and_runs_one_step_only(make_session, edge_service):
    llama, edge_url = edge_service
    s = make_session(task="pick_place", planner="bidirectional_rrt", webui={"vlm_laptop_url": edge_url})
    task, zones = s.env.task, s.cfg.scene.place_zones
    color, zone = task.color, task.command.drop_zone
    sentence = f"Pick up the {color} block and place it in the {zone} zone"
    llama.answer = lambda *_: json.dumps({"steps": [{"color": c, "zone": z}
                                                    for c, z in zip(task.object_colors[:2], zones[:2], strict=False)]})
    run(s, "vlm_plan", {"backend": "laptop", "instruction": sentence})
    with pytest.raises(CommandError, match="only one-step plans"):
        run(s, "plan_vlm", {"id": finish_vlm(s)["id"]})

    from llama_stub import perfect

    llama.answer = perfect
    run(s, "vlm_plan", {"backend": "laptop", "instruction": sentence})
    v = finish_vlm(s)
    previous = dict(s.episode_command)
    # perception lệch 60 mm: đích gắp là pose perception chứ không phải pose thật, nên chạy thử kẹp trượt khối
    next(o for o in s.vlm["detected"] if o["color"] == color)["position_m"][1] += 0.06
    with pytest.raises(CommandError, match="did not succeed"):
        run(s, "plan_vlm", {"id": v["id"]})
    assert s.plan is None and s._telemetry()["vlm"]["motion"]["state"] == "failed"
    assert s._telemetry()["vlm"]["motion"]["skill"] == "pick"  # khối hỏng: kẹp không trúng khối
    assert s.episode_command == previous


def test_vlm_errors_reach_the_page_and_the_session_keeps_running(make_session):
    with socket.socket() as probe:  # cổng vừa rảnh: không có service nào nghe
        probe.bind(("127.0.0.1", 0))
        dead_url = f"http://127.0.0.1:{probe.getsockname()[1]}"
    s = make_session(webui={"vlm_board_url": dead_url})
    sentence = "Pick up the red block and place it in the green zone"
    with pytest.raises(CommandError, match="English"):
        run(s, "vlm_plan", {"backend": "uno_q", "instruction": "Gắp khối đỏ đặt vào ô xanh lá"})
    with pytest.raises(CommandError, match="backend must be one of"):
        run(s, "vlm_plan", {"backend": "cloud", "instruction": sentence})
    with pytest.raises(CommandError, match="sentence"):
        run(s, "vlm_plan", {"backend": "uno_q", "instruction": "  "})
    assert s.vlm is None

    run(s, "vlm_plan", {"backend": "uno_q", "instruction": sentence})
    v = finish_vlm(s)
    assert v["state"] == "error" and v["label"] == "Arduino UNO Q" and "cannot reach" in v["error"]
    assert s.state == "ready" and s.messages[-1]["level"] == "error"
    run(s, "move_joints", {"q_deg": np.degrees(s.env.robot.read_state().q[:6]).tolist()})  # session vẫn nhận lệnh


def test_vlm_urls_must_be_plain_http_service_urls(tmp_path):
    for bad in ("https://127.0.0.1:8090", "http://127.0.0.1:8090/v1/plan", "127.0.0.1:8090"):
        source = session_source(tmp_path, webui={"vlm_board_url": bad})
        with pytest.raises(ConfigError, match="vlm_board_url"):
            load_config("config.yaml", source)
    # tự khởi động chỉ cho service trên chính máy này, với cổng riêng cho llama-server và tên file model
    for bad in ({"vlm_laptop_url": "http://192.168.1.5:8090"}, {"vlm_laptop_url": "http://127.0.0.1"},
                {"vlm_laptop_llama_port": 8090}, {"vlm_laptop_model": "models/vlm.gguf"}):
        with pytest.raises(ConfigError, match="vlm_laptop"):
            load_config("config.yaml", session_source(tmp_path, webui=bad))
    cfg = load_config("config.yaml", session_source(tmp_path, webui={"vlm_laptop_url": "http://192.168.1.5:8090",
                                                                     "vlm_laptop_autostart": False}))
    assert cfg.webui.vlm_laptop_url == "http://192.168.1.5:8090"


FAKE_LLAMA_SERVER = """#!{python}
# llama-server giả: stub API của tests/llama_stub.py trên cổng --port; ghi lại tham số dòng lệnh
import json, sys
sys.path[:0] = {paths!r}
from http.server import ThreadingHTTPServer
from llama_stub import StubLlamaServer, perfect
open({argv!r}, "w").write(json.dumps(sys.argv))
server = ThreadingHTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), StubLlamaServer)
server.health, server.answer, server.requests = (200, {{"status": "ok"}}), perfect, []
server.serve_forever()
"""


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def fake_edge_root(tmp_path) -> Path:
    """EDGE_ROOT laid out like ~/edge_vlm_pc, with a stub in place of llama-server and empty model files."""
    root = tmp_path / "edge_vlm_pc"
    binary = root / "llama.cpp" / "build" / "bin" / "llama-server"
    binary.parent.mkdir(parents=True)
    (root / "models").mkdir()
    for name in ("vlm.gguf", "mmproj.gguf"):
        (root / "models" / name).write_bytes(b"")
    tests = Path(__file__).resolve().parent
    binary.write_text(FAKE_LLAMA_SERVER.format(python=sys.executable, paths=[str(tests), str(tests.parent / "src")],
                                               argv=str(root / "argv.json")))
    binary.chmod(0o755)
    return root


def test_laptop_vlm_starts_its_services_and_stops_them_with_the_web_ui(make_session, tmp_path, monkeypatch):
    root, edge_port, llama_port = fake_edge_root(tmp_path), free_port(), free_port()
    s = make_session(task="pick_place", planner="bidirectional_rrt",
                     webui={"vlm_laptop_url": f"http://127.0.0.1:{edge_port}", "vlm_laptop_root": str(root),
                            "vlm_laptop_model": "vlm.gguf", "vlm_laptop_mmproj": "mmproj.gguf",
                            "vlm_laptop_llama_port": llama_port, "vlm_startup_timeout_s": 60})
    laptop = s.info["vlm"]["backends"][0]
    assert laptop["autostart"] and {c["key"] for c in laptop["commands"]} == {"llama", "edge", "check"}
    if sys.platform == "win32":
        # Windows cannot execute the Python test double via a Unix shebang.
        from fable_robot.runtime import edge_local
        binary = root / "llama.cpp/build/bin/llama-server.exe"
        binary.with_suffix("").rename(binary)
        spawn = edge_local._spawn

        def launch(local, name, args, env, cwd):
            if name == "llama-server":
                assert Path(args[0]) == binary
                args = [sys.executable, *args]
            spawn(local, name, args, env, cwd)

        monkeypatch.setattr(edge_local, "_spawn", launch)
        assert f"'--port' '{llama_port}'" in laptop["commands"][0]["command"]
    else:
        assert f"PORT={llama_port}" in laptop["commands"][0]["command"]
    color, zone = s.env.task.object_colors[0], s.cfg.scene.place_zones[-1]
    sentence = f"Pick up the {color} block and place it in the {zone} zone"

    run(s, "vlm_plan", {"backend": "laptop", "instruction": sentence})
    phases, deadline = set(), time.monotonic() + 60
    while s.vlm["state"] == "running" and time.monotonic() < deadline:
        phases.add(s.vlm["phase"])
        s.tick()
        time.sleep(0.02)
    v = s._telemetry()["vlm"]
    assert v["state"] == "done", v
    assert "starting" in phases and v["startup_s"] > 0 and v["steps"] == [{"color": color, "zone": zone}]
    argv = json.loads((root / "argv.json").read_text())  # model đúng theo config, chỉ nghe loopback
    assert argv[argv.index("-m") + 1] == str(root / "models" / "vlm.gguf")
    assert argv[argv.index("--mmproj") + 1] == str(root / "models" / "mmproj.gguf")
    assert argv[argv.index("--host") + 1] == "127.0.0.1"
    procs = dict(s.laptop_edge.procs)
    assert set(procs) == {"llama-server", "edge-server"} and all(p.poll() is None for p in procs.values())

    run(s, "vlm_plan", {"backend": "laptop", "instruction": sentence})  # lần sau dùng lại service đang chạy
    v = finish_vlm(s)
    assert v["state"] == "done" and v["startup_s"] == 0.0 and s.laptop_edge.procs == procs

    s.shutdown()  # web UI dừng: hai tiến trình con dừng theo
    assert all(p.poll() is not None for p in procs.values())
    with pytest.raises(urllib.error.URLError):
        urllib.request.urlopen(f"http://127.0.0.1:{edge_port}/health", timeout=2)


def test_laptop_vlm_names_what_is_missing(make_session, tmp_path):
    s = make_session(webui={"vlm_laptop_url": f"http://127.0.0.1:{free_port()}", "vlm_laptop_llama_port": free_port(),
                            "vlm_laptop_root": str(tmp_path / "no_llama")})
    run(s, "vlm_plan", {"backend": "laptop", "instruction": "Pick up the red block and place it in the green zone"})
    v = finish_vlm(s)
    assert v["state"] == "error" and "llama-server not found" in v["error"]
    assert ("llama-server.exe" if sys.platform == "win32" else "build_llama_cpp.sh") in v["error"]
    assert not s.laptop_edge.procs and s.state == "ready"
