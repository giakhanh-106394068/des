"""The edge VLM service on this laptop for the web UI's "laptop" backend.

When nothing answers at ``webui.vlm_laptop_url``, the web UI starts llama-server (edge/setup/run_server.sh) and
``python -m edge.server`` as child processes and stops them when it stops. Services already running (started by
hand, or left from an earlier run) are used as they are and never stopped from here.
"""
from __future__ import annotations

import contextlib
import http.client
import logging
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from fable_robot.config import PROJECT_ROOT, WebUIProfile
from fable_robot.runtime.edge_client import EdgeClientError

log = logging.getLogger(__name__)

RUN_SERVER = PROJECT_ROOT / "edge" / "setup" / "run_server.sh"
STOP_WAIT_S = 5.0


@dataclass
class LocalEdge:
    edge_port: int
    llama_port: int
    root: Path                 # EDGE_ROOT: llama.cpp/build/bin/llama-server và models/
    model: str
    mmproj: str
    startup_timeout_s: float
    log_dir: Path | None       # log của tiến trình con; None: bỏ log
    procs: dict[str, subprocess.Popen] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)
    closed: bool = False


def local_edge(web: WebUIProfile, log_dir: Path | None) -> LocalEdge:
    return LocalEdge(edge_port=urlsplit(web.vlm_laptop_url).port, llama_port=web.vlm_laptop_llama_port,
                     root=Path(web.vlm_laptop_root).expanduser(), model=web.vlm_laptop_model,
                     mmproj=web.vlm_laptop_mmproj, startup_timeout_s=web.vlm_startup_timeout_s, log_dir=log_dir)


def windows_llama(local: LocalEdge) -> list[str]:
    directory = local.root / "llama.cpp" / "build" / "bin"
    binary = directory / "llama-server.exe"
    if not binary.exists() and (directory / "Release" / binary.name).exists():
        binary = directory / "Release" / binary.name
    models = local.root / "models"
    return [str(binary), "-m", str(models / local.model), "--mmproj", str(models / local.mmproj),
            "--host", "127.0.0.1", "--port", str(local.llama_port), "--alias", "edge-vlm",
            "--parallel", "1", "-t", os.getenv("THREADS", "4"), "-c", os.getenv("CTX", "2048"), "-ngl", "0"]


def manual_commands(local: LocalEdge) -> list[dict[str, str]]:
    """The commands that start the same two services by hand, one terminal each, then check them."""
    models = local.root / "models"
    if os.name == "nt":
        def quote(value):
            return "'" + str(value).replace("'", "''") + "'"

        return [
            {"key": "llama", "command": "& " + " ".join(map(quote, windows_llama(local)))},
            {"key": "edge", "command": f"cd {quote(PROJECT_ROOT)}\n$env:EDGE_PORT='{local.edge_port}'\n"
                                       f"$env:EDGE_LLAMA_URL='http://127.0.0.1:{local.llama_port}'\n"
                                       f"& {quote(sys.executable)} -m edge.server"},
            {"key": "check", "command": f"Invoke-RestMethod http://127.0.0.1:{local.edge_port}/health"},
        ]
    return [
        {"key": "llama", "command": f"cd {PROJECT_ROOT}\nEDGE_ROOT={local.root} \\\n  MODEL={models / local.model} \\\n"
                                    f"  MMPROJ={models / local.mmproj} \\\n  PORT={local.llama_port} \\\n"
                                    f"  bash edge/setup/run_server.sh"},
        {"key": "edge", "command": f"cd {PROJECT_ROOT}\nEDGE_PORT={local.edge_port} \\\n"
                                   f"  EDGE_LLAMA_URL=http://127.0.0.1:{local.llama_port} \\\n"
                                   f"  {sys.executable} -m edge.server"},
        {"key": "check", "command": f"curl http://127.0.0.1:{local.edge_port}/health"},
    ]


def _status(url: str) -> int | None:
    """HTTP status of a GET, or None when nothing answers there."""
    try:
        with urllib.request.urlopen(url, timeout=2.0) as reply:
            return reply.status
    except urllib.error.HTTPError as e:
        return e.code
    except (urllib.error.URLError, OSError, http.client.HTTPException):  # cổng trống, bị đóng giữa chừng
        return None


def _log_tail(local: LocalEdge, name: str, lines: int = 8) -> str:
    if local.log_dir is None:
        return "(no log: the session has no run directory)"
    path = local.log_dir / f"{name}.log"
    if not path.exists():
        return f"(no log at {path})"
    tail = path.read_text(errors="replace").splitlines()[-lines:]
    return f"last lines of {path}:\n" + "\n".join(tail)


def _spawn(local: LocalEdge, name: str, args: list[str], env: dict[str, str], cwd: Path) -> None:
    if local.log_dir is not None:
        local.log_dir.mkdir(parents=True, exist_ok=True)
    # tiến trình con giữ bản sao của file log; bên này đóng ngay sau khi tạo tiến trình
    with (open(local.log_dir / f"{name}.log", "ab") if local.log_dir is not None
          else contextlib.nullcontext(subprocess.DEVNULL)) as out:
        local.procs[name] = subprocess.Popen(args, cwd=cwd, env={**os.environ, **env}, stdin=subprocess.DEVNULL,
                                             stdout=out, stderr=subprocess.STDOUT)
    log.info("started %s (pid %d)", name, local.procs[name].pid)


def _start_missing(local: LocalEdge) -> None:
    """Start whichever of llama-server and the edge service does not answer on its port (caller holds the lock)."""
    if local.closed:
        raise EdgeClientError("the web UI is closing")
    for name, proc in list(local.procs.items()):  # tiến trình đã thoát từ lần trước: chạy lại
        if proc.poll() is not None:
            log.warning("%s exited with code %d; starting it again", name, proc.returncode)
            del local.procs[name]
    llama_url = f"http://127.0.0.1:{local.llama_port}"
    if _status(f"{llama_url}/health") is None and "llama-server" not in local.procs:
        command = windows_llama(local) if os.name == "nt" else ["bash", str(RUN_SERVER)]
        binary = Path(command[0]) if os.name == "nt" else local.root / "llama.cpp/build/bin/llama-server"
        if not binary.is_file():
            if os.name == "nt":
                raise EdgeClientError(f"llama-server not found at {binary}. Install the Windows build with its DLLs.")
            raise EdgeClientError(f"llama-server not found at {binary}; build it with "
                                  f"EDGE_ROOT={local.root} bash edge/setup/build_llama_cpp.sh")
        for name in (local.model, local.mmproj):
            if not (local.root / "models" / name).is_file():
                raise EdgeClientError(f"model file {local.root / 'models' / name} not found; download it with "
                                      f"EDGE_ROOT={local.root} VLM=lfm25 (or smolvlm) "
                                      f"bash edge/setup/download_models.sh")
        _spawn(local, "llama-server", command,
               {"EDGE_ROOT": str(local.root), "MODEL": str(local.root / "models" / local.model),
                "MMPROJ": str(local.root / "models" / local.mmproj), "HOST": "127.0.0.1",
                "PORT": str(local.llama_port)}, PROJECT_ROOT)
    if _status(f"http://127.0.0.1:{local.edge_port}/health") is None and "edge-server" not in local.procs:
        _spawn(local, "edge-server", [sys.executable, "-m", "edge.server"],
               {"EDGE_HOST": "127.0.0.1", "EDGE_PORT": str(local.edge_port), "EDGE_LLAMA_URL": llama_url},
               PROJECT_ROOT)


def ensure_running(local: LocalEdge, on_start: Callable[[], None]) -> float:
    """Make the laptop service answer /health with 200, starting what is missing; seconds spent starting (0 when it
    was already up). ``on_start`` is called once before waiting. Raises EdgeClientError when it cannot start."""
    health = f"http://127.0.0.1:{local.edge_port}/health"
    if _status(health) == 200:
        return 0.0
    on_start()
    t0 = time.perf_counter()
    with local.lock:
        _start_missing(local)
    # chờ ngoài lock: stop() phải dừng được tiến trình ngay cả khi model còn đang nạp
    while _status(health) != 200:
        if local.closed:
            raise EdgeClientError("the web UI is closing")
        for name, proc in list(local.procs.items()):
            if proc.poll() is not None:
                local.procs.pop(name, None)
                raise EdgeClientError(f"{name} exited with code {proc.returncode}; {_log_tail(local, name)}")
        if time.perf_counter() - t0 > local.startup_timeout_s:
            raise EdgeClientError(f"the laptop VLM service did not become ready within {local.startup_timeout_s:g} s "
                                  f"(edge service :{local.edge_port}, llama-server :{local.llama_port})")
        time.sleep(0.25)
    return time.perf_counter() - t0


def stop(local: LocalEdge) -> None:
    """Stop the processes started here; nothing starts afterwards."""
    with local.lock:
        local.closed = True
        procs, local.procs = local.procs, {}
    for name, proc in procs.items():
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(STOP_WAIT_S)
            except subprocess.TimeoutExpired:
                log.warning("%s did not stop within %.0f s after SIGTERM; killing it", name, STOP_WAIT_S)
                proc.kill()
                proc.wait()
        log.info("stopped %s", name)
