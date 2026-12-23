"""Activity tracking and detached idle auto-stop watchdog for Colab sessions."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from colab_dev.colab import session_exists, stop_session
from colab_dev.config import clear_session_config
from colab_dev.ssh import close_control_master, run_remote
from colab_dev.targets import (
    STATE_DIR,
    WATCHDOG_DIR,
    ensure_dirs,
    file_lock,
    read_json,
    write_json,
)

_POLL_INTERVAL_SECONDS = 30.0
_EMPTY_ACTIVITY: dict[str, Any] = {"active_pids": [], "last_activity": 0.0, "idle_seconds": 0}


def _activity_path(session_name: str) -> Path:
    ensure_dirs()
    return STATE_DIR / f"activity-{session_name}.json"


def _watchdog_pid_path(session_name: str) -> Path:
    ensure_dirs()
    return WATCHDOG_DIR / f"{session_name}.pid"


def _read_activity(session_name: str) -> dict[str, Any]:
    data = read_json(_activity_path(session_name), None)
    return data if isinstance(data, dict) else dict(_EMPTY_ACTIVITY)


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _prune_dead_pids(pids: list[int]) -> list[int]:
    return [p for p in pids if _pid_alive(p)]


@contextmanager
def track_command(session_name: str) -> Iterator[None]:
    """Record this PID as actively running a command on `session_name`."""
    my_pid = os.getpid()
    with file_lock(f"activity-{session_name}"):
        data = _read_activity(session_name)
        active = _prune_dead_pids(list(data.get("active_pids", [])))
        if my_pid not in active:
            active.append(my_pid)
        data["active_pids"] = active
        data["last_activity"] = time.time()
        write_json(_activity_path(session_name), data)
    try:
        yield
    finally:
        with file_lock(f"activity-{session_name}"):
            data = _read_activity(session_name)
            data["active_pids"] = [
                p for p in _prune_dead_pids(list(data.get("active_pids", []))) if p != my_pid
            ]
            data["last_activity"] = time.time()
            write_json(_activity_path(session_name), data)


def get_watchdog_info(session_name: str) -> tuple[int | None, int]:
    """Return (watchdog_pid_if_alive, idle_seconds) for `session_name`."""
    pid_file = _watchdog_pid_path(session_name)
    idle_s = int(_read_activity(session_name).get("idle_seconds") or 0)
    if not pid_file.is_file():
        return (None, idle_s)
    try:
        pid = int(pid_file.read_text().strip())
    except ValueError:
        return (None, idle_s)
    if _pid_alive(pid):
        return (pid, idle_s)
    pid_file.unlink(missing_ok=True)
    return (None, 0)


def cancel_watchdog(session_name: str) -> None:
    """Terminate any running idle watchdog for `session_name` and clear its timer."""
    with file_lock(f"activity-{session_name}"):
        pid_file = _watchdog_pid_path(session_name)
        if pid_file.is_file():
            try:
                pid = int(pid_file.read_text().strip())
                if _pid_alive(pid) and pid != os.getpid():
                    os.kill(pid, signal.SIGTERM)
            except Exception:
                pass
            pid_file.unlink(missing_ok=True)
        data = _read_activity(session_name)
        data["idle_seconds"] = 0
        write_json(_activity_path(session_name), data)


def configure_watchdog(session_name: str, idle_seconds: int) -> None:
    """Start, update, or disable the detached idle auto-stop watchdog for `session_name`."""
    cancel_watchdog(session_name)
    if idle_seconds <= 0:
        return
    with file_lock(f"activity-{session_name}"):
        data = _read_activity(session_name)
        data["idle_seconds"] = idle_seconds
        data["last_activity"] = time.time()
        write_json(_activity_path(session_name), data)
        proc = subprocess.Popen(
            [sys.executable, "-m", "colab_dev.watchdog", session_name, str(idle_seconds)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        _watchdog_pid_path(session_name).write_text(str(proc.pid))


def _remote_is_busy(session_name: str) -> bool:
    """Check for queued/running colab-dev jobs, GPU compute apps, or interactive SSH PTYs."""
    probe = (
        "q=0; "
        "if [ -f /content/.colab-dev/queue.py ]; then "
        "q=$(python3 /content/.colab-dev/queue.py count 2>/dev/null || echo 0); "
        "fi; "
        "gpu=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null "
        "| grep -c '[0-9]' || true); "
        "pts=$(who 2>/dev/null | grep -c 'pts/' || true); "
        'echo "$q:$gpu:$pts"'
    )
    try:
        res = run_remote(session_name, probe, capture=True, timeout=15.0)
    except Exception:
        return False
    lines = res.stdout.strip().splitlines() if res.returncode == 0 else []
    if not lines or lines[-1].count(":") < 2:
        return False
    try:
        q_n, gpu_n, pts_n = (int(x) for x in lines[-1].split(":", 2))
        return q_n > 0 or gpu_n > 0 or pts_n > 0
    except ValueError:
        return False


def run_watchdog_loop(session_name: str, idle_seconds: int) -> None:
    """Detached daemon loop: stop `session_name` once idle continuously for `idle_seconds`."""
    idle_since = time.time()
    while True:
        time.sleep(min(_POLL_INTERVAL_SECONDS, max(5.0, idle_seconds / 4)))
        with file_lock(f"activity-{session_name}"):
            data = _read_activity(session_name)
        if int(data.get("idle_seconds") or 0) <= 0:
            break
        if _prune_dead_pids(list(data.get("active_pids", []))):
            idle_since = time.time()
            continue

        idle_since = max(idle_since, float(data.get("last_activity") or 0.0))
        if time.time() - idle_since < idle_seconds:
            continue

        try:
            if not session_exists(session_name):
                break
        except Exception:
            continue
        if _remote_is_busy(session_name):
            idle_since = time.time()
            continue

        stop_session(session_name)
        close_control_master(session_name)
        clear_session_config(session_name)
        break

    with file_lock(f"activity-{session_name}"):
        pid_file = _watchdog_pid_path(session_name)
        if pid_file.is_file() and pid_file.read_text().strip() == str(os.getpid()):
            pid_file.unlink(missing_ok=True)
            _activity_path(session_name).unlink(missing_ok=True)


def cleanup_all_watchdogs() -> int:
    """Stop every running colab-dev watchdog process."""
    if not WATCHDOG_DIR.is_dir():
        return 0
    count = 0
    for pid_file in WATCHDOG_DIR.glob("*.pid"):
        cancel_watchdog(pid_file.stem)
        count += 1
    return count


if __name__ == "__main__":
    if len(sys.argv) == 3:
        run_watchdog_loop(sys.argv[1], int(sys.argv[2]))
