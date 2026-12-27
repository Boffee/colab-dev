"""Remote FIFO job queue stored on each Colab VM under `/content/.colab-dev/queue/`."""

from __future__ import annotations

import hashlib
import json
import random
import shlex
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

from colab_dev.ssh import run_remote, ssh_base_args
from colab_dev.targets import STATE_DIR, ensure_dirs, read_json, write_json

REMOTE_QUEUE_ROOT = "/content/.colab-dev"
REMOTE_QUEUE_SCRIPT_PATH = f"{REMOTE_QUEUE_ROOT}/queue.py"
_POLL_MIN_S = 1.8
_POLL_MAX_S = 3.0
_HEARTBEAT_INTERVAL_S = 15.0
_MAX_POLL_ERRORS = 5
_MAX_CMD_LEN = 160


def read_remote_queue_script() -> str:
    """Read the bundled `_remote_queue.py` helper script."""
    return resources.files("colab_dev").joinpath("_remote_queue.py").read_text(encoding="utf-8")


_SCRIPT_TEXT = read_remote_queue_script()
_SCRIPT_HASH = hashlib.sha256(_SCRIPT_TEXT.encode("utf-8")).hexdigest()


class JobCanceledError(RuntimeError):
    """Raised when a queued or running job is canceled before completing."""


class QueueWaitTimeoutError(TimeoutError):
    """Raised when waiting in the remote queue exceeds `--queue-wait`."""


@dataclass
class QueueSlot:
    """Handle for an acquired remote queue ticket."""

    session_name: str
    ticket_id: int
    keep_if_pid_alive: bool = False
    canceled: bool = False
    _stop_hb: threading.Event = field(default_factory=threading.Event, repr=False)
    _pause_hb: threading.Event = field(default_factory=threading.Event, repr=False)
    _hb_thread: threading.Thread | None = field(default=None, repr=False)

    def check_canceled(self) -> None:
        if self.canceled:
            raise JobCanceledError(f"Job #{self.ticket_id} on {self.session_name} was canceled.")

    def check_remote_canceled(self) -> None:
        """Confirm with the VM whether this job was canceled externally (e.g. signal 137/143)."""
        if self.canceled:
            self.check_canceled()
        try:
            data = _run_queue_cmd(self.session_name, ["heartbeat", str(self.ticket_id)])
            if data.get("status") in ("canceled", "missing"):
                self.canceled = True
        except Exception:
            return
        self.check_canceled()

    @contextmanager
    def running_remote(self) -> Iterator[None]:
        """Pause client heartbeats while `queue.py exec` tracks the remote command PID."""
        self._pause_hb.set()
        try:
            yield
        finally:
            self._pause_hb.clear()


def _queue_cache_path(session_name: str) -> Path:
    ensure_dirs()
    digest = hashlib.sha256(f"{session_name}:__queue__".encode()).hexdigest()[:16]
    return STATE_DIR / f"session-cache-{digest}.json"


def _summarize_cmd(argv: list[str]) -> str:
    text = shlex.join(argv) if argv else "push"
    return text if len(text) <= _MAX_CMD_LEN else text[: _MAX_CMD_LEN - 3] + "..."


def _format_elapsed(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    if secs >= 3600:
        return f"{secs // 3600}h{(secs % 3600) // 60}m"
    if secs >= 60:
        return f"{secs // 60}m{secs % 60:02d}s"
    return f"{secs}s"


def _parse_json_output(stdout: str) -> dict[str, Any]:
    for line in reversed(stdout.strip().splitlines()):
        stripped = line.strip()
        if stripped.startswith("{"):
            data = json.loads(stripped)
            if isinstance(data, dict):
                return data
    raise RuntimeError(f"Unexpected remote queue response: {stdout.strip()!r}")


def _run_queue_cmd(
    session_name: str,
    args: list[str],
    *,
    timeout: float = 20.0,
    if_installed_default: str | None = None,
) -> dict[str, Any]:
    cmd = shlex.join(["python3", REMOTE_QUEUE_SCRIPT_PATH, *args])
    if if_installed_default is not None:
        script = shlex.quote(REMOTE_QUEUE_SCRIPT_PATH)
        cmd = f"if [ -f {script} ]; then {cmd}; else echo {shlex.quote(if_installed_default)}; fi"
    res = run_remote(session_name, cmd, capture=True, timeout=timeout)
    if res.returncode != 0:
        detail = (res.stderr or res.stdout or "").strip()
        raise RuntimeError(
            f"Remote queue command failed on {session_name} (exit {res.returncode}): {detail}"
        )
    return _parse_json_output(res.stdout)


def ensure_remote_queue_script(session_name: str, *, reuse_mux: bool = False) -> None:
    """Install/update `/content/.colab-dev/queue.py` on the VM once per session."""
    cpath = _queue_cache_path(session_name)
    cache: dict[str, Any] = read_json(cpath, {}) if reuse_mux else {}
    if reuse_mux and cache.get("queue_script_hash") == _SCRIPT_HASH:
        return

    script = shlex.quote(REMOTE_QUEUE_SCRIPT_PATH)
    tmp = f"{REMOTE_QUEUE_SCRIPT_PATH}.tmp.$$"
    remote = (
        f"mkdir -p {shlex.quote(REMOTE_QUEUE_ROOT + '/queue/tickets')} && "
        f"if [ -f {script} ] && "
        f"test \"$(sha256sum {script} | cut -d' ' -f1)\" = {shlex.quote(_SCRIPT_HASH)}; then "
        "cat >/dev/null; "
        f"else cat > {tmp} && chmod 755 {tmp} && mv -f {tmp} {script}; fi"
    )
    res = subprocess.run(
        [*ssh_base_args(session_name), "-T", session_name, remote],
        input=_SCRIPT_TEXT,
        text=True,
        capture_output=True,
        timeout=30.0,
        check=False,
    )
    if res.returncode != 0:
        detail = (res.stderr or res.stdout or "").strip()
        raise RuntimeError(f"Failed to install queue helper on {session_name}: {detail}")
    cache.update({"session": session_name, "queue_script_hash": _SCRIPT_HASH})
    write_json(cpath, cache)


def list_remote_queue(
    session_name: str, *, timeout: float = 8.0
) -> tuple[list[dict[str, Any]], float] | None:
    """Best-effort fetch of `(active_tickets, vm_now)` for `ls` / `--fresh` / `shell`."""
    try:
        data = _run_queue_cmd(
            session_name,
            ["list"],
            timeout=timeout,
            if_installed_default='{"queue":[],"now":0}',
        )
    except Exception:
        return None
    queue = data.get("queue")
    return (queue, float(data.get("now") or time.time())) if isinstance(queue, list) else None


def cancel_remote_jobs(
    session_name: str,
    job_id: int | None = None,
    *,
    all_jobs: bool = False,
) -> list[dict[str, Any]]:
    """Cancel a specific job ID, the currently running job, or all queued/running jobs."""
    args = ["cancel", "--all"] if all_jobs else (["cancel", str(job_id)] if job_id else ["cancel"])
    data = _run_queue_cmd(session_name, args, timeout=30.0, if_installed_default='{"canceled":[]}')
    canceled = data.get("canceled")
    return canceled if isinstance(canceled, list) else []


def reprioritize_remote_job(session_name: str, job_id: int, spec: str) -> dict[str, Any]:
    """Update a queued job's priority (`top`, `bottom`, or integer string)."""
    ensure_remote_queue_script(session_name, reuse_mux=True)
    return _run_queue_cmd(session_name, ["priority", str(job_id), spec], timeout=20.0)


def format_queue_lines(
    queue: list[dict[str, Any]],
    now: float,
    *,
    include_running: bool = True,
) -> list[str]:
    """Format one readable line per queue entry (with ID, status, optional priority, host, cmd)."""
    lines: list[str] = []
    for pos, ticket in enumerate(queue, start=1):
        status = str(ticket.get("status") or "queued")
        if not include_running and status == "running":
            continue
        prio = int(ticket.get("priority") or 0)
        prio_tag = f", p={prio}" if prio != 0 else ""
        raw_since = ticket.get("started_at") if status == "running" else ticket.get("enqueued_at")
        since = float(now if raw_since is None else raw_since)
        host = str(ticket.get("host") or "")
        cmd = str(ticket.get("cmd") or "")
        lines.append(
            f"#{ticket['id']} {status} (pos {pos}{prio_tag}, {_format_elapsed(now - since)}, "
            f"{host}): {cmd}"
        )
    return lines


def format_queue_summary(queue: list[dict[str, Any]], now: float) -> str | None:
    """Format a compact one-line queue summary for `colab-dev ls` / warnings."""
    if not queue:
        return None
    parts: list[str] = []
    running = next((t for t in queue if t.get("status") == "running"), None)
    queued_n = sum(1 for t in queue if t.get("status") == "queued")
    if running is not None:
        started = float(running.get("started_at") or running.get("enqueued_at") or now)
        parts.append(
            f"running=#{running['id']} {running.get('cmd')!r} "
            f"({_format_elapsed(now - started)}, {running.get('host')})"
        )
    if queued_n:
        parts.append(f"queued={queued_n}")
    return " | ".join(parts) if parts else None


def format_wait_message(session_name: str, ticket_id: int, snapshot: dict[str, Any]) -> str:
    """Build a concise stderr message explaining why a job is queued."""
    queue = snapshot.get("queue") or []
    now = float(snapshot.get("now") or time.time())
    pos = snapshot.get("position")
    running = next((t for t in queue if t.get("status") == "running"), None)
    if running is not None:
        started = float(running.get("started_at") or running.get("enqueued_at") or now)
        detail = (
            f"running {_format_elapsed(now - started)} on {running.get('host')}: "
            f"{running.get('cmd')}"
        )
    else:
        detail = "waiting for previous job to start"
    pos_str = f"pos {pos}" if pos is not None else "queued"
    return (
        f"[colab-dev] Queued #{ticket_id} on {session_name} ({pos_str}; {detail}). "
        f"Use `colab-dev cancel {session_name} {ticket_id}` or Ctrl-C to cancel."
    )


def wrap_exec_command(ticket_id: int, remote_cmd: str) -> str:
    """Wrap a remote shell command so `queue.py exec` tracks its exact process group PID."""
    script = shlex.quote(REMOTE_QUEUE_SCRIPT_PATH)
    return f"exec python3 {script} exec {ticket_id} {shlex.quote(remote_cmd)}"


def _release_ticket(session_name: str, ticket_id: int, *, if_idle: bool = False) -> None:
    args = ["release", str(ticket_id), *(["--if-idle"] if if_idle else [])]
    try:
        data = _run_queue_cmd(session_name, args, timeout=15.0)
        if if_idle and data.get("kept"):
            print(
                f"[colab-dev] SSH disconnected while job #{ticket_id} may still be running on "
                f"{session_name}; keeping queue slot locked. Cancel with: "
                f"colab-dev cancel {session_name} {ticket_id}",
                file=sys.stderr,
            )
    except Exception:
        pass


def _start_heartbeat(slot: QueueSlot) -> None:
    def _loop() -> None:
        while not slot._stop_hb.wait(_HEARTBEAT_INTERVAL_S):
            if slot._pause_hb.is_set():
                continue
            try:
                data = _run_queue_cmd(slot.session_name, ["heartbeat", str(slot.ticket_id)])
                if data.get("status") in ("canceled", "missing"):
                    slot.canceled = True
                    return
            except Exception:
                continue

    slot._hb_thread = threading.Thread(target=_loop, daemon=True)
    slot._hb_thread.start()


@contextmanager
def acquire_queue_slot(
    session_name: str,
    cmd_argv: list[str],
    *,
    priority: int = 0,
    queue_wait_seconds: int | None = None,
    reuse_mux: bool = False,
) -> Iterator[QueueSlot]:
    """Enqueue on the VM, wait in priority/FIFO order until promoted, and release on exit."""
    ensure_remote_queue_script(session_name, reuse_mux=reuse_mux)
    host = socket.gethostname().split(".", 1)[0] or "local"
    snap = _run_queue_cmd(session_name, ["enqueue", host, _summarize_cmd(cmd_argv), str(priority)])
    ticket_id = int(snap["id"])
    wait_started = time.monotonic()
    deadline = None if queue_wait_seconds is None else wait_started + max(0, queue_wait_seconds)
    slot = QueueSlot(session_name=session_name, ticket_id=ticket_id)
    interrupted = False

    try:
        if snap.get("status") != "running":
            print(format_wait_message(session_name, ticket_id, snap), file=sys.stderr)
            poll_errors = 0
            while snap.get("status") != "running":
                status = snap.get("status")
                if status == "canceled":
                    slot.canceled = True
                    raise JobCanceledError(f"Job #{ticket_id} on {session_name} was canceled.")
                if status == "missing":
                    raise RuntimeError(f"Queue ticket #{ticket_id} disappeared on {session_name}.")
                if deadline is not None and time.monotonic() >= deadline:
                    elapsed = _format_elapsed(time.monotonic() - wait_started)
                    raise QueueWaitTimeoutError(
                        f"Queue wait limit ({elapsed}) exceeded on {session_name} "
                        f"(queued as #{ticket_id})."
                    )
                sleep_s = random.uniform(_POLL_MIN_S, _POLL_MAX_S)
                if deadline is not None:
                    sleep_s = min(sleep_s, max(0.05, deadline - time.monotonic()))
                time.sleep(sleep_s)
                try:
                    snap = _run_queue_cmd(session_name, ["poll", str(ticket_id)])
                    poll_errors = 0
                except Exception as exc:
                    poll_errors += 1
                    if poll_errors >= _MAX_POLL_ERRORS:
                        raise RuntimeError(
                            f"Lost contact with queue on {session_name}: {exc}"
                        ) from exc

            waited = _format_elapsed(time.monotonic() - wait_started)
            print(
                f"[colab-dev] Starting #{ticket_id} on {session_name} (waited {waited})",
                file=sys.stderr,
            )

        _start_heartbeat(slot)
        yield slot
    except KeyboardInterrupt:
        interrupted = True
        raise
    finally:
        slot._stop_hb.set()
        if slot._hb_thread is not None:
            slot._hb_thread.join(timeout=2.0)
        if interrupted:
            try:
                cancel_remote_jobs(session_name, ticket_id)
            except Exception:
                _release_ticket(session_name, ticket_id)
        else:
            _release_ticket(session_name, ticket_id, if_idle=slot.keep_if_pid_alive)
