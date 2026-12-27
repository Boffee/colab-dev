#!/usr/bin/env python3
"""Minimal stdlib FIFO job queue deployed to `/content/.colab-dev/queue.py`."""

from __future__ import annotations

import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

QUEUE_DIR = Path(os.environ.get("COLAB_DEV_QUEUE_DIR", "/content/.colab-dev/queue"))
LOCK_PATH = QUEUE_DIR / "lock"
SEQ_PATH = QUEUE_DIR / "seq"
TICKETS_DIR = QUEUE_DIR / "tickets"

QUEUED_TTL = float(os.environ.get("COLAB_DEV_QUEUED_TTL", "60"))
SETUP_TTL = float(os.environ.get("COLAB_DEV_SETUP_TTL", "90"))
CANCELED_TTL = float(os.environ.get("COLAB_DEV_CANCELED_TTL", "60"))
KILL_GRACE_S = float(os.environ.get("COLAB_DEV_KILL_GRACE_S", "2.0"))


def _ticket_path(ticket_id: int) -> Path:
    return TICKETS_DIR / f"{ticket_id}.json"


def _write_text_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _write_ticket(ticket: dict[str, Any]) -> None:
    _write_text_atomic(_ticket_path(int(ticket["id"])), json.dumps(ticket))


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    if not Path("/proc").is_dir():
        return True
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        return stat.rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False
    except OSError:
        return True


def _signal_group(pid: int, sig: int) -> None:
    if pid <= 0 or pid == os.getpid():
        return
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        return
    except PermissionError:
        try:
            os.kill(pid, sig)
        except OSError:
            pass


def _kill_group(pid: int) -> None:
    _signal_group(pid, signal.SIGTERM)
    deadline = time.monotonic() + KILL_GRACE_S
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return
        time.sleep(0.05)
    _signal_group(pid, signal.SIGKILL)


def _is_live(ticket: dict[str, Any], now: float) -> bool:
    status = ticket.get("status")
    hb = float(ticket.get("heartbeat_at") or 0.0)
    if status == "queued":
        return now - hb <= QUEUED_TTL
    if status == "running":
        pid = ticket.get("pid")
        return _pid_alive(int(pid)) if pid is not None else (now - hb <= SETUP_TTL)
    return False


def _sort_active(active: list[dict[str, Any]]) -> None:
    active.sort(
        key=lambda item: (
            0 if item.get("status") == "running" else 1,
            -int(item.get("priority") or 0),
            int(item["id"]),
        )
    )


@contextmanager
def _locked_state() -> Iterator[tuple[list[dict[str, Any]], dict[int, dict[str, Any]], float]]:
    TICKETS_DIR.mkdir(parents=True, exist_ok=True)
    fd = os.open(LOCK_PATH, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        now = time.time()
        active: list[dict[str, Any]] = []
        tombstones: dict[int, dict[str, Any]] = {}
        for p in list(TICKETS_DIR.glob("*.json")):
            t = _read_json(p)
            if t is None or "id" not in t:
                p.unlink(missing_ok=True)
                continue
            tid = int(t["id"])
            if t.get("status") == "canceled":
                canceled_at = float(t.get("canceled_at") or t.get("heartbeat_at") or 0.0)
                if now - canceled_at > CANCELED_TTL:
                    p.unlink(missing_ok=True)
                else:
                    tombstones[tid] = t
            elif _is_live(t, now):
                active.append(t)
            else:
                p.unlink(missing_ok=True)
        _sort_active(active)
        yield active, tombstones, now
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _lookup_ticket(
    active: list[dict[str, Any]],
    tombstones: dict[int, dict[str, Any]],
    tid: int,
    *,
    consume_tombstone: bool = False,
) -> tuple[str, dict[str, Any] | None]:
    if tid in tombstones:
        if consume_tombstone:
            _ticket_path(tid).unlink(missing_ok=True)
        return "canceled", None
    ticket = next((item for item in active if int(item["id"]) == tid), None)
    return ("ok", ticket) if ticket is not None else ("missing", None)


def _next_seq() -> int:
    try:
        nxt = int(SEQ_PATH.read_text(encoding="utf-8").strip()) + 1
    except Exception:
        nxt = 1
    _write_text_atomic(SEQ_PATH, str(nxt))
    return nxt


def _snapshot(
    active: list[dict[str, Any]],
    now: float,
    *,
    tid: int | None = None,
    status: str | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {"now": now, "queue": active}
    if tid is not None:
        pos = next((i + 1 for i, item in enumerate(active) if int(item["id"]) == tid), None)
        out.update({"id": tid, "status": status, "position": pos})
    return out


def _cmd_enqueue(host: str, cmd: str, priority: int = 0) -> int:
    with _locked_state() as (active, _, now):
        tid = _next_seq()
        is_head = not active
        ticket: dict[str, Any] = {
            "id": tid,
            "host": host,
            "cmd": cmd,
            "status": "running" if is_head else "queued",
            "priority": priority,
            "pid": None,
            "enqueued_at": now,
            "started_at": now if is_head else None,
            "heartbeat_at": now,
            "canceled_at": None,
        }
        _write_ticket(ticket)
        active.append(ticket)
        _sort_active(active)
        print(json.dumps(_snapshot(active, now, tid=tid, status=ticket["status"])))
    return 0


def _cmd_priority(tid: int, spec: str) -> int:
    with _locked_state() as (active, tombstones, now):
        kind, ticket = _lookup_ticket(active, tombstones, tid)
        if ticket is None:
            print(json.dumps({"updated": False, **_snapshot(active, now, tid=tid, status=kind)}))
            return 0
        if ticket.get("status") == "running":
            print(
                json.dumps({"updated": False, **_snapshot(active, now, tid=tid, status="running")})
            )
            return 0
        others = [t for t in active if t.get("status") == "queued" and int(t["id"]) != tid]
        cur = int(ticket.get("priority") or 0)
        if spec == "top":
            target_p = max((int(t.get("priority") or 0) for t in others), default=0) + 1
            new_p = max(cur, target_p)
        elif spec == "bottom":
            target_p = min((int(t.get("priority") or 0) for t in others), default=0) - 1
            new_p = min(cur, target_p)
        else:
            new_p = int(spec)
        ticket["priority"] = new_p
        _write_ticket(ticket)
        _sort_active(active)
        snap = _snapshot(active, now, tid=tid, status=ticket["status"])
        print(json.dumps({"updated": True, "priority": new_p, **snap}))
    return 0


def _cmd_poll(tid: int, *, promote: bool) -> int:
    with _locked_state() as (active, tombstones, now):
        kind, ticket = _lookup_ticket(active, tombstones, tid, consume_tombstone=True)
        if ticket is None:
            print(json.dumps(_snapshot(active, now, tid=tid, status=kind)))
            return 0
        ticket["heartbeat_at"] = now
        if promote and ticket["status"] == "queued" and active and int(active[0]["id"]) == tid:
            ticket["status"] = "running"
            ticket["started_at"] = now
        _write_ticket(ticket)
        print(json.dumps(_snapshot(active, now, tid=tid, status=ticket["status"])))
    return 0


def _cmd_release(tid: int, *, if_idle: bool) -> int:
    kept = False
    with _locked_state() as (active, tombstones, _):
        kind, ticket = _lookup_ticket(active, tombstones, tid, consume_tombstone=True)
        if ticket is None:
            print(json.dumps({"released": False, "kept": False, "status": kind, "id": tid}))
            return 0
        if if_idle and ticket.get("pid") is not None and _pid_alive(int(ticket["pid"])):
            kept = True
        else:
            _ticket_path(tid).unlink(missing_ok=True)
    print(json.dumps({"released": not kept, "kept": kept, "id": tid}))
    return 0


def _cmd_cancel(target_id: int | None, *, cancel_all: bool) -> int:
    canceled: list[dict[str, Any]] = []
    with _locked_state() as (active, _, now):
        if cancel_all:
            targets = list(active)
        elif target_id is not None:
            targets = [t for t in active if int(t["id"]) == target_id]
        else:
            targets = [t for t in active if t.get("status") == "running"][:1]
        canceled_ids = {int(t["id"]) for t in targets}
        for t in targets:
            pid = t.get("pid")
            if pid is not None:
                _kill_group(int(pid))
            t.update({"status": "canceled", "pid": None, "canceled_at": now, "heartbeat_at": now})
            _write_ticket(t)
            canceled.append(
                {"id": int(t["id"]), "host": t.get("host"), "cmd": t.get("cmd"), "killed_pid": pid}
            )
        remaining = [t for t in active if int(t["id"]) not in canceled_ids]
    print(json.dumps({"canceled": canceled, "now": now, "queue": remaining}))
    return 0


def _cmd_exec(tid: int, shell_cmd: str) -> int:
    with _locked_state() as (active, tombstones, _):
        _, ticket = _lookup_ticket(active, tombstones, tid, consume_tombstone=True)
        if ticket is None or ticket.get("status") != "running":
            return 130

    proc = subprocess.Popen(["bash", "-c", shell_cmd], start_new_session=True)
    with _locked_state() as (active, tombstones, now):
        _, ticket = _lookup_ticket(active, tombstones, tid, consume_tombstone=True)
        abort = ticket is None or ticket.get("status") != "running"
        if not abort and ticket is not None:
            ticket["pid"] = proc.pid
            ticket["heartbeat_at"] = now
            _write_ticket(ticket)
    if abort:
        _kill_group(proc.pid)
        proc.wait()
        return 130

    rc = proc.wait()
    with _locked_state() as (active, _, now):
        _, ticket = _lookup_ticket(active, {}, tid)
        if ticket is not None and ticket.get("status") == "running":
            ticket["pid"] = None
            ticket["heartbeat_at"] = now
            _write_ticket(ticket)
    return 128 + (-rc) if rc < 0 else rc


def main(argv: list[str]) -> int:
    if not argv:
        return 2
    op = argv[0]
    if op == "enqueue" and len(argv) in (3, 4):
        return _cmd_enqueue(argv[1], argv[2], int(argv[3]) if len(argv) == 4 else 0)
    if op == "priority" and len(argv) == 3:
        return _cmd_priority(int(argv[1]), argv[2])
    if op == "poll" and len(argv) == 2:
        return _cmd_poll(int(argv[1]), promote=True)
    if op == "heartbeat" and len(argv) == 2:
        return _cmd_poll(int(argv[1]), promote=False)
    if op == "release" and len(argv) in (2, 3):
        return _cmd_release(int(argv[1]), if_idle="--if-idle" in argv[2:])
    if op == "cancel":
        if "--all" in argv[1:]:
            return _cmd_cancel(None, cancel_all=True)
        return _cmd_cancel(int(argv[1]) if len(argv) == 2 else None, cancel_all=False)
    if op == "list":
        with _locked_state() as (active, _, now):
            print(json.dumps(_snapshot(active, now)))
        return 0
    if op == "count":
        with _locked_state() as (active, _, _):
            print(len(active))
        return 0
    if op == "exec" and len(argv) == 3:
        return _cmd_exec(int(argv[1]), argv[2])
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
