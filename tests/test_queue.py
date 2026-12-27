"""Unit and local integration tests for the remote FIFO job queue and cancellation."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

import colab_dev.cli as cli_mod
import colab_dev.queue as queue_mod
import colab_dev.watchdog as wd_mod
from colab_dev.targets import parse_target

_REMOTE_QUEUE_PATH = Path(queue_mod.__file__).with_name("_remote_queue.py")


def _run_queue_script(
    tmp_path: Path,
    *args: str,
    extra_env: dict[str, str] | None = None,
) -> tuple[int, dict, str]:
    env = {
        **os.environ,
        "COLAB_DEV_QUEUE_DIR": str(tmp_path / "q"),
        **(extra_env or {}),
    }
    res = subprocess.run(
        [sys.executable, str(_REMOTE_QUEUE_PATH), *args],
        text=True,
        capture_output=True,
        env=env,
        check=False,
    )
    payload = json.loads(res.stdout) if res.stdout.strip().startswith("{") else {}
    return res.returncode, payload, res.stdout.strip()


def test_remote_queue_fifo_promotion_and_release(tmp_path: Path):
    rc, e1, _ = _run_queue_script(tmp_path, "enqueue", "laptop-a", "python train.py")
    assert rc == 0 and e1["id"] == 1 and e1["status"] == "running" and e1["position"] == 1

    rc, e2, _ = _run_queue_script(tmp_path, "enqueue", "laptop-b", "pytest tests/")
    assert rc == 0 and e2["id"] == 2 and e2["status"] == "queued" and e2["position"] == 2

    rc, e3, _ = _run_queue_script(tmp_path, "enqueue", "laptop-c", "python eval.py")
    assert rc == 0 and e3["id"] == 3 and e3["status"] == "queued" and e3["position"] == 3

    rc, _, count_out = _run_queue_script(tmp_path, "count")
    assert rc == 0 and count_out == "3"

    # Job 3 polling does NOT jump ahead of job 2.
    rc, p3, _ = _run_queue_script(tmp_path, "poll", "3")
    assert rc == 0 and p3["status"] == "queued" and p3["position"] == 3

    # Releasing job 1 lets job 2 promote on its next poll, while job 3 stays queued.
    rc, rel, _ = _run_queue_script(tmp_path, "release", "1")
    assert rc == 0 and rel["released"] is True

    rc, p3, _ = _run_queue_script(tmp_path, "poll", "3")
    assert rc == 0 and p3["status"] == "queued" and p3["position"] == 2

    rc, p2, _ = _run_queue_script(tmp_path, "poll", "2")
    assert rc == 0 and p2["status"] == "running" and p2["position"] == 1

    rc, rel2, _ = _run_queue_script(tmp_path, "release", "2")
    assert rc == 0 and rel2["released"] is True

    rc, p3, _ = _run_queue_script(tmp_path, "poll", "3")
    assert rc == 0 and p3["status"] == "running" and p3["position"] == 1


def test_remote_queue_stale_pruning(tmp_path: Path):
    env_short = {"COLAB_DEV_QUEUED_TTL": "0.15", "COLAB_DEV_SETUP_TTL": "0.15"}
    _, e1, _ = _run_queue_script(tmp_path, "enqueue", "host-a", "stuck-sync", extra_env=env_short)
    _, e2, _ = _run_queue_script(tmp_path, "enqueue", "host-b", "dead-waiter", extra_env=env_short)
    assert e1["status"] == "running" and e2["status"] == "queued"

    time.sleep(0.25)
    _, listed, _ = _run_queue_script(tmp_path, "list", extra_env=env_short)
    assert listed["queue"] == []


def test_remote_queue_cancel_queued_and_tombstone(tmp_path: Path):
    _run_queue_script(tmp_path, "enqueue", "host-a", "job-1")
    _run_queue_script(tmp_path, "enqueue", "host-b", "job-2")
    _run_queue_script(tmp_path, "enqueue", "host-c", "job-3")

    rc, canceled, _ = _run_queue_script(tmp_path, "cancel", "2")
    assert rc == 0
    assert [c["id"] for c in canceled["canceled"]] == [2]
    assert [t["id"] for t in canceled["queue"]] == [1, 3]

    # Canceled waiter still sees `canceled` tombstone once, then it is cleaned up.
    rc, p2, _ = _run_queue_script(tmp_path, "poll", "2")
    assert rc == 0 and p2["status"] == "canceled"
    rc, p2_again, _ = _run_queue_script(tmp_path, "poll", "2")
    assert rc == 0 and p2_again["status"] == "missing"

    # Canceled ticket cannot execute even if `exec` is called directly.
    _run_queue_script(tmp_path, "cancel", "1")
    rc, _, _ = _run_queue_script(tmp_path, "exec", "1", "echo should-not-run")
    assert rc == 130


def test_remote_queue_exec_and_cancel_kills_process_group(tmp_path: Path):
    env = {
        **os.environ,
        "COLAB_DEV_QUEUE_DIR": str(tmp_path / "q"),
        "COLAB_DEV_KILL_GRACE_S": "0.5",
    }
    _run_queue_script(tmp_path, "enqueue", "host-a", "sleep-job")
    _run_queue_script(tmp_path, "enqueue", "host-b", "next-job")

    pid_file = tmp_path / "child.pid"
    proc = subprocess.Popen(
        [
            sys.executable,
            str(_REMOTE_QUEUE_PATH),
            "exec",
            "1",
            f"sleep 30 & echo $! > {pid_file}; wait",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    deadline = time.monotonic() + 5.0
    child_pid = 0
    while time.monotonic() < deadline:
        if pid_file.is_file() and pid_file.read_text().strip():
            child_pid = int(pid_file.read_text().strip())
            break
        time.sleep(0.05)
    assert child_pid > 0

    # `release --if-idle` must keep the slot while the remote command PID is alive.
    _, rel, _ = _run_queue_script(tmp_path, "release", "1", "--if-idle")
    assert rel["kept"] is True and rel["released"] is False

    # Canceling running job (no ID -> defaults to running) kills the entire process group.
    rc, canceled, _ = _run_queue_script(tmp_path, "cancel")
    assert rc == 0 and [c["id"] for c in canceled["canceled"]] == [1]
    assert proc.wait(timeout=5.0) in (137, 143)
    time.sleep(0.1)
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)

    # Next waiter promotes immediately now that the canceled process group is dead.
    _, p2, _ = _run_queue_script(tmp_path, "poll", "2")
    assert p2["status"] == "running"


def test_acquire_queue_slot_waits_and_respects_timeout(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    calls: list[list[str]] = []
    poll_count = [0]

    def fake_run_queue(_session: str, args: list[str], **_kw):
        calls.append(args)
        if args[0] == "enqueue":
            return {
                "id": 2,
                "status": "queued",
                "position": 2,
                "now": 100.0,
                "queue": [
                    {
                        "id": 1,
                        "host": "other-mac",
                        "cmd": "python train.py",
                        "status": "running",
                        "started_at": 40.0,
                    },
                    {"id": 2, "host": "me", "cmd": "pytest", "status": "queued"},
                ],
            }
        if args[0] == "poll":
            poll_count[0] += 1
            return {
                "id": 2,
                "status": "running" if poll_count[0] >= 2 else "queued",
                "position": 1 if poll_count[0] >= 2 else 2,
                "now": 102.0,
                "queue": [],
            }
        return {"released": True}

    monkeypatch.setattr(queue_mod, "ensure_remote_queue_script", lambda *_a, **_kw: None)
    monkeypatch.setattr(queue_mod, "_run_queue_cmd", fake_run_queue)
    monkeypatch.setattr(queue_mod.random, "uniform", lambda _a, _b: 0.01)
    monkeypatch.setattr(queue_mod.time, "sleep", lambda _s: None)

    with queue_mod.acquire_queue_slot("colab-a100", ["pytest", "tests/"]) as slot:
        assert slot.ticket_id == 2
        slot.check_canceled()

    err = capsys.readouterr().err
    assert "Queued #2 on colab-a100 (pos 2; running 1m00s on other-mac: python train.py)" in err
    assert "Starting #2 on colab-a100" in err
    assert calls[-1] == ["release", "2"]

    # queue_wait_seconds=0 fails fast and still releases the ticket.
    calls.clear()
    with pytest.raises(queue_mod.QueueWaitTimeoutError, match="Queue wait limit \\(0s\\)"):
        with queue_mod.acquire_queue_slot("colab-a100", ["pytest"], queue_wait_seconds=0):
            pass
    assert calls[-1] == ["release", "2"]


def test_cli_run_queue_flags_fresh_guard_and_cancel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    parser = cli_mod.build_parser()
    rewritten = cli_mod._rewrite_shorthand_argv(
        ["a100", "--no-queue", "--queue-wait", "2m", "pytest", "-k", "fast"]
    )
    idx = cli_mod._first_subcommand_index(rewritten)
    final = [*rewritten[:idx], *cli_mod._insert_command_separator(rewritten[idx:])]
    parsed = parser.parse_args(final)
    assert parsed.no_queue is True
    assert parsed.queue_wait == "2m"
    assert parsed.command == ["pytest", "-k", "fast"]

    # --fresh refuses to wipe a busy queue unless --no-queue is passed.
    from colab_dev.config import ProjectConfig, SessionConfig
    from colab_dev.sync import WorkspaceInfo

    ws = WorkspaceInfo(local_root=Path("/tmp/repo"), rel_cwd=Path("."), is_git=False)
    monkeypatch.setattr(cli_mod, "load_project_config", lambda _p: ProjectConfig())
    monkeypatch.setattr(cli_mod, "load_session_config", lambda _s: SessionConfig())
    monkeypatch.setattr(cli_mod, "get_watchdog_info", lambda _s: (None, 0))
    monkeypatch.setattr(cli_mod, "check_control_master", lambda _s: True)
    import colab_dev.targets as targets_mod

    state_dir = tmp_path / "state"
    state_dir.mkdir()
    monkeypatch.setattr(targets_mod, "STATE_DIR", state_dir)
    monkeypatch.setattr(targets_mod, "ensure_dirs", lambda: None)
    monkeypatch.setattr(
        cli_mod,
        "list_remote_queue",
        lambda _s: (
            [
                {
                    "id": 7,
                    "host": "mac-b",
                    "cmd": "python train.py",
                    "status": "running",
                    "started_at": 10.0,
                }
            ],
            70.0,
        ),
    )

    fresh_args = parser.parse_args(["run", "a100", "--fresh", "echo", "hi"])
    with pytest.raises(RuntimeError, match="active queue job"):
        cli_mod._ensure_session_ready(parse_target("a100"), ws, fresh_args)

    # cancel subcommand reports canceled job and returns 0; missing explicit ID returns 1.
    monkeypatch.setattr(
        cli_mod,
        "ensure_ssh_config",
        lambda: Path("/tmp/ssh_config"),
    )
    monkeypatch.setattr(
        cli_mod,
        "cancel_remote_jobs",
        lambda _s, job_id=None, all_jobs=False: (
            [{"id": 7, "cmd": "python train.py"}] if job_id in (None, 7) or all_jobs else []
        ),
    )
    assert cli_mod._cmd_cancel(parser.parse_args(["cancel", "a100", "7"])) == 0
    assert "Canceled #7 on colab-a100 (python train.py)" in capsys.readouterr().out
    assert cli_mod._cmd_cancel(parser.parse_args(["cancel", "a100", "99"])) == 1
    assert cli_mod._cmd_cancel(parser.parse_args(["cancel", "a100", "7", "--all"])) == 2


def test_execute_remote_job_timeout_cancels_remote_slot(monkeypatch: pytest.MonkeyPatch):
    from colab_dev.sync import WorkspaceInfo

    ws = WorkspaceInfo(local_root=Path("/tmp/repo"), rel_cwd=Path("."), is_git=False)
    args = cli_mod.build_parser().parse_args(["run", "a100", "sleep", "999"])
    slot = queue_mod.QueueSlot(session_name="colab-a100", ticket_id=5)
    canceled: list[tuple[str, int | None]] = []

    def raise_timeout(*_a, **_kw):
        raise subprocess.TimeoutExpired(cmd="ssh", timeout=10)

    monkeypatch.setattr(cli_mod, "run_remote", raise_timeout)
    monkeypatch.setattr(
        cli_mod, "cancel_remote_jobs", lambda s, job_id=None: canceled.append((s, job_id)) or []
    )

    assert (
        cli_mod._execute_remote_job(
            parse_target("a100"), ws, args, ["sleep", "999"], {}, 10, slot=slot
        )
        == 124
    )
    assert canceled == [("colab-a100", 5)]
    assert slot.keep_if_pid_alive is False

    # If canceling after timeout fails, keep the queue slot locked while PID may still run.
    def fail_cancel(*_a, **_kw):
        raise RuntimeError("ssh down")

    monkeypatch.setattr(cli_mod, "cancel_remote_jobs", fail_cancel)
    assert (
        cli_mod._execute_remote_job(
            parse_target("a100"), ws, args, ["sleep", "999"], {}, 10, slot=slot
        )
        == 124
    )
    assert slot.keep_if_pid_alive is True


def test_execute_remote_job_skips_pull_when_canceled_externally(monkeypatch: pytest.MonkeyPatch):
    from colab_dev.sync import WorkspaceInfo

    ws = WorkspaceInfo(local_root=Path("/tmp/repo"), rel_cwd=Path("."), is_git=False)
    args = cli_mod.build_parser().parse_args(["run", "a100", "--pull", "out.txt", "sleep", "30"])
    slot = queue_mod.QueueSlot(session_name="colab-a100", ticket_id=8)
    pulled: list[str] = []

    monkeypatch.setattr(
        cli_mod,
        "run_remote",
        lambda *_a, **_kw: subprocess.CompletedProcess(
            args=["ssh"], returncode=143, stdout="", stderr=""
        ),
    )
    monkeypatch.setattr(
        queue_mod,
        "_run_queue_cmd",
        lambda *_a, **_kw: {"id": 8, "status": "canceled", "queue": []},
    )
    monkeypatch.setattr(
        cli_mod,
        "_pull_artifact",
        lambda _s, _root, path: pulled.append(path),
    )

    with pytest.raises(queue_mod.JobCanceledError, match="#8"):
        cli_mod._execute_remote_job(
            parse_target("a100"), ws, args, ["sleep", "30"], {}, None, slot=slot
        )
    assert pulled == []


def test_watchdog_remote_is_busy_checks_queue(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        wd_mod,
        "run_remote",
        lambda *_a, **_kw: subprocess.CompletedProcess(
            args=["ssh"], returncode=0, stdout="1:0:0\n", stderr=""
        ),
    )
    assert wd_mod._remote_is_busy("colab-a100") is True

    monkeypatch.setattr(
        wd_mod,
        "run_remote",
        lambda *_a, **_kw: subprocess.CompletedProcess(
            args=["ssh"], returncode=0, stdout="0:0:0\n", stderr=""
        ),
    )
    assert wd_mod._remote_is_busy("colab-a100") is False


def test_remote_queue_priority_ordering_and_reprioritize(tmp_path: Path):
    _, e1, _ = _run_queue_script(tmp_path, "enqueue", "host-a", "running-job")
    _, e2, _ = _run_queue_script(tmp_path, "enqueue", "host-b", "normal-1", "0")
    _, e3, _ = _run_queue_script(tmp_path, "enqueue", "host-c", "high-prio", "10")
    _, e4, _ = _run_queue_script(tmp_path, "enqueue", "host-d", "low-prio", "-5")
    assert e1["status"] == "running" and e1["position"] == 1
    assert e2["position"] == 2
    # High-priority job 3 jumps ahead of job 2 (but never ahead of running job 1).
    assert e3["status"] == "queued" and e3["position"] == 2
    assert e4["position"] == 4

    # Cannot reprioritize an already-running job.
    rc, res_running, _ = _run_queue_script(tmp_path, "priority", "1", "top")
    assert rc == 0 and res_running["updated"] is False and res_running["status"] == "running"

    # `top` bumps job 4 ahead of job 3 (priority becomes 11).
    rc, res_top, _ = _run_queue_script(tmp_path, "priority", "4", "top")
    assert rc == 0 and res_top["updated"] is True
    assert res_top["priority"] == 11 and res_top["position"] == 2
    assert [t["id"] for t in res_top["queue"]] == [1, 4, 3, 2]

    # `bottom` sends job 3 to the back (priority becomes -1).
    rc, res_bot, _ = _run_queue_script(tmp_path, "priority", "3", "bottom")
    assert rc == 0 and res_bot["updated"] is True
    assert res_bot["priority"] == -1 and res_bot["position"] == 4
    assert [t["id"] for t in res_bot["queue"]] == [1, 4, 2, 3]

    # Explicit integer priority puts job 2 ahead of job 4.
    rc, res_set, _ = _run_queue_script(tmp_path, "priority", "2", "20")
    assert rc == 0 and res_set["updated"] is True and res_set["position"] == 2
    assert [t["id"] for t in res_set["queue"]] == [1, 2, 4, 3]

    # When job 1 releases, job 2 (highest priority) promotes while job 4 stays queued.
    _run_queue_script(tmp_path, "release", "1")
    _, p4, _ = _run_queue_script(tmp_path, "poll", "4")
    assert p4["status"] == "queued" and p4["position"] == 2
    _, p2, _ = _run_queue_script(tmp_path, "poll", "2")
    assert p2["status"] == "running" and p2["position"] == 1


def test_cli_priority_flag_and_queue_subcommand(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    parser = cli_mod.build_parser()

    # Negative and positive --priority values survive shorthand rewrite and `--` insertion.
    for raw_prio, expected in (("10", 10), ("-5", -5)):
        rewritten = cli_mod._rewrite_shorthand_argv(
            ["a100", "--priority", raw_prio, "pytest", "-k", "fast"]
        )
        idx = cli_mod._first_subcommand_index(rewritten)
        final = [*rewritten[:idx], *cli_mod._insert_command_separator(rewritten[idx:])]
        parsed = parser.parse_args(final)
        assert parsed.priority == expected
        assert parsed.command == ["pytest", "-k", "fast"]

    monkeypatch.setattr(cli_mod, "ensure_ssh_config", lambda: Path("/tmp/ssh_config"))
    monkeypatch.setattr(cli_mod, "check_control_master", lambda _s: True)
    monkeypatch.setattr(
        cli_mod,
        "list_remote_queue",
        lambda _s: (
            [
                {
                    "id": 1,
                    "host": "mbp",
                    "cmd": "python train.py",
                    "status": "running",
                    "priority": 0,
                    "started_at": 40.0,
                },
                {
                    "id": 2,
                    "host": "mbp",
                    "cmd": "pytest",
                    "status": "queued",
                    "priority": 10,
                    "enqueued_at": 80.0,
                },
            ],
            100.0,
        ),
    )

    assert cli_mod._cmd_queue(parser.parse_args(["queue", "a100"])) == 0
    out = capsys.readouterr().out
    assert "#1 running (pos 1, 1m00s, mbp): python train.py" in out
    assert "#2 queued (pos 2, p=10, 20s, mbp): pytest" in out

    seen: list[tuple[str, int, str]] = []

    def fake_reprio(session: str, job_id: int, spec: str):
        seen.append((session, job_id, spec))
        if job_id == 1:
            return {"updated": False, "status": "running", "id": 1}
        return {"updated": True, "id": job_id, "priority": 11, "position": 2}

    monkeypatch.setattr(cli_mod, "reprioritize_remote_job", fake_reprio)

    assert cli_mod._cmd_queue(parser.parse_args(["queue", "a100", "top", "2"])) == 0
    assert "Updated #2 on colab-a100 (priority=11, pos 2)." in capsys.readouterr().out
    assert cli_mod._cmd_queue(parser.parse_args(["queue", "a100", "bottom", "2"])) == 0
    capsys.readouterr()
    assert cli_mod._cmd_queue(parser.parse_args(["queue", "a100", "priority", "2", "-3"])) == 0
    capsys.readouterr()
    assert seen == [
        ("colab-a100", 2, "top"),
        ("colab-a100", 2, "bottom"),
        ("colab-a100", 2, "-3"),
    ]

    # Running job returns 1 with clear stderr; missing args return 2.
    assert cli_mod._cmd_queue(parser.parse_args(["queue", "a100", "top", "1"])) == 1
    assert "already running" in capsys.readouterr().err
    assert cli_mod._cmd_queue(parser.parse_args(["queue", "a100", "top"])) == 2
    assert cli_mod._cmd_queue(parser.parse_args(["queue", "a100", "priority", "2"])) == 2
    capsys.readouterr()
