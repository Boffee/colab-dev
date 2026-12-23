"""Unit tests for colab-dev (pure local, no network/Colab required)."""

from __future__ import annotations

import subprocess
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from colab_dev.cli import (
    _cmd_config,
    _first_subcommand_index,
    _insert_command_separator,
    _rewrite_shorthand_argv,
    build_parser,
)
from colab_dev.config import (
    add_session_sync,
    clear_session_config,
    load_project_config,
    load_session_config,
    merge_sync_specs,
    parse_env_pairs,
    parse_sync_spec,
    remove_session_sync,
)
from colab_dev.skill import read_bundled_skill, resolve_agents
from colab_dev.ssh import SSH_INCLUDE_BEGIN, SSH_INCLUDE_END, _strip_managed_block
from colab_dev.sync import (
    WorkspaceInfo,
    build_remote_exec_command,
    compute_env_spec,
    detect_workspace,
    list_git_sync_files,
)
from colab_dev.targets import parse_duration_seconds, parse_target


def test_parse_targets():
    t4 = parse_target("t4")
    assert t4.session_name == "colab-t4"
    assert t4.new_args() == ["new", "-s", "colab-t4", "--gpu", "T4", "--high-mem"]

    t4_2 = parse_target("t4:2")
    assert t4_2.session_name == "colab-t4-2"
    assert t4_2.new_args() == ["new", "-s", "colab-t4-2", "--gpu", "T4", "--high-mem"]

    t4_std = parse_target("T4:bench", std_mem=True)
    assert t4_std.session_name == "colab-t4-bench"
    assert t4_std.new_args() == ["new", "-s", "colab-t4-bench", "--gpu", "T4"]

    l4 = parse_target("l4")
    assert l4.new_args() == ["new", "-s", "colab-l4", "--gpu", "L4"]

    tpu = parse_target("v6e1:train")
    assert tpu.session_name == "colab-v6e1-train"
    assert tpu.new_args() == ["new", "-s", "colab-v6e1-train", "--tpu", "v6e1"]

    cpu = parse_target("cpu:build")
    assert cpu.session_name == "colab-cpu-build"
    assert cpu.new_args() == ["new", "-s", "colab-cpu-build", "--high-mem"]

    from_session = parse_target("colab-a100-exp1")
    assert from_session.runtime_type == "a100"
    assert from_session.label == "exp1"
    assert from_session.session_name == "colab-a100-exp1"

    with pytest.raises(ValueError):
        parse_target("rtx4090")

    with pytest.raises(ValueError):
        parse_target("t4:bad label!")


def test_parse_duration_and_env():
    assert parse_duration_seconds("0") == 0
    assert parse_duration_seconds("45") == 45
    assert parse_duration_seconds("30s") == 30
    assert parse_duration_seconds("15m") == 900
    assert parse_duration_seconds("2h") == 7200
    assert parse_duration_seconds("1d") == 86400
    with pytest.raises(ValueError):
        parse_duration_seconds("abc")

    assert parse_env_pairs(["FOO=bar", "A_1=x=y"]) == {"FOO": "bar", "A_1": "x=y"}
    with pytest.raises(ValueError):
        parse_env_pairs(["NOEQUALS"])
    with pytest.raises(ValueError):
        parse_env_pairs(["1BAD=x"])


def test_cli_shorthand_and_separator():
    assert _rewrite_shorthand_argv(["t4", "pytest", "-k", "sm75"]) == [
        "run",
        "t4",
        "pytest",
        "-k",
        "sm75",
    ]
    assert _rewrite_shorthand_argv(["ls"]) == ["ls"]
    assert _rewrite_shorthand_argv(["--version"]) == ["--version"]

    raw = [
        "-C",
        "/tmp",
        "t4:2",
        "--idle",
        "30m",
        "--wait",
        "20m",
        "--timeout",
        "5m",
        "--reinstall",
        "--add",
        "/tmp",
        "pytest",
        "-n0",
        "-k",
        "sm75",
    ]
    rewritten = _rewrite_shorthand_argv(raw)
    idx = _first_subcommand_index(rewritten)
    final = [*rewritten[:idx], *_insert_command_separator(rewritten[idx:])]
    parsed = build_parser().parse_args(final)
    assert parsed.cwd == "/tmp"
    assert parsed.target == "t4:2"
    assert parsed.idle == "30m"
    assert parsed.wait == "20m"
    assert parsed.timeout == "5m"
    assert parsed.reinstall is True
    assert parsed.add == ["/tmp"]
    assert parsed.command == ["pytest", "-n0", "-k", "sm75"]

    parsed_pull = build_parser().parse_args(["pull", "t4", "out/a.json", "-o", "./local"])
    assert parsed_pull.target == "t4"
    assert parsed_pull.remote_paths == ["out/a.json"]
    assert parsed_pull.dest == "./local"


def test_strip_managed_ssh_block():
    sample = (
        f"{SSH_INCLUDE_BEGIN}\nInclude /tmp/x\n{SSH_INCLUDE_END}\n\nHost github.com\n    User git\n"
    )
    assert _strip_managed_block(sample) == "Host github.com\n    User git\n"


def test_git_sync_file_listing_and_env_stamp(tmp_path: Path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / ".gitignore").write_text("ignored.txt\n.venv/\n")
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "demo"\n')
    (tmp_path / "uv.lock").write_text("version = 1\n")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("print(1)\n")
    (tmp_path / "ignored.txt").write_text("secret\n")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "bin").write_text("x\n")

    ws = detect_workspace(tmp_path / "src")
    assert ws.is_git
    assert ws.local_root == tmp_path.resolve()
    assert ws.rel_cwd == Path("src")
    assert ws.remote_cwd.endswith("/src")

    files = list_git_sync_files(tmp_path)
    assert "src/app.py" in files
    assert "pyproject.toml" in files
    assert "ignored.txt" not in files
    assert ".venv/bin" not in files

    mode, h1 = compute_env_spec(tmp_path)
    assert mode == "uv_project"
    assert h1 is not None
    (tmp_path / "uv.lock").write_text("version = 2\n")
    _, h2 = compute_env_spec(tmp_path)
    assert h1 != h2


def test_build_remote_exec_command():
    ws = WorkspaceInfo(local_root=Path("/tmp/myrepo"), rel_cwd=Path("sub"), is_git=True)
    cmd = build_remote_exec_command(
        ws,
        ["pytest", "-k", "sm 75"],
        env_vars={"TRITON_DEFAULT_FP_FUSION": "1"},
        timeout_seconds=300,
    )
    assert "cd /content/work/myrepo/sub" in cmd
    assert "TRITON_CACHE_DIR=/content/.cache/triton" in cmd
    assert "TRITON_DEFAULT_FP_FUSION=1" in cmd
    assert "timeout --foreground --kill-after=10s 300s pytest -k 'sm 75'" in cmd


def test_bundled_skill_and_agent_resolution():
    text = read_bundled_skill()
    assert "name: colab-dev" in text
    assert resolve_agents("all") == ["agy", "claude", "codex"]
    assert resolve_agents("claude") == ["claude"]
    with pytest.raises(ValueError):
        resolve_agents("unknown-agent")


def test_parse_sync_spec_and_merge(tmp_path: Path):
    sibling = tmp_path / "piper-kernels"
    sibling.mkdir()
    secret = tmp_path / "gcs-key.json"
    secret.write_text("{}\n")

    s1 = parse_sync_spec("piper-kernels", base_dir=tmp_path)
    assert s1.local_path == sibling.resolve()
    assert s1.remote_path == "/content/work/piper-kernels"

    s2 = parse_sync_spec(f"{secret}:/content/gcs-key.json")
    assert s2.local_path == secret.resolve()
    assert s2.remote_path == "/content/gcs-key.json"

    s3 = parse_sync_spec("piper-kernels:custom/dir", base_dir=tmp_path)
    assert s3.remote_path == "/content/work/custom/dir"

    merged = merge_sync_specs(
        [s1, s2],
        [s1],
        skip_local=sibling.resolve(),
        skip_remote="/content/work/piper-kernels",
    )
    assert merged == [s2]

    with pytest.raises(FileNotFoundError):
        parse_sync_spec("does-not-exist", base_dir=tmp_path)


def test_project_config_precedence(tmp_path: Path):
    sib_a = tmp_path / "sib-a"
    sib_b = tmp_path / "sib-b"
    sib_a.mkdir()
    sib_b.mkdir()
    proj = tmp_path / "app"
    proj.mkdir()

    (proj / "pyproject.toml").write_text(
        '[project]\nname = "app"\n\n'
        "[tool.colab-dev]\n"
        'add = ["../sib-a"]\n'
        'idle = "30m"\n'
        'uv_args = ["--dev"]\n'
        "[tool.colab-dev.env]\n"
        'A = "1"\n'
        'B = "2"\n'
    )
    (proj / ".colab-dev.local.toml").write_text(
        'add = ["../sib-b:/content/b"]\nidle = "15m"\n[env]\nB = "override"\n'
    )

    cfg = load_project_config(proj)
    assert cfg.idle == "15m"
    assert cfg.uv_args == ("--dev",)
    assert cfg.env == {"A": "1", "B": "override"}
    assert [(s.local_path, s.remote_path) for s in cfg.syncs] == [
        (sib_a.resolve(), "/content/work/sib-a"),
        (sib_b.resolve(), "/content/b"),
    ]


def test_session_config_cli_and_masking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    import colab_dev.cli as cli_mod
    import colab_dev.config as cfg_mod

    state_dir = tmp_path / "state"
    state_dir.mkdir()
    monkeypatch.setattr(cfg_mod, "STATE_DIR", state_dir)
    monkeypatch.setattr(cfg_mod, "ensure_dirs", lambda: None)
    monkeypatch.setattr(cli_mod, "check_control_master", lambda _s: False)
    monkeypatch.setattr(cli_mod, "session_exists", lambda _s: False)
    monkeypatch.setattr(cli_mod, "get_watchdog_info", lambda _s: (None, 0))
    monkeypatch.setattr(cli_mod, "cancel_watchdog", lambda _s: None)

    repo_a = tmp_path / "repo-a"
    repo_b = tmp_path / "repo-b"
    repo_a.mkdir()
    repo_b.mkdir()

    # Configure path, env var, and idle timer via `colab-dev config t4 ...`
    p = build_parser()
    args = p.parse_args(
        [
            "config",
            "t4",
            "--add",
            str(repo_a),
            "--add",
            f"{repo_b}:/content/b",
            "--env",
            "HF_TOKEN=super_secret_value",
            "--idle",
            "45m",
        ]
    )
    assert _cmd_config(args) == 0

    saved = load_session_config("colab-t4")
    assert len(saved.syncs) == 2
    assert saved.env == {"HF_TOKEN": "super_secret_value"}
    assert saved.idle == "45m"

    # Viewing config must print key name but NEVER echo the secret value.
    capsys.readouterr()
    assert _cmd_config(p.parse_args(["config", "t4"])) == 0
    out = capsys.readouterr().out
    assert "HF_TOKEN" in out
    assert "super_secret_value" not in out

    # Remove one path and unset env var.
    rm_args = p.parse_args(["config", "t4", "--remove", "repo-a", "--unset-env", "HF_TOKEN"])
    assert _cmd_config(rm_args) == 0
    saved = load_session_config("colab-t4")
    assert [s.remote_path for s in saved.syncs] == ["/content/b"]
    assert saved.env == {}

    # Clear all settings.
    assert _cmd_config(p.parse_args(["config", "t4", "--clear"])) == 0
    assert load_session_config("colab-t4").is_empty()

    # Low-level add/remove helpers still behave idempotently.
    spec_a = parse_sync_spec(str(repo_a))
    _, changed = add_session_sync("colab-t4", spec_a)
    assert changed
    assert remove_session_sync("colab-t4", "repo-a") == [spec_a]
    assert not clear_session_config("colab-t4")


def test_unauthenticated_detection_and_tty_handling(monkeypatch: pytest.MonkeyPatch):
    import colab_dev.colab as colab_mod

    assert colab_mod.is_unauthenticated_output(
        "", "To authorize colab-cli, visit this URL:\nEOFError: EOF when reading a line"
    )
    assert not colab_mod.is_unauthenticated_output("[colab-t4] endpoint", "")

    unauth_res = subprocess.CompletedProcess(
        args=["colab", "whoami"],
        returncode=1,
        stdout="",
        stderr="To authorize colab-cli...\nEnter the authorization code: EOFError",
    )
    monkeypatch.setattr(colab_mod, "run_colab", lambda *a, **kw: unauth_res)

    # Non-TTY (e.g. coding agent): must fail fast with actionable message, never hang.
    monkeypatch.setattr(colab_mod, "is_interactive_tty", lambda: False)
    with pytest.raises(RuntimeError, match="colab-dev login"):
        colab_mod.ensure_colab_auth(allow_interactive=True)

    # Interactive TTY: triggers interactive_login() seamlessly.
    called: list[bool] = []
    monkeypatch.setattr(colab_mod, "is_interactive_tty", lambda: True)
    monkeypatch.setattr(colab_mod, "interactive_login", lambda **kw: called.append(True))
    assert colab_mod.ensure_colab_auth(allow_interactive=True) is False
    assert called == [True]

    # Missing colaboratory scope raises clear --reauth guidance.
    bad_scope = subprocess.CompletedProcess(
        args=["colab", "whoami"],
        returncode=0,
        stdout="Email: user@gmail.com\nScopes:\n  - openid\n",
        stderr="",
    )
    monkeypatch.setattr(colab_mod, "run_colab", lambda *a, **kw: bad_scope)
    with pytest.raises(RuntimeError, match="colaboratory"):
        colab_mod.ensure_colab_auth(allow_interactive=True)


def test_setup_wizard_flow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import colab_dev.cli as cli_mod

    key_path = tmp_path / "id_ed25519"
    key_path.write_text("dummy\n")
    skill_path = tmp_path / "skills" / "SKILL.md"
    ssh_cfg = tmp_path / "ssh_config"

    monkeypatch.setattr(cli_mod, "is_interactive_tty", lambda: True)
    monkeypatch.setattr(cli_mod, "ensure_colab_auth", lambda **kw: True)
    monkeypatch.setattr(cli_mod, "find_ssh_identity", lambda: key_path)
    monkeypatch.setattr(cli_mod, "ensure_ssh_config", lambda: ssh_cfg)
    monkeypatch.setattr(cli_mod, "resolve_agents", lambda _a: ["agy"])
    monkeypatch.setattr(cli_mod, "AGENT_SKILL_TARGETS", {"agy": skill_path})
    monkeypatch.setattr(cli_mod, "USER_SSH_CONFIG", tmp_path / "user_ssh_config")

    installed_calls: list[str] = []

    def fake_install_skills(agent: str):
        installed_calls.append(agent)
        skill_path.parent.mkdir(parents=True, exist_ok=True)
        skill_path.write_text("skill\n")
        return [("agy", skill_path)]

    monkeypatch.setattr(cli_mod, "install_skills", fake_install_skills)

    # Answer 'y' to skill install, '' (default No) to ~/.ssh/config modification.
    answers = iter(["y", ""])
    monkeypatch.setattr("builtins.input", lambda _p="": next(answers))

    args = build_parser().parse_args(["setup"])
    assert cli_mod._cmd_setup(args) == 0
    assert installed_calls == ["auto"]
    assert not (tmp_path / "user_ssh_config").exists()

    # Non-TTY setup must fail fast with exit code 1.
    monkeypatch.setattr(cli_mod, "is_interactive_tty", lambda: False)
    assert cli_mod._cmd_setup(args) == 1


def test_file_lock_serializes_concurrent_prep(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import threading
    import time

    import colab_dev.targets as targets_mod

    state_dir = tmp_path / "state"
    state_dir.mkdir()
    monkeypatch.setattr(targets_mod, "STATE_DIR", state_dir)
    monkeypatch.setattr(targets_mod, "ensure_dirs", lambda: None)

    in_critical = 0
    max_overlap = 0
    guard = threading.Lock()

    def worker():
        nonlocal in_critical, max_overlap
        with targets_mod.file_lock("prepare-colab-t4"):
            with guard:
                in_critical += 1
                max_overlap = max(max_overlap, in_critical)
            time.sleep(0.03)
            with guard:
                in_critical -= 1

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert max_overlap == 1


def test_cleanup_all_sockets_handles_hashed_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import colab_dev.ssh as ssh_mod

    socks_dir = tmp_path / "sockets"
    socks_dir.mkdir()
    hashed_sock = socks_dir / "deadbeef0123456789abcdef.sock"
    hashed_sock.write_text("")

    monkeypatch.setattr(ssh_mod, "SOCKETS_DIR", socks_dir)
    monkeypatch.setattr(ssh_mod, "MANAGED_SSH_CONFIG", tmp_path / "nonexistent_ssh_config")

    assert ssh_mod.cleanup_all_sockets() == 1
    assert not hashed_sock.exists()


def test_config_idle_zero_cancels_watchdog_when_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import colab_dev.cli as cli_mod
    import colab_dev.config as cfg_mod

    state_dir = tmp_path / "state"
    state_dir.mkdir()
    monkeypatch.setattr(cfg_mod, "STATE_DIR", state_dir)
    monkeypatch.setattr(cfg_mod, "ensure_dirs", lambda: None)
    monkeypatch.setattr(cli_mod, "check_control_master", lambda _s: False)
    monkeypatch.setattr(cli_mod, "session_exists", lambda _s: False)

    cancelled: list[str] = []
    monkeypatch.setattr(cli_mod, "cancel_watchdog", lambda s: cancelled.append(s))

    args = build_parser().parse_args(["config", "t4", "--idle", "0"])
    assert _cmd_config(args) == 0
    assert cancelled == ["colab-t4"]


def test_stop_multiple_targets_does_not_short_circuit(monkeypatch: pytest.MonkeyPatch):
    import colab_dev.cli as cli_mod

    torn_down: list[str] = []

    def fake_teardown(session_name: str) -> bool:
        torn_down.append(session_name)
        return session_name != "colab-t4"

    monkeypatch.setattr(cli_mod, "_teardown_session", fake_teardown)

    args = build_parser().parse_args(["stop", "t4", "a100"])
    assert cli_mod._cmd_stop(args) == 1
    assert torn_down == ["colab-t4", "colab-a100"]


def test_create_session_retries_503_with_flat_delay(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    import colab_dev.colab as colab_mod

    now = [0.0]
    sleeps: list[float] = []
    seen_envs: list[dict[str, str] | None] = []
    outcomes = [
        (30.0, 1, "", "[colab] Backend returned HTTP 503 while allocating L4."),
        (30.0, 1, "", "[colab] Backend returned HTTP 502 while allocating L4."),
        (2.5, 0, "[colab] Session READY.\n", ""),
    ]

    def fake_run_colab(args, **kw):
        seen_envs.append(kw.get("env"))
        dur, rc, out, err = outcomes.pop(0)
        now[0] += dur
        return subprocess.CompletedProcess(
            args=["colab", *args], returncode=rc, stdout=out, stderr=err
        )

    def fake_sleep(secs: float) -> None:
        sleeps.append(secs)
        now[0] += secs

    monkeypatch.setattr(colab_mod, "run_colab", fake_run_colab)
    monkeypatch.setattr(colab_mod.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(colab_mod.time, "sleep", fake_sleep)

    colab_mod.create_session(parse_target("l4"), wait_seconds=600)

    assert sleeps == [3, 3]
    assert all(
        env == {"COLAB_CLI_ASSIGN_RETRIES": "0", "COLAB_CLI_RETRY_BACKOFF": "0"}
        for env in seen_envs
    )
    stderr = capsys.readouterr().err
    assert "l4 busy (HTTP 503); retrying in 3s (attempt 2, 30s elapsed)" in stderr
    assert "l4 busy (HTTP 502); retrying in 3s (attempt 3, 63s elapsed)" in stderr


def test_create_session_fail_fast_and_budget_exhausted(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    import colab_dev.colab as colab_mod

    sleeps: list[float] = []
    monkeypatch.setattr(colab_mod.time, "sleep", lambda s: sleeps.append(s))

    # Non-retryable error (HTTP 412 / precondition failed) fails immediately without sleeping.
    monkeypatch.setattr(
        colab_mod,
        "run_colab",
        lambda args, **kw: subprocess.CompletedProcess(
            args=["colab", *args],
            returncode=1,
            stdout="",
            stderr="[colab] Allocation refused (precondition failed).",
        ),
    )
    with pytest.raises(RuntimeError, match="Failed to create Colab session 'colab-l4'"):
        colab_mod.create_session(parse_target("l4"), wait_seconds=600)
    assert sleeps == []
    assert "precondition failed" in capsys.readouterr().err

    # wait_seconds=0 fails on the first 503 without retrying.
    monkeypatch.setattr(
        colab_mod,
        "run_colab",
        lambda args, **kw: subprocess.CompletedProcess(
            args=["colab", *args],
            returncode=1,
            stdout="",
            stderr="[colab] Backend returned HTTP 503 while allocating L4.",
        ),
    )
    with pytest.raises(RuntimeError, match="Failed to create Colab session 'colab-l4'"):
        colab_mod.create_session(parse_target("l4"), wait_seconds=0)
    assert sleeps == []
    capsys.readouterr()

    # Exhausting wait budget stops cleanly after deadline.
    now = [0.0]

    def always_503(args, **kw):
        now[0] += 30.0
        return subprocess.CompletedProcess(
            args=["colab", *args],
            returncode=1,
            stdout="",
            stderr="[colab] Backend returned HTTP 503 while allocating L4.",
        )

    def advance_sleep(secs: float) -> None:
        sleeps.append(secs)
        now[0] += secs

    monkeypatch.setattr(colab_mod, "run_colab", always_503)
    monkeypatch.setattr(colab_mod.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(colab_mod.time, "sleep", advance_sleep)

    with pytest.raises(RuntimeError, match="Failed to create Colab session 'colab-l4'"):
        colab_mod.create_session(parse_target("l4"), wait_seconds=70)
    assert sleeps == [3, 3]
    assert "HTTP 503" in capsys.readouterr().err


def test_parse_session_entries_detects_untracked():
    import colab_dev.colab as colab_mod

    out = (
        "[colab-t4] ep-t4 | Hardware: T4 | Shape: High-RAM | Variant: GPU\n"
        "[?] ep-a100 | Hardware: A100 | Shape: Standard | Variant: GPU\n"
    )
    assert colab_mod.parse_session_names(out) == ["colab-t4"]
    assert colab_mod._parse_session_entries(out) == (["colab-t4"], True)
    assert colab_mod._parse_session_entries("[colab-t4] ep-t4 | Hardware: T4\n") == (
        ["colab-t4"],
        False,
    )


def _mk_fake_assignment(ep: str, acc: str, shape: str, variant: str = "GPU") -> SimpleNamespace:
    return SimpleNamespace(
        endpoint=ep,
        accelerator=SimpleNamespace(value=acc),
        machine_shape=SimpleNamespace(name=shape),
        variant=SimpleNamespace(name=variant),
        runtime_proxy_info=SimpleNamespace(
            token=f"tok-{ep}",
            url=f"https://{ep}.example",
            expires_at=lambda: datetime(2030, 1, 1, tzinfo=UTC),
        ),
    )


def test_adopt_matching_session_picks_untracked_shape_match(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    import colab_cli.common as colab_common

    import colab_dev.colab as colab_mod

    added: list[Any] = []
    fake_sessions = {"colab-t4": SimpleNamespace(endpoint="ep-t4")}
    fake_assignments = [
        _mk_fake_assignment("ep-t4", "T4", "STANDARD"),
        _mk_fake_assignment("ep-a100-std", "A100", "STANDARD"),
        _mk_fake_assignment("ep-a100-hm", "A100", "HIGH_RAM"),
        _mk_fake_assignment("ep-cpu", "NONE", "STANDARD", variant="DEFAULT"),
        _mk_fake_assignment("ep-v6e1", "V6E1", "STANDARD", variant="TPU"),
    ]

    class FakeStore:
        def list(self):
            return fake_sessions

        def add(self, s):
            added.append(s)

    fake_state = SimpleNamespace(
        use_public_api=None,
        store=FakeStore(),
        client=SimpleNamespace(list_assignments=lambda: fake_assignments),
    )
    monkeypatch.setattr(colab_common, "state", fake_state)
    monkeypatch.setenv("COLAB_CLI_PUBLIC_API", "1")

    ep = colab_mod.adopt_matching_session(parse_target("a100"))
    assert ep == "ep-a100-hm"
    assert fake_state.use_public_api is True
    assert len(added) == 1
    assert added[0].name == "colab-a100"
    assert added[0].endpoint == "ep-a100-hm"
    assert "Adopted existing A100 High-RAM runtime (ep-a100-hm)" in capsys.readouterr().err

    # --std-mem prefers STANDARD over HIGH_RAM.
    assert colab_mod.adopt_matching_session(parse_target("a100", std_mem=True)) == "ep-a100-std"
    capsys.readouterr()

    # CPU maps to NONE and TPUs map to uppercase accelerator values.
    assert colab_mod.adopt_matching_session(parse_target("cpu")) == "ep-cpu"
    assert "requested High-RAM" in capsys.readouterr().err
    assert colab_mod.adopt_matching_session(parse_target("v6e1")) == "ep-v6e1"
    capsys.readouterr()

    # Already-tracked T4 and absent hardware should NOT be adopted.
    assert colab_mod.adopt_matching_session(parse_target("t4")) is None
    assert colab_mod.adopt_matching_session(parse_target("l4")) is None


def test_adopt_matching_session_never_blocks_on_oauth_input(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    import sys

    import colab_cli.common as colab_common

    import colab_dev.colab as colab_mod

    def prompt_and_list():
        print("noisy stdout from colab-cli")
        input("Enter the authorization code: ")
        return []

    fake_state = SimpleNamespace(
        use_public_api=None,
        store=SimpleNamespace(list=lambda: {}, add=lambda _s: None),
        client=SimpleNamespace(list_assignments=prompt_and_list),
    )
    monkeypatch.setattr(colab_common, "state", fake_state)
    monkeypatch.delenv("COLAB_CLI_PUBLIC_API", raising=False)

    orig_stdin = sys.stdin
    assert colab_mod.adopt_matching_session(parse_target("t4")) is None
    assert sys.stdin is orig_stdin
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "not authenticated in-process" in captured.err


def test_ensure_ready_adoption_flows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import colab_dev.cli as cli_mod

    key = tmp_path / "id_ed25519"
    key.write_text("dummy\n")
    monkeypatch.setattr(cli_mod, "_maybe_create_ssh_key", lambda: key)
    monkeypatch.setattr(cli_mod, "ensure_ssh_config", lambda: tmp_path / "ssh_config")
    monkeypatch.setattr(cli_mod, "check_control_master", lambda _s: False)
    monkeypatch.setattr(cli_mod, "invalidate_session_cache", lambda _s: None)
    monkeypatch.setattr(cli_mod, "close_control_master", lambda _s: None)
    monkeypatch.setattr(cli_mod, "cancel_watchdog", lambda _s: None)

    events: list[str] = []
    monkeypatch.setattr(cli_mod, "stop_session", lambda s: events.append(f"stop:{s}") or True)
    monkeypatch.setattr(cli_mod, "forget_local_session", lambda s: events.append(f"forget:{s}"))
    monkeypatch.setattr(
        cli_mod,
        "create_session",
        lambda t, wait_seconds=0: events.append(f"create:{t.session_name}"),
    )

    # No untracked sessions -> skip adoption entirely and provision directly.
    monkeypatch.setattr(cli_mod, "list_sessions_state", lambda: ([], False))
    monkeypatch.setattr(
        cli_mod, "adopt_matching_session", lambda t: events.append(f"adopt:{t.session_name}")
    )
    assert cli_mod._ensure_ready(parse_target("t4")) == (False, True)
    assert events == ["create:colab-t4"]

    # Untracked session adopted and accepts SSH -> reuse without create or stop.
    events.clear()
    monkeypatch.setattr(cli_mod, "list_sessions_state", lambda: ([], True))
    monkeypatch.setattr(
        cli_mod,
        "adopt_matching_session",
        lambda t: (events.append(f"adopt:{t.session_name}"), "ep-1")[1],
    )
    monkeypatch.setattr(cli_mod, "probe_ssh", lambda _s: True)
    assert cli_mod._ensure_ready(parse_target("t4")) == (False, False)
    assert events == ["adopt:colab-t4"]

    # Adopted session rejects SSH twice -> detach without stopping, then provision.
    events.clear()
    monkeypatch.setattr(cli_mod, "probe_ssh", lambda _s: False)
    assert cli_mod._ensure_ready(parse_target("t4")) == (False, True)
    assert events == ["adopt:colab-t4", "forget:colab-t4", "create:colab-t4"]

    # --fresh skips adoption completely.
    events.clear()
    monkeypatch.setattr(cli_mod, "session_exists", lambda _s: False)
    assert cli_mod._ensure_ready(parse_target("t4"), fresh=True) == (False, True)
    assert events == ["create:colab-t4"]


def test_detect_update_command_and_cmd_update(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    import json
    from importlib import metadata

    import colab_dev.cli as cli_mod

    class FakeDist:
        def __init__(self, editable: bool):
            self._editable = editable

        def read_text(self, name: str):
            if name == "direct_url.json" and self._editable:
                return json.dumps({"dir_info": {"editable": True}})
            return None

    # Editable checkout refuses to overwrite with PyPI.
    monkeypatch.setattr(metadata, "distribution", lambda _n: FakeDist(editable=True))
    assert cli_mod._detect_update_command() == (None, "editable")
    assert cli_mod._cmd_update(build_parser().parse_args(["update"])) == 0
    assert "Editable/source install" in capsys.readouterr().err

    # uv tool install uses `uv tool upgrade colab-dev` (matching sys.prefix, not resolved symlink).
    monkeypatch.setattr(metadata, "distribution", lambda _n: FakeDist(editable=False))
    monkeypatch.setattr(cli_mod.sys, "prefix", "/Users/dev/.local/share/uv/tools/colab-dev")
    monkeypatch.setattr(
        cli_mod.shutil, "which", lambda name: "/opt/bin/uv" if name == "uv" else None
    )
    assert cli_mod._detect_update_command() == (
        ["/opt/bin/uv", "tool", "upgrade", "colab-dev"],
        "uv tool",
    )

    # _cmd_update runs upgrade command and reports before/after version.
    seen_cmds: list[list[str]] = []

    def fake_run(cmd, **kw):
        seen_cmds.append(list(cmd))
        if "-c" in cmd:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="9.9.9\n", stderr="")
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli_mod.subprocess, "run", fake_run)
    monkeypatch.setattr(cli_mod, "AGENT_SKILL_TARGETS", {})
    assert cli_mod._cmd_update(build_parser().parse_args(["update"])) == 0
    assert seen_cmds[0] == ["/opt/bin/uv", "tool", "upgrade", "colab-dev"]
    assert "-> 9.9.9" in capsys.readouterr().out

    # pipx install uses `pipx upgrade colab-dev`.
    monkeypatch.setattr(cli_mod.sys, "prefix", "/Users/dev/.local/share/pipx/venvs/colab-dev")
    monkeypatch.setattr(
        cli_mod.shutil, "which", lambda name: "/opt/bin/pipx" if name == "pipx" else None
    )
    assert cli_mod._detect_update_command() == (["/opt/bin/pipx", "upgrade", "colab-dev"], "pipx")
