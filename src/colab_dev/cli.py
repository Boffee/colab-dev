"""Command-line interface for colab-dev."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path

from colab_dev import __version__
from colab_dev.colab import (
    DEFAULT_PROVISION_WAIT_SECONDS,
    adopt_matching_session,
    create_session,
    ensure_colab_auth,
    find_colab_bin,
    forget_local_session,
    interactive_login,
    is_interactive_tty,
    is_unauthenticated_output,
    list_active_sessions,
    list_sessions_state,
    parse_session_names,
    run_colab,
    session_exists,
    stop_session,
)
from colab_dev.config import (
    SyncSpec,
    add_session_sync,
    clear_session_config,
    list_configured_sessions,
    load_project_config,
    load_session_config,
    merge_sync_specs,
    parse_env_pairs,
    parse_sync_spec,
    remove_session_sync,
    save_session_config,
)
from colab_dev.queue import (
    JobCanceledError,
    QueueSlot,
    acquire_queue_slot,
    cancel_remote_jobs,
    format_queue_lines,
    format_queue_summary,
    list_remote_queue,
    reprioritize_remote_job,
    wrap_exec_command,
)
from colab_dev.skill import (
    AGENT_SKILL_TARGETS,
    install_skills,
    read_bundled_skill,
    resolve_agents,
    uninstall_skills,
)
from colab_dev.ssh import (
    MANAGED_SSH_CONFIG,
    SSH_INCLUDE_BEGIN,
    USER_SSH_CONFIG,
    check_control_master,
    cleanup_all_sockets,
    close_control_master,
    ensure_ssh_config,
    find_ssh_identity,
    generate_ed25519_key,
    has_local_rsync,
    install_user_ssh_include,
    probe_ssh,
    remove_managed_ssh_config,
    run_remote,
    ssh_base_args,
    uninstall_user_ssh_include,
)
from colab_dev.sync import (
    WorkspaceInfo,
    build_remote_exec_command,
    detect_workspace,
    ensure_remote_env,
    invalidate_session_cache,
    sync_extra,
    sync_workspace,
)
from colab_dev.targets import (
    ALL_RUNTIME_TYPES,
    CONFIG_DIR,
    Target,
    file_lock,
    looks_like_target,
    parse_duration_seconds,
    parse_target,
)
from colab_dev.watchdog import (
    cancel_watchdog,
    cleanup_all_watchdogs,
    configure_watchdog,
    get_watchdog_info,
    track_command,
)

SUBCOMMANDS = frozenset(
    {
        "run",
        "shell",
        "push",
        "pull",
        "config",
        "ls",
        "queue",
        "cancel",
        "stop",
        "setup",
        "login",
        "doctor",
        "skill",
        "ssh-config",
        "update",
        "clean",
    }
)
_RUN_VALUE_FLAGS = frozenset(
    {
        "--add",
        "--uv-args",
        "--idle",
        "--wait",
        "--queue-wait",
        "--priority",
        "--timeout",
        "--env",
        "--pull",
    }
)
_RUN_BOOL_FLAGS = frozenset(
    {"--std-mem", "--fresh", "--no-sync", "--no-env", "--reinstall", "--raw", "--no-queue"}
)


def _format_duration(seconds: int) -> str:
    if seconds <= 0:
        return "off"
    if seconds % 3600 == 0:
        return f"{seconds // 3600}h"
    if seconds % 60 == 0:
        return f"{seconds // 60}m"
    return f"{seconds}s"


def _prompt_yes_no(prompt: str, *, default: bool = True) -> bool:
    suffix = "[Y/n]" if default else "[y/N]"
    reply = input(f"{prompt} {suffix} ").strip().lower()
    return default if not reply else reply in ("y", "yes")


def _maybe_create_ssh_key(*, prefix: str = "[colab-dev] ") -> Path | None:
    if (key := find_ssh_identity()) is not None:
        return key
    if is_interactive_tty() and _prompt_yes_no(
        f"{prefix}No Ed25519 SSH key found. Create ~/.ssh/id_ed25519 now?",
        default=True,
    ):
        key = generate_ed25519_key()
        print(f"{prefix}Created SSH key: {key}", file=sys.stderr)
        return key
    return None


def _teardown_session(session_name: str) -> bool:
    cancel_watchdog(session_name)
    close_control_master(session_name)
    invalidate_session_cache(session_name)
    clear_session_config(session_name)
    return stop_session(session_name)


def _probe_with_reconnect(session: str) -> bool:
    """Probe SSH, retrying once after closing any stale ControlMaster socket."""
    if probe_ssh(session):
        return True
    close_control_master(session)
    return probe_ssh(session)


def _ensure_ready(
    target: Target,
    *,
    fresh: bool = False,
    wait_seconds: int = DEFAULT_PROVISION_WAIT_SECONDS,
) -> tuple[bool, bool]:
    """Ensure `target` is provisioned and reachable. Returns (reused_warm_conn, created_new)."""
    session = target.session_name
    _maybe_create_ssh_key()
    ensure_ssh_config()

    if fresh:
        cancel_watchdog(session)
        close_control_master(session)
        invalidate_session_cache(session)
        if session_exists(session):
            stop_session(session)
        create_session(target, wait_seconds=wait_seconds)
        return False, True

    if check_control_master(session):
        return True, False

    invalidate_session_cache(session)
    named_sessions, has_untracked = list_sessions_state()
    if session in named_sessions:
        if _probe_with_reconnect(session):
            return False, False
        print(f"[colab-dev] Runtime '{session}' became unreachable; recreating...", file=sys.stderr)
        stop_session(session)

    close_control_master(session)
    if has_untracked and adopt_matching_session(target) is not None:
        if _probe_with_reconnect(session):
            return False, False
        print(
            f"[colab-dev] Adopted runtime '{session}' did not accept SSH; "
            "detaching without stopping it...",
            file=sys.stderr,
        )
        forget_local_session(session)

    create_session(target, wait_seconds=wait_seconds)
    return False, True


def _pull_artifact(
    session_name: str,
    remote_root: str,
    remote_path: str,
    dest_path: Path | None = None,
) -> None:
    src = remote_path if remote_path.startswith("/") else f"{remote_root}/{remote_path}"
    dest = dest_path or (Path.cwd() / Path(remote_path).name)
    sock_args = ssh_base_args(session_name, config_path=ensure_ssh_config())
    print(f"[colab-dev] Pulling {src} -> {dest}", file=sys.stderr)
    res = subprocess.run(
        ["scp", "-r", *sock_args[1:], f"{session_name}:{src}", str(dest)], check=False
    )
    if res.returncode != 0:
        raise RuntimeError(f"Failed to pull {src} from {session_name} (exit {res.returncode}).")


def _ensure_session_ready(
    target: Target,
    ws: WorkspaceInfo,
    args: argparse.Namespace,
) -> tuple[bool, list[SyncSpec], dict[str, str], list[str] | None]:
    """Ensure the runtime is ready under a local prepare lock (without syncing files yet)."""
    proj_cfg = load_project_config(ws.local_root)
    cli_syncs = [parse_sync_spec(raw) for raw in (args.add or [])]
    cli_env = parse_env_pairs(getattr(args, "env", None))
    wait_s = parse_duration_seconds(args.wait)
    uv_args = (
        args.uv_args.split()
        if args.uv_args
        else (list(proj_cfg.uv_args) if proj_cfg.uv_args else None)
    )

    with file_lock(f"prepare-{target.session_name}"):
        sess_cfg = load_session_config(target.session_name)
        extra_syncs = merge_sync_specs(
            proj_cfg.syncs,
            sess_cfg.syncs,
            cli_syncs,
            skip_local=ws.local_root,
            skip_remote=ws.remote_root,
        )
        merged_env = {**proj_cfg.env, **sess_cfg.env, **cli_env}

        explicit_idle: int | None = None
        if args.idle is not None:
            explicit_idle = parse_duration_seconds(args.idle)
            sess_cfg.idle = None if explicit_idle == 0 else args.idle
            save_session_config(target.session_name, sess_cfg)
        elif get_watchdog_info(target.session_name)[0] is None:
            if (fallback := sess_cfg.idle or proj_cfg.idle) is not None:
                explicit_idle = parse_duration_seconds(fallback)

        if args.fresh and not args.no_queue:
            is_up = check_control_master(target.session_name) or session_exists(target.session_name)
            if is_up and (qinfo := list_remote_queue(target.session_name)) is not None and qinfo[0]:
                summary = format_queue_summary(qinfo[0], qinfo[1])
                raise RuntimeError(
                    f"Runtime '{target.session_name}' has active queue job(s) ({summary}). "
                    f"Wait, run `colab-dev cancel {target.runtime_type} --all`, "
                    "or pass `--no-queue` to force recreate."
                )

        reused, created = _ensure_ready(target, fresh=args.fresh, wait_seconds=wait_s)
        if explicit_idle is not None:
            configure_watchdog(target.session_name, explicit_idle)

        if created:
            _, active_idle = get_watchdog_info(target.session_name)
            idle_note = (
                f"auto-stop: {_format_duration(active_idle)}"
                if active_idle > 0
                else f"auto-stop: off — use `--idle 30m` or `colab-dev stop {target.runtime_type}`"
            )
            print(
                f"[colab-dev] Ready: {target.session_name} "
                f"(one-way sync -> {ws.remote_root}; {idle_note})",
                file=sys.stderr,
            )

    return reused, extra_syncs, merged_env, uv_args


def _sync_workspace_and_env(
    target: Target,
    ws: WorkspaceInfo,
    args: argparse.Namespace,
    extra_syncs: list[SyncSpec],
    uv_args: list[str] | None,
    *,
    reuse_mux: bool,
    verify_env_stamp: bool = False,
    slot: QueueSlot | None = None,
) -> None:
    if not args.no_sync:
        sync_workspace(target.session_name, ws, reuse_mux=reuse_mux)
        for spec in extra_syncs:
            if slot is not None:
                slot.check_canceled()
            sync_extra(target.session_name, spec, reuse_mux=reuse_mux)
    if not args.no_env:
        if slot is not None:
            slot.check_canceled()
        ensure_remote_env(
            target.session_name,
            ws,
            force=args.reinstall,
            reuse_mux=reuse_mux and not verify_env_stamp,
            uv_sync_extra_args=uv_args,
        )


@contextmanager
def _session_turn(
    target: Target,
    ws: WorkspaceInfo,
    args: argparse.Namespace,
    cmd_label: list[str],
) -> Iterator[tuple[list[SyncSpec], dict[str, str], QueueSlot | None]]:
    """Ensure ready, acquire queue slot (or local prepare lock with --no-queue), and sync."""
    queue_wait_s = parse_duration_seconds(args.queue_wait) if args.queue_wait is not None else None
    reused, extras, merged_env, uv_args = _ensure_session_ready(target, ws, args)
    if args.no_queue:
        with file_lock(f"prepare-{target.session_name}"):
            _sync_workspace_and_env(target, ws, args, extras, uv_args, reuse_mux=reused)
        yield extras, merged_env, None
        return
    with acquire_queue_slot(
        target.session_name,
        cmd_label,
        priority=getattr(args, "priority", 0),
        queue_wait_seconds=queue_wait_s,
        reuse_mux=reused,
    ) as slot:
        # Keep cached remote dir/rsync checks on warm mux, but always re-check the
        # remote env stamp in case another machine changed `.venv` on this VM.
        _sync_workspace_and_env(
            target,
            ws,
            args,
            extras,
            uv_args,
            reuse_mux=reused,
            verify_env_stamp=True,
            slot=slot,
        )
        yield extras, merged_env, slot


def _execute_remote_job(
    target: Target,
    ws: WorkspaceInfo,
    args: argparse.Namespace,
    cmd: list[str],
    merged_env: dict[str, str],
    timeout_s: int | None,
    *,
    slot: QueueSlot | None = None,
) -> int:
    if slot is not None:
        slot.check_canceled()
    remote_cmd = build_remote_exec_command(
        ws,
        cmd,
        env_vars=merged_env,
        use_venv=not args.raw,
        timeout_seconds=timeout_s,
    )
    if slot is None:
        try:
            exit_code = run_remote(
                target.session_name,
                remote_cmd,
                timeout=float(timeout_s + 15) if timeout_s else None,
            ).returncode
        except subprocess.TimeoutExpired:
            exit_code = 124
    else:
        wrapped = wrap_exec_command(slot.ticket_id, remote_cmd)
        with slot.running_remote():
            try:
                exit_code = run_remote(
                    target.session_name,
                    wrapped,
                    timeout=float(timeout_s + 15) if timeout_s else None,
                ).returncode
                if exit_code == 255:
                    slot.keep_if_pid_alive = True
            except subprocess.TimeoutExpired:
                exit_code = 124
                try:
                    cancel_remote_jobs(target.session_name, slot.ticket_id)
                except Exception:
                    slot.keep_if_pid_alive = True
        if exit_code in (130, 137, 143):
            slot.check_remote_canceled()
        else:
            slot.check_canceled()
    for path in args.pull:
        _pull_artifact(target.session_name, ws.remote_root, path)
    return exit_code


def _cmd_run(args: argparse.Namespace) -> int:
    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print(
            "[colab-dev] No command provided. Example: `colab-dev t4 pytest tests/` "
            "or `colab-dev shell t4`.",
            file=sys.stderr,
        )
        return 2

    target = parse_target(args.target, std_mem=args.std_mem)
    timeout_s = parse_duration_seconds(args.timeout) if args.timeout else None
    ws = detect_workspace()

    with (
        track_command(target.session_name),
        _session_turn(target, ws, args, cmd) as (
            _,
            merged_env,
            slot,
        ),
    ):
        return _execute_remote_job(target, ws, args, cmd, merged_env, timeout_s, slot=slot)


def _cmd_push(args: argparse.Namespace) -> int:
    target = parse_target(args.target, std_mem=args.std_mem)
    ws = detect_workspace()
    with (
        track_command(target.session_name),
        _session_turn(target, ws, args, ["push"]) as (
            extras,
            _,
            _,
        ),
    ):
        pass
    print(f"[colab-dev] Synced {ws.local_root} -> {target.session_name}:{ws.remote_root}")
    for spec in extras:
        print(f"[colab-dev] Synced {spec.format_short()}")
    return 0


def _cmd_pull(args: argparse.Namespace) -> int:
    target = parse_target(args.target)
    ws = detect_workspace()
    ensure_ssh_config()
    if not check_control_master(target.session_name) and not session_exists(target.session_name):
        raise RuntimeError(f"Runtime '{target.session_name}' is not running.")
    dest = Path(args.dest).expanduser() if args.dest else None
    if dest is not None and len(args.remote_paths) > 1 and not dest.is_dir():
        dest.mkdir(parents=True, exist_ok=True)
    for rpath in args.remote_paths:
        target_dest = (dest / Path(rpath).name) if (dest and dest.is_dir()) else dest
        _pull_artifact(target.session_name, ws.remote_root, rpath, target_dest)
    return 0


def _cmd_shell(args: argparse.Namespace) -> int:
    target = parse_target(args.target, std_mem=args.std_mem)
    ws = detect_workspace()
    with track_command(target.session_name):
        reused, extras, merged_env, uv_args = _ensure_session_ready(target, ws, args)
        if not args.no_queue and (qinfo := list_remote_queue(target.session_name)) is not None:
            if qinfo[0]:
                summary = format_queue_summary(qinfo[0], qinfo[1])
                print(
                    f"[colab-dev] Note: queue on {target.session_name} is busy ({summary}); "
                    "opening shell without waiting.",
                    file=sys.stderr,
                )
        with file_lock(f"prepare-{target.session_name}"):
            _sync_workspace_and_env(target, ws, args, extras, uv_args, reuse_mux=reused)
        remote_cmd = build_remote_exec_command(
            ws, ["bash", "-l"], env_vars=merged_env, use_venv=True
        )
        res = run_remote(target.session_name, remote_cmd, tty=True)
    return res.returncode


def _print_session_config(session_name: str) -> None:
    cfg = load_session_config(session_name)
    wd_pid, live_idle = get_watchdog_info(session_name)
    idle_str = (
        f"{_format_duration(live_idle)} (active)"
        if live_idle > 0 and wd_pid
        else (f"{cfg.idle} (applies on next start)" if cfg.idle else "off")
    )
    print(f"{session_name}:\n  auto-stop: {idle_str}")
    if cfg.syncs:
        print("  extra paths:")
        for spec in cfg.syncs:
            print(f"    {spec.format_short()}")
    else:
        print("  extra paths: (none)")
    names = ", ".join(sorted(cfg.env)) if cfg.env else "(none)"
    print(f"  env vars: {names}")


def _cmd_config(args: argparse.Namespace) -> int:
    if not args.target:
        sessions = list_configured_sessions()
        if not sessions:
            print(
                "[colab-dev] No persisted session settings. "
                "Example: `colab-dev config t4 --idle 30m`"
            )
            return 0
        for s in sessions:
            _print_session_config(s)
        return 0

    session = parse_target(args.target).session_name
    mutating = any(
        [args.clear, args.add, args.remove, args.env, args.unset_env, args.idle is not None]
    )
    if not mutating:
        _print_session_config(session)
        return 0

    if args.clear:
        cancel_watchdog(session)
        clear_session_config(session)
        print(f"[colab-dev] Cleared persisted settings for {session}.")
        return 0

    for raw in args.add:
        spec = parse_sync_spec(raw, must_exist=True)
        _, changed = add_session_sync(session, spec)
        verb = "Added" if changed else "Already configured"
        print(f"[colab-dev] {verb} on {session}: {spec.format_short()}")

    for selector in args.remove:
        removed = remove_session_sync(session, selector)
        if not removed:
            print(f"[colab-dev] No matching path '{selector}' on {session}.")
        for spec in removed:
            print(f"[colab-dev] Removed from {session}: {spec.format_short()}")

    cfg = load_session_config(session)
    if args.env:
        pairs = parse_env_pairs(args.env)
        cfg.env.update(pairs)
        save_session_config(session, cfg)
        print(f"[colab-dev] Saved env var(s) on {session}: {', '.join(sorted(pairs))}")

    if args.unset_env:
        removed_keys = [k for k in args.unset_env if cfg.env.pop(k, None) is not None]
        save_session_config(session, cfg)
        msg = (
            f"Unset env var(s) on {session}: {', '.join(removed_keys)}"
            if removed_keys
            else f"None of those env vars were set on {session}."
        )
        print(f"[colab-dev] {msg}")

    if args.idle is not None:
        idle_s = parse_duration_seconds(args.idle)
        cfg.idle = None if idle_s == 0 else args.idle
        save_session_config(session, cfg)
        if idle_s == 0:
            cancel_watchdog(session)
        elif check_control_master(session) or session_exists(session):
            configure_watchdog(session, idle_s)
        print(f"[colab-dev] Set auto-stop on {session}: {_format_duration(idle_s)}")
    return 0


def _cmd_ls(_args: argparse.Namespace) -> int:
    res = run_colab(["sessions"], capture=True, check=False)
    if res.returncode != 0 and is_unauthenticated_output(res.stdout, res.stderr):
        ensure_colab_auth(allow_interactive=True)
        res = run_colab(["sessions"], capture=True, check=False)
    print(res.stdout.rstrip() if res.stdout.strip() else "[colab-dev] No active runtimes.")
    if res.returncode != 0 and res.stderr:
        print(res.stderr.rstrip(), file=sys.stderr)

    for s in parse_session_names(res.stdout) if res.returncode == 0 else []:
        wd_pid, idle_s = get_watchdog_info(s)
        cfg = load_session_config(s)
        parts = [
            f"connection={'warm' if check_control_master(s) else 'cold'}",
            f"auto-stop={_format_duration(idle_s) if wd_pid else 'off'}",
        ]
        if cfg.syncs:
            parts.append(f"extra_paths={len(cfg.syncs)}")
        if cfg.env:
            parts.append(f"env={','.join(sorted(cfg.env))}")
        qinfo = list_remote_queue(s)
        if qinfo is not None and qinfo[0]:
            if qsum := format_queue_summary(qinfo[0], qinfo[1]):
                parts.append(qsum)
        print(f"  {s}: {' | '.join(parts)}")
        for spec in cfg.syncs:
            print(f"    + {spec.format_short()}")
        if qinfo is not None and qinfo[0]:
            for qline in format_queue_lines(qinfo[0], qinfo[1], include_running=False):
                print(f"    queue {qline}")

    usage = run_colab(["usage"], capture=True, check=False)
    if usage.returncode == 0 and usage.stdout.strip():
        print("\n" + usage.stdout.strip())
    return 0


def _cmd_queue(args: argparse.Namespace) -> int:
    session = parse_target(args.target).session_name
    action = args.action
    if action == "ls":
        if args.job_id is not None or args.value is not None:
            print("[colab-dev] Usage: `colab-dev queue <target> [ls]`", file=sys.stderr)
            return 2
    elif action in ("top", "bottom"):
        if args.job_id is None or args.value is not None:
            print(
                f"[colab-dev] Usage: `colab-dev queue <target> {action} <job_id>`", file=sys.stderr
            )
            return 2
    elif action == "priority":
        if args.job_id is None or args.value is None:
            print(
                "[colab-dev] Usage: `colab-dev queue <target> priority <job_id> <N>`",
                file=sys.stderr,
            )
            return 2

    ensure_ssh_config()
    if not check_control_master(session) and not session_exists(session):
        raise RuntimeError(f"Runtime '{session}' is not running.")

    if action == "ls":
        qinfo = list_remote_queue(session)
        if qinfo is None or not qinfo[0]:
            print(f"[colab-dev] Queue on {session} is empty.")
            return 0
        for line in format_queue_lines(qinfo[0], qinfo[1], include_running=True):
            print(line)
        return 0

    assert args.job_id is not None
    spec = action if action in ("top", "bottom") else str(args.value)
    res = reprioritize_remote_job(session, int(args.job_id), spec)
    if not res.get("updated"):
        status = res.get("status")
        if status == "running":
            print(
                f"[colab-dev] Job #{args.job_id} on {session} is already running.", file=sys.stderr
            )
        else:
            print(
                f"[colab-dev] Job #{args.job_id} not found in queue on {session}.", file=sys.stderr
            )
        return 1
    print(
        f"[colab-dev] Updated #{args.job_id} on {session} "
        f"(priority={res['priority']}, pos {res['position']})."
    )
    return 0


def _cmd_cancel(args: argparse.Namespace) -> int:
    if args.all and args.job_id is not None:
        print("[colab-dev] Cannot pass both a job ID and `--all`.", file=sys.stderr)
        return 2
    session = parse_target(args.target).session_name
    ensure_ssh_config()
    if not check_control_master(session) and not session_exists(session):
        raise RuntimeError(f"Runtime '{session}' is not running.")
    canceled = cancel_remote_jobs(session, job_id=args.job_id, all_jobs=args.all)
    if not canceled:
        target_desc = f"job #{args.job_id}" if args.job_id is not None else "active job(s)"
        print(f"[colab-dev] No matching {target_desc} on {session}.")
        return 1 if args.job_id is not None else 0
    for item in canceled:
        print(f"[colab-dev] Canceled #{item['id']} on {session} ({item.get('cmd') or 'job'})")
    return 0


def _cmd_stop(args: argparse.Namespace) -> int:
    if args.all:
        sessions = list_active_sessions()
        if not sessions:
            print("[colab-dev] No active runtimes to stop.")
            cleanup_all_watchdogs()
            cleanup_all_sockets()
            for s in list_configured_sessions():
                clear_session_config(s)
            return 0
    elif args.targets:
        sessions = [
            parse_target(raw).session_name if looks_like_target(raw) else raw
            for raw in args.targets
        ]
    else:
        print(
            "[colab-dev] Specify target(s) (e.g. `colab-dev stop t4`) or `--all`.", file=sys.stderr
        )
        return 2

    results = [_teardown_session(s) for s in sessions]
    return 0 if all(results) else 1


def _cmd_setup(args: argparse.Namespace) -> int:
    if not is_interactive_tty():
        print(
            "[colab-dev] `colab-dev setup` requires an interactive terminal. "
            "Run `colab-dev doctor` to check setup status.",
            file=sys.stderr,
        )
        return 1

    print("[1/4] Google Colab authentication")
    if args.reauth:
        interactive_login(reauth=True)
    elif ensure_colab_auth(allow_interactive=True):
        print("  [ok] Signed in to Google Colab")

    print("\n[2/4] SSH key (Ed25519)")
    key = _maybe_create_ssh_key(prefix="  ")
    if key is not None:
        print(f"  [ok] Using SSH key: {key}")
        ensure_ssh_config()
    else:
        print("  [skip] Skipping SSH key (needed before running remote commands).")

    print("\n[3/4] Coding agent skills (Antigravity / Claude Code / Codex)")
    detected = resolve_agents("auto")
    missing = [a for a in detected if not AGENT_SKILL_TARGETS[a].is_file()]
    if not missing:
        print(f"  [ok] Skill already installed for: {', '.join(detected)}")
    elif _prompt_yes_no(f"  Install colab-dev SKILL.md for {', '.join(missing)}?", default=True):
        for name, path in install_skills("auto"):
            print(f"  [ok] Installed {name} skill -> {path}")
    else:
        print("  [skip] Skipped agent skills (run `colab-dev skill install` later anytime).")

    print("\n[4/4] Optional ~/.ssh/config integration (raw `ssh colab-*` & IDE Remote-SSH)")
    has_include = USER_SSH_CONFIG.is_file() and SSH_INCLUDE_BEGIN in USER_SSH_CONFIG.read_text()
    if has_include:
        print(f"  [ok] Already enabled in {USER_SSH_CONFIG}")
    elif key is None:
        print("  [skip] Requires an SSH key first.")
    elif _prompt_yes_no(
        "  Add one managed Include line to ~/.ssh/config (removable via `ssh-config uninstall`)?",
        default=False,
    ):
        print(f"  [ok] Enabled in {install_user_ssh_include()}")
    else:
        print("  [skip] Left ~/.ssh/config untouched (`colab-dev` works without it).")

    print("\n[colab-dev] Setup complete! Try:\n  colab-dev t4 pytest tests/\n  colab-dev ls")
    return 0


def _cmd_login(args: argparse.Namespace) -> int:
    if args.reauth:
        interactive_login(reauth=True)
    elif ensure_colab_auth(allow_interactive=True):
        print("[colab-dev] Already signed in to Google Colab (use `--reauth` to switch).")
    if _maybe_create_ssh_key() is None and not is_interactive_tty():
        print(
            "[colab-dev] Note: generate an Ed25519 SSH key with: "
            "ssh-keygen -t ed25519 -N '' -f ~/.ssh/id_ed25519",
            file=sys.stderr,
        )
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    ok = True
    try:
        print(f"[ok] colab CLI: {find_colab_bin()}")
    except FileNotFoundError as e:
        print(f"[FAIL] {e}")
        ok = False

    if ok:
        who = run_colab(["whoami"], capture=True, check=False)
        if who.returncode == 0:
            email = next(
                (ln.strip() for ln in who.stdout.splitlines() if ln.startswith("Email:")),
                "authenticated",
            )
            has_scope = "auth/colaboratory" in who.stdout
            print(f"[{'ok' if has_scope else 'WARN'}] colab auth: {email}")
            if not has_scope:
                print("       Missing 'colaboratory' scope — run `colab-dev login --reauth`.")
                ok = False
        elif args.fix and is_interactive_tty():
            interactive_login(reauth=False)
            print("[ok] colab auth: signed in")
        else:
            print("[FAIL] colab auth: not signed in — run `colab-dev login`")
            ok = False

    ssh_bin = shutil.which("ssh")
    print(f"[{'ok' if ssh_bin else 'FAIL'}] ssh: {ssh_bin or 'not found'}")
    ok = ok and bool(ssh_bin)

    if key := find_ssh_identity():
        print(f"[ok] SSH key: {key}")
    elif args.fix:
        print(f"[ok] SSH key: created {generate_ed25519_key()}")
    else:
        print("[FAIL] No Ed25519/ECDSA SSH key in ~/.ssh/ (Colab rejects RSA).")
        print("       Fix: colab-dev doctor --fix")
        ok = False

    rsync_bin = shutil.which("rsync") or "missing (tar fallback)"
    print(f"[{'ok' if has_local_rsync() else 'warn'}] rsync: {rsync_bin}")
    for agent, path in AGENT_SKILL_TARGETS.items():
        print(
            f"[info] {agent} skill: {'installed' if path.is_file() else 'not installed'} ({path})"
        )
    return 0 if ok else 1


def _cmd_ssh_config(args: argparse.Namespace) -> int:
    if args.action == "path":
        print(ensure_ssh_config())
    elif args.action == "install":
        user_cfg = install_user_ssh_include()
        print(f"[colab-dev] Added managed Include to {user_cfg} -> {MANAGED_SSH_CONFIG}")
    elif args.action == "uninstall":
        msg = (
            "Removed managed Include from ~/.ssh/config."
            if uninstall_user_ssh_include()
            else "No managed Include found."
        )
        print(f"[colab-dev] {msg}")
    return 0


def _cmd_skill(args: argparse.Namespace) -> int:
    if args.action == "print":
        sys.stdout.write(read_bundled_skill())
    elif args.action == "install":
        for name, path in install_skills(args.agent):
            print(f"[colab-dev] Installed {name} skill -> {path}")
    elif args.action == "uninstall":
        removed = uninstall_skills(args.agent)
        if not removed:
            print("[colab-dev] No installed colab-dev skills found.")
        for name, path in removed:
            print(f"[colab-dev] Removed {name} skill <- {path}")
    return 0


def _detect_update_command() -> tuple[list[str] | None, str]:
    """Return `(upgrade_argv, label)` for the current `colab-dev` installation."""
    try:
        dist = metadata.distribution("colab-dev")
        direct_raw = dist.read_text("direct_url.json")
        if direct_raw:
            direct = json.loads(direct_raw)
            if isinstance(direct, dict) and direct.get("dir_info", {}).get("editable"):
                return None, "editable"
    except (metadata.PackageNotFoundError, ValueError, OSError):
        pass

    prefix_parts = Path(sys.prefix).parts
    if "uv" in prefix_parts and "tools" in prefix_parts:
        uv_idx = prefix_parts.index("uv")
        if uv_idx + 1 < len(prefix_parts) and prefix_parts[uv_idx + 1] == "tools":
            if uv_bin := shutil.which("uv"):
                return [uv_bin, "tool", "upgrade", "colab-dev"], "uv tool"
            return None, "uv tool (`uv` not found on PATH)"

    if "pipx" in prefix_parts and "venvs" in prefix_parts:
        pipx_idx = prefix_parts.index("pipx")
        if pipx_idx + 1 < len(prefix_parts) and prefix_parts[pipx_idx + 1] == "venvs":
            if pipx_bin := shutil.which("pipx"):
                return [pipx_bin, "upgrade", "colab-dev"], "pipx"
            return None, "pipx (`pipx` not found on PATH)"

    if importlib.util.find_spec("pip") is not None:
        return [sys.executable, "-m", "pip", "install", "--upgrade", "colab-dev"], "pip"

    if uv_bin := shutil.which("uv"):
        return [uv_bin, "pip", "install", "--python", sys.executable, "--upgrade", "colab-dev"], (
            "uv pip"
        )
    return None, "unknown"


def _cmd_update(_args: argparse.Namespace) -> int:
    cmd, label = _detect_update_command()
    if cmd is None:
        if label == "editable":
            print(
                f"[colab-dev] Editable/source install detected ({__version__}); "
                "update via `git pull` instead.",
                file=sys.stderr,
            )
            return 0
        raise RuntimeError(
            f"Cannot auto-update this install ({label}). "
            "Run `uv tool upgrade colab-dev` or `pip install -U colab-dev`."
        )

    print(f"[colab-dev] Current version: {__version__} (via {label})")
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        return res.returncode

    ver = subprocess.run(
        [
            sys.executable,
            "-c",
            "from importlib.metadata import version; print(version('colab-dev'))",
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    after = ver.stdout.strip() if ver.returncode == 0 and ver.stdout.strip() else "unknown"
    if after == __version__:
        print(f"[colab-dev] Already up to date ({after}).")
    else:
        print(f"[colab-dev] Updated: {__version__} -> {after}")
    if any(p.is_file() for p in AGENT_SKILL_TARGETS.values()):
        print("[colab-dev] Tip: run `colab-dev skill install` to refresh installed agent skills.")
    return 0


def _cmd_clean(args: argparse.Namespace) -> int:
    wd = cleanup_all_watchdogs()
    socks = cleanup_all_sockets()
    ssh_changed = uninstall_user_ssh_include()
    removed_skills = uninstall_skills("all") if args.all else []
    remove_managed_ssh_config()
    if CONFIG_DIR.is_dir():
        shutil.rmtree(CONFIG_DIR, ignore_errors=True)
    print(
        f"[colab-dev] Cleaned local state ({wd} timer(s), {socks} connection(s), "
        f"ssh_config={'removed' if ssh_changed else 'untouched'}, "
        f"{len(removed_skills)} agent skill(s))."
    )
    if not args.all:
        print("[colab-dev] Tip: pass `--all` to also uninstall agent skills before uninstalling.")
    return 0


def _add_runtime_flags(p: argparse.ArgumentParser, *, include_exec_flags: bool = True) -> None:
    p.add_argument(
        "target", help="Runtime target: cpu, t4, l4, g4, a100, h100, v5e1, v6e1 (+ :label)"
    )
    p.add_argument("--std-mem", action="store_true", help="Use standard RAM instead of high-RAM")
    p.add_argument("--fresh", action="store_true", help="Recreate the runtime from scratch")
    p.add_argument(
        "--add",
        action="append",
        default=[],
        metavar="LOCAL[:REMOTE]",
        help="Also sync an extra path (repeatable)",
    )
    p.add_argument("--no-sync", action="store_true", help="Skip syncing local files")
    p.add_argument("--no-env", action="store_true", help="Skip automatic Python env sync")
    p.add_argument(
        "--reinstall", action="store_true", help="Force re-running Python dependency sync"
    )
    p.add_argument(
        "--uv-args", default=None, help="Override flags passed to `uv sync` (default: '--dev')"
    )
    p.add_argument(
        "--idle", default=None, help="Auto-stop after idle duration (e.g. 30m, 2h, 0 to disable)"
    )
    p.add_argument(
        "--wait",
        default="10m",
        help="Max time to retry provisioning on 503/busy (default: 10m, 0 to fail fast)",
    )
    p.add_argument(
        "--no-queue",
        action="store_true",
        help="Bypass the runtime FIFO queue and run immediately",
    )
    p.add_argument(
        "--queue-wait",
        default=None,
        help="Max time to wait in the runtime queue (e.g. 5m, 0 to fail fast)",
    )
    p.add_argument(
        "--priority",
        type=int,
        default=0,
        help="Queue priority (higher runs sooner; default: 0)",
    )
    if include_exec_flags:
        p.add_argument(
            "--raw", action="store_true", help="Do not prepend remote `.venv/bin` to PATH"
        )
        p.add_argument(
            "--timeout", default=None, help="Hard wall-clock limit for this command (e.g. 5m)"
        )
        p.add_argument(
            "--env",
            action="append",
            default=[],
            metavar="KEY=VALUE",
            help="Set remote env var (repeatable)",
        )
        p.add_argument(
            "--pull",
            action="append",
            default=[],
            metavar="REMOTE_PATH",
            help="Copy remote path back after finishing",
        )
        p.add_argument("command", nargs="*", help="Command to execute on the Colab runtime")


def build_parser() -> argparse.ArgumentParser:
    types_str = ", ".join(sorted(ALL_RUNTIME_TYPES))
    epilog = (
        "Examples:\n"
        "  colab-dev t4 pytest tests/                     Run tests on T4 (syncs repo & venv)\n"
        "  colab-dev a100 --timeout 10m --idle 30m python train.py\n"
        "                                                 Tool flags go BEFORE the command\n"
        "  colab-dev t4:2 python eval.py                  Use a second independent T4\n"
        "  colab-dev config t4 --add ../sibling-repo      Persist an extra repo on t4\n"
        "  colab-dev config t4 --idle 45m --env K=V       Persist auto-stop & env vars on t4\n"
        "  colab-dev pull t4 outputs/report.json          Copy a remote file back locally\n"
        "  colab-dev ls                                   View runtimes, queue & balance\n"
        "  colab-dev queue t4 [top|bottom|priority ...]   Inspect or reprioritize queue\n"
        "  colab-dev cancel t4 [JOB_ID]                   Cancel running/queued job\n"
        "  colab-dev stop t4                              Stop runtime & clear session config\n"
        "\n"
        "Notes:\n"
        f"  Targets: {types_str} (add :label for parallel instances, e.g. t4:2, a100:bench).\n"
        "  Sync is one-way (local -> /content/work/<repo>); use `pull` or `--pull` to fetch."
    )
    parser = argparse.ArgumentParser(
        prog="colab-dev",
        description=(
            "Run commands on Google Colab runtimes as if they were local.\n"
            "Shorthand: `colab-dev <target> [options] <command...>`"
        ),
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-V", "--version", action="version", version=f"colab-dev {__version__}")
    parser.add_argument("-C", "--cwd", default=None, help="Run as if started in this directory")

    sub = parser.add_subparsers(dest="subcommand")

    for name, help_text, fn, exec_flags in (
        ("run", "Sync workspace and run a command (or omit `run`)", _cmd_run, True),
        ("shell", "Open an interactive shell in the remote workspace", _cmd_shell, False),
        ("push", "Sync workspace, extra paths, and Python env now", _cmd_push, False),
    ):
        p = sub.add_parser(name, help=help_text)
        _add_runtime_flags(p, include_exec_flags=exec_flags)
        p.set_defaults(func=fn)

    p_pull = sub.add_parser("pull", help="Copy remote file(s) or folder(s) back locally")
    p_pull.add_argument("target", help="Running runtime target (e.g. t4, a100:2)")
    p_pull.add_argument("remote_paths", nargs="+", help="Remote path(s) (relative to repo or /abs)")
    p_pull.add_argument("-o", "--dest", default=None, help="Local destination file or directory")
    p_pull.set_defaults(func=_cmd_pull)

    p_cfg = sub.add_parser("config", help="View or persist session settings (--add, --env, --idle)")
    p_cfg.add_argument("target", nargs="?", default=None, help="Target runtime (omit to list all)")
    p_cfg.add_argument(
        "--add",
        action="append",
        default=[],
        metavar="LOCAL[:REMOTE]",
        help="Persist extra local path",
    )
    p_cfg.add_argument(
        "--remove",
        action="append",
        default=[],
        metavar="PATH_OR_NAME",
        help="Remove persisted path",
    )
    p_cfg.add_argument(
        "--env", action="append", default=[], metavar="KEY=VALUE", help="Persist env var"
    )
    p_cfg.add_argument(
        "--unset-env", action="append", default=[], metavar="KEY", help="Remove persisted env var"
    )
    p_cfg.add_argument(
        "--idle", default=None, help="Persist idle auto-stop timer (e.g. 30m, 0 to disable)"
    )
    p_cfg.add_argument(
        "--clear", action="store_true", help="Clear all persisted settings for this session"
    )
    p_cfg.set_defaults(func=_cmd_config)

    sub.add_parser("ls", help="Show active runtimes, settings, and compute balance").set_defaults(
        func=_cmd_ls
    )

    p_queue = sub.add_parser("queue", help="Inspect or reprioritize queued jobs on a runtime")
    p_queue.add_argument("target", help="Running runtime target (e.g. t4, a100:2)")
    p_queue.add_argument(
        "action",
        nargs="?",
        default="ls",
        choices=["ls", "top", "bottom", "priority"],
        help="Action: ls (default), top <id>, bottom <id>, or priority <id> <N>",
    )
    p_queue.add_argument("job_id", nargs="?", type=int, default=None, help="Queued job ID")
    p_queue.add_argument(
        "value", nargs="?", type=int, default=None, help="Priority integer (for `priority`)"
    )
    p_queue.set_defaults(func=_cmd_queue)

    p_cancel = sub.add_parser("cancel", help="Cancel a queued or running job on a runtime")
    p_cancel.add_argument("target", help="Running runtime target (e.g. t4, a100:2)")
    p_cancel.add_argument(
        "job_id",
        nargs="?",
        type=int,
        default=None,
        help="Job ID to cancel (default: currently running job)",
    )
    p_cancel.add_argument(
        "--all", action="store_true", help="Cancel all running and queued jobs on this runtime"
    )
    p_cancel.set_defaults(func=_cmd_cancel)

    p_stop = sub.add_parser("stop", help="Stop Colab runtime(s) and clear session settings")
    p_stop.add_argument("targets", nargs="*", help="Target(s) to stop (e.g. t4, a100:2)")
    p_stop.add_argument("--all", action="store_true", help="Stop all active Colab runtimes")
    p_stop.set_defaults(func=_cmd_stop)

    for name, help_text, fn in (
        ("setup", "Guided first-time setup (login, SSH key, agent skills)", _cmd_setup),
        ("login", "Sign in to Google Colab (and create SSH key if needed)", _cmd_login),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument(
            "--reauth", action="store_true", help="Clear cached credentials and sign in again"
        )
        p.set_defaults(func=fn)

    p_doc = sub.add_parser("doctor", help="Verify Colab auth, SSH key, rsync, and skills")
    p_doc.add_argument(
        "--fix", action="store_true", help="Interactively sign in and create SSH key if missing"
    )
    p_doc.set_defaults(func=_cmd_doctor)

    p_skill = sub.add_parser(
        "skill", help="Install or print SKILL.md for Antigravity, Claude Code, Codex"
    )
    p_skill.add_argument(
        "action", nargs="?", default="print", choices=["print", "install", "uninstall"]
    )
    p_skill.add_argument(
        "--agent", default="auto", help="auto, all, agy, claude, codex (default: auto)"
    )
    p_skill.set_defaults(func=_cmd_skill)

    p_ssh = sub.add_parser(
        "ssh-config", help="(Optional) Enable raw `ssh colab-*` and IDE Remote-SSH"
    )
    p_ssh.add_argument("action", choices=["install", "uninstall", "path"])
    p_ssh.set_defaults(func=_cmd_ssh_config)

    sub.add_parser("update", help="Upgrade colab-dev to the latest release").set_defaults(
        func=_cmd_update
    )

    p_clean = sub.add_parser("clean", help="Remove local colab-dev config and hooks")
    p_clean.add_argument("--all", action="store_true", help="Also remove installed agent skills")
    p_clean.set_defaults(func=_cmd_clean)
    return parser


def _first_subcommand_index(argv: list[str]) -> int:
    idx = 0
    while idx < len(argv):
        if argv[idx] in ("-C", "--cwd") and idx + 1 < len(argv):
            idx += 2
        elif argv[idx].startswith("--cwd="):
            idx += 1
        else:
            break
    return idx


def _rewrite_shorthand_argv(argv: list[str]) -> list[str]:
    """Allow `colab-dev [-C DIR] t4 pytest ...` as shorthand for `run`."""
    idx = _first_subcommand_index(argv)
    if idx < len(argv) and argv[idx] not in SUBCOMMANDS and not argv[idx].startswith("-"):
        if looks_like_target(argv[idx]):
            return [*argv[:idx], "run", *argv[idx:]]
    return argv


def _insert_command_separator(argv: list[str]) -> list[str]:
    """Insert `--` before the remote command so remote flags (e.g. `pytest -k x`) pass verbatim."""
    out = [argv[0]]
    i = 1
    seen_target = False
    while i < len(argv):
        tok = argv[i]
        if tok == "--":
            return [*out, *argv[i:]]
        if (
            tok in ("-h", "--help")
            or tok in _RUN_BOOL_FLAGS
            or any(tok.startswith(f + "=") for f in _RUN_VALUE_FLAGS)
        ):
            out.append(tok)
            i += 1
        elif tok in _RUN_VALUE_FLAGS and i + 1 < len(argv):
            out.extend([tok, argv[i + 1]])
            i += 2
        elif not seen_target:
            out.append(tok)
            seen_target = True
            i += 1
        else:
            return [*out, "--", *argv[i:]]
    return out


def main(argv: list[str] | None = None) -> None:
    raw = list(sys.argv[1:] if argv is None else argv)
    rewritten = _rewrite_shorthand_argv(raw)
    parser = build_parser()
    if not rewritten:
        parser.print_help()
        if not MANAGED_SSH_CONFIG.is_file() or find_ssh_identity() is None:
            print(
                "\nFirst time? Run `colab-dev setup` (or jump straight into `colab-dev t4 <cmd>`)."
            )
        raise SystemExit(0)

    sub_idx = _first_subcommand_index(rewritten)
    if sub_idx < len(rewritten) and rewritten[sub_idx] == "run":
        rewritten = [*rewritten[:sub_idx], *_insert_command_separator(rewritten[sub_idx:])]

    args = parser.parse_args(rewritten)
    if getattr(args, "cwd", None):
        os.chdir(Path(args.cwd).expanduser())
    if not hasattr(args, "func"):
        parser.print_help()
        raise SystemExit(2)

    try:
        code = args.func(args)
    except KeyboardInterrupt:
        code = 130
    except JobCanceledError as exc:
        print(f"[colab-dev] {exc}", file=sys.stderr)
        code = 130
    except Exception as exc:
        print(f"[colab-dev] Error: {exc}", file=sys.stderr)
        code = 1
    raise SystemExit(code)


if __name__ == "__main__":
    main()
