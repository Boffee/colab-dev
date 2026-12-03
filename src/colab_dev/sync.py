"""Git-aware fast workspace syncing and hash-stamped remote Python environment setup."""

from __future__ import annotations

import hashlib
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from colab_dev.config import SyncSpec
from colab_dev.ssh import (
    has_local_rsync,
    rsync_transport_command,
    run_remote,
    ssh_base_args,
)
from colab_dev.targets import STATE_DIR, ensure_dirs, read_json, write_json

REMOTE_WORK_ROOT = "/content/work"
REMOTE_CACHE_ROOT = "/content/.cache"
ENV_STAMP_FILE = ".colab-dev-env.sha256"

DEFAULT_EXCLUDES = (
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    ".tox",
    "node_modules",
    ".DS_Store",
)


@dataclass(frozen=True)
class WorkspaceInfo:
    """Local project root + corresponding remote path on Colab."""

    local_root: Path
    rel_cwd: Path
    is_git: bool

    @property
    def name(self) -> str:
        clean = "".join(c if c.isalnum() or c in "._-" else "_" for c in self.local_root.name)
        return clean or "workspace"

    @property
    def remote_root(self) -> str:
        return f"{REMOTE_WORK_ROOT}/{self.name}"

    @property
    def remote_cwd(self) -> str:
        if self.rel_cwd == Path("."):
            return self.remote_root
        return f"{self.remote_root}/{self.rel_cwd.as_posix()}"


def _git_toplevel(path: Path) -> Path | None:
    res = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=path,
        text=True,
        capture_output=True,
        check=False,
    )
    if res.returncode == 0 and res.stdout.strip():
        return Path(res.stdout.strip()).resolve()
    return None


def detect_workspace(cwd: Path | None = None) -> WorkspaceInfo:
    """Detect Git repository root (or fall back to cwd) and relative subdir."""
    current = (cwd or Path.cwd()).resolve()
    if (root := _git_toplevel(current)) is not None:
        try:
            rel = current.relative_to(root)
        except ValueError:
            rel = Path(".")
        return WorkspaceInfo(local_root=root, rel_cwd=rel, is_git=True)
    return WorkspaceInfo(local_root=current, rel_cwd=Path("."), is_git=False)


def list_git_sync_files(root: Path) -> list[str]:
    """Return sorted relative paths of tracked + untracked non-ignored files in a Git repo."""
    res = subprocess.run(
        ["git", "ls-files", "-co", "--exclude-standard", "-z"],
        cwd=root,
        capture_output=True,
        check=True,
    )
    raw = res.stdout.decode("utf-8", errors="surrogateescape")
    files = [
        entry
        for entry in raw.split("\0")
        if entry and ((root / entry).is_file() or (root / entry).is_symlink())
    ]
    return sorted(set(files))


def compute_env_spec(root: Path) -> tuple[str | None, str | None]:
    """Detect project dependency manager and return (mode, sha256_hex) or (None, None)."""
    pyproject = root / "pyproject.toml"
    if pyproject.is_file():
        h = hashlib.sha256(b"uv_project\0")
        for f in (pyproject, root / "uv.lock"):
            if f.is_file():
                h.update(f.name.encode("utf-8") + b"\0" + f.read_bytes())
        return ("uv_project", h.hexdigest())

    for name in ("requirements-colab.txt", "requirements.txt"):
        req = root / name
        if req.is_file():
            h = hashlib.sha256(b"requirements\0" + name.encode("utf-8") + b"\0" + req.read_bytes())
            return (f"requirements:{name}", h.hexdigest())
    return (None, None)


def _state_file(prefix: str, session_name: str, key_id: str) -> Path:
    ensure_dirs()
    digest = hashlib.sha256(f"{session_name}:{key_id}".encode()).hexdigest()[:16]
    return STATE_DIR / f"{prefix}-{digest}.json"


def invalidate_session_cache(session_name: str) -> None:
    """Clear cached remote-ready/env-stamp state for `session_name` across all repos."""
    if not STATE_DIR.is_dir():
        return
    for p in STATE_DIR.glob("session-cache-*.json"):
        data = read_json(p, {})
        if isinstance(data, dict) and data.get("session") == session_name:
            p.unlink(missing_ok=True)


def _ensure_remote_dir(
    session_name: str,
    cache_id: str,
    remote_dir: str,
    *,
    reuse_mux: bool,
    with_caches: bool = False,
) -> bool:
    """Create remote dir(s) once per live session; return True if remote has rsync."""
    cpath = _state_file("session-cache", session_name, cache_id)
    cache: dict[str, Any] = read_json(cpath, {}) if reuse_mux else {}
    if reuse_mux and cache.get("remote_base_ready"):
        return bool(cache.get("remote_has_rsync"))

    dirs = [shlex.quote(remote_dir)]
    if with_caches:
        dirs.extend(f"{REMOTE_CACHE_ROOT}/{sub}" for sub in ("uv", "triton", "torch/inductor"))
    install_rsync = (
        "(command -v rsync >/dev/null 2>&1 && echo HAS_RSYNC || "
        "((apt-get -qq update >/dev/null 2>&1 && apt-get -qq install -y rsync >/dev/null 2>&1 "
        "&& echo HAS_RSYNC) || echo NO_RSYNC))"
        if with_caches
        else "(command -v rsync >/dev/null 2>&1 && echo HAS_RSYNC || echo NO_RSYNC)"
    )
    res = run_remote(session_name, f"mkdir -p {' '.join(dirs)} && {install_rsync}", capture=True)
    if res.returncode != 0:
        detail = (res.stderr or res.stdout or "").strip()
        raise RuntimeError(f"Failed to prepare {remote_dir} on {session_name}: {detail}")

    has_rsync = "HAS_RSYNC" in res.stdout
    cache.update(
        {"session": session_name, "remote_base_ready": True, "remote_has_rsync": has_rsync}
    )
    write_json(cpath, cache)
    return has_rsync


def _run_rsync(
    session_name: str,
    src: str,
    dst: str,
    *,
    extra_args: list[str] | None = None,
    stdin_text: str | None = None,
) -> None:
    cmd = [
        "rsync",
        "-az",
        *(extra_args or []),
        "-e",
        rsync_transport_command(session_name),
        src,
        dst,
    ]
    res = subprocess.run(cmd, input=stdin_text, text=True, capture_output=True, check=False)
    if res.returncode != 0:
        detail = (res.stderr or res.stdout or "").strip()
        raise RuntimeError(f"rsync to {session_name} failed (exit {res.returncode}): {detail}")


def _run_tar_sync(
    session_name: str,
    local_root: Path,
    remote_root: str,
    *,
    files: list[str] | None = None,
) -> None:
    tar_args = (
        ["tar", "-cf", "-", "-T", "-"]
        if files is not None
        else ["tar", "-cf", "-", *(f"--exclude={p}" for p in DEFAULT_EXCLUDES), "."]
    )
    tar_proc = subprocess.Popen(
        tar_args,
        cwd=local_root,
        stdin=subprocess.PIPE if files is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env={**os.environ, "COPYFILE_DISABLE": "1"},
    )
    ssh_proc = subprocess.Popen(
        [
            *ssh_base_args(session_name),
            "-T",
            session_name,
            f"tar -xf - -C {shlex.quote(remote_root)}",
        ],
        stdin=tar_proc.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert tar_proc.stdout is not None
    tar_proc.stdout.close()
    if files is not None:
        assert tar_proc.stdin is not None
        tar_proc.stdin.write(("\n".join(files) + "\n").encode("utf-8"))
        tar_proc.stdin.close()
    _, ssh_err = ssh_proc.communicate()
    _, tar_err = tar_proc.communicate()
    if tar_proc.returncode != 0 or ssh_proc.returncode != 0:
        err = (tar_err + ssh_err).decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"tar sync to {session_name} failed: {err}")


def _sync_directory(
    session_name: str,
    local_root: Path,
    remote_root: str,
    *,
    is_git: bool,
    manifest_id: str,
    use_rsync: bool,
) -> None:
    if not is_git:
        if use_rsync:
            excludes = [f"--exclude={pat}" for pat in DEFAULT_EXCLUDES]
            _run_rsync(
                session_name,
                f"{local_root}/",
                f"{session_name}:{remote_root}/",
                extra_args=excludes,
            )
        else:
            _run_tar_sync(session_name, local_root, remote_root)
        return

    files = list_git_sync_files(local_root)
    if files:
        if use_rsync and not any("\n" in f for f in files):
            _run_rsync(
                session_name,
                f"{local_root}/",
                f"{session_name}:{remote_root}/",
                extra_args=["--files-from=-"],
                stdin_text="\n".join(files) + "\n",
            )
        else:
            _run_tar_sync(session_name, local_root, remote_root, files=files)

    mpath = _state_file("manifest", session_name, manifest_id)
    prev = read_json(mpath, [])
    prev_set = set(prev) if isinstance(prev, list) else set()
    removed = sorted(prev_set - set(files))
    if removed:
        quoted = " ".join(shlex.quote(f) for f in removed)
        run_remote(
            session_name, f"cd {shlex.quote(remote_root)} && rm -f -- {quoted}", capture=True
        )
    write_json(mpath, files)


def sync_workspace(session_name: str, ws: WorkspaceInfo, *, reuse_mux: bool = False) -> None:
    """Delta-sync local workspace files to `/content/work/<repo>` on `session_name`."""
    remote_has_rsync = _ensure_remote_dir(
        session_name, ws.name, ws.remote_root, reuse_mux=reuse_mux, with_caches=True
    )
    _sync_directory(
        session_name,
        ws.local_root,
        ws.remote_root,
        is_git=ws.is_git,
        manifest_id=ws.name,
        use_rsync=has_local_rsync() and remote_has_rsync,
    )


def sync_extra(session_name: str, spec: SyncSpec, *, reuse_mux: bool = False) -> None:
    """Delta-sync an extra local directory (Git-aware if a repo) or single file to Colab."""
    if not spec.local_path.exists():
        raise FileNotFoundError(
            f"Attached path no longer exists: {spec.local_path} "
            f"(remove it with `colab-dev config {session_name} --remove {spec.local_path.name}`)."
        )

    cache_id = f"extra:{spec.remote_path}"
    remote_dir = (
        str(Path(spec.remote_path).parent) if spec.local_path.is_file() else spec.remote_path
    )
    remote_has_rsync = _ensure_remote_dir(session_name, cache_id, remote_dir, reuse_mux=reuse_mux)
    use_rsync = has_local_rsync() and remote_has_rsync

    if spec.local_path.is_file():
        if use_rsync:
            _run_rsync(session_name, str(spec.local_path), f"{session_name}:{spec.remote_path}")
        else:
            res = subprocess.run(
                [
                    "scp",
                    *ssh_base_args(session_name)[1:],
                    str(spec.local_path),
                    f"{session_name}:{spec.remote_path}",
                ],
                text=True,
                capture_output=True,
                check=False,
            )
            if res.returncode != 0:
                detail = (res.stderr or res.stdout or "").strip()
                raise RuntimeError(
                    f"scp file {spec.local_path} -> {spec.remote_path} failed: {detail}"
                )
        return

    _sync_directory(
        session_name,
        spec.local_path,
        spec.remote_path,
        is_git=_git_toplevel(spec.local_path) == spec.local_path.resolve(),
        manifest_id=cache_id,
        use_rsync=use_rsync,
    )


def ensure_remote_env(
    session_name: str,
    ws: WorkspaceInfo,
    *,
    force: bool = False,
    reuse_mux: bool = False,
    uv_sync_extra_args: list[str] | None = None,
) -> None:
    """Sync the remote `.venv` only if `pyproject.toml`/`uv.lock`/`requirements.txt` changed."""
    mode, stamp = compute_env_spec(ws.local_root)
    if mode is None or stamp is None:
        return

    cpath = _state_file("session-cache", session_name, ws.name)
    cache: dict[str, Any] = read_json(cpath, {}) if reuse_mux else {}
    if not force and reuse_mux and cache.get("env_stamp") == stamp:
        return

    stamp_path = f"{ws.remote_root}/{ENV_STAMP_FILE}"
    if not force:
        check_cmd = (
            f"test -x {shlex.quote(ws.remote_root + '/.venv/bin/python')} && "
            f"test -f {shlex.quote(stamp_path)} && "
            f'test "$(cat {shlex.quote(stamp_path)})" = {shlex.quote(stamp)}'
        )
        if run_remote(session_name, check_cmd, capture=True).returncode == 0:
            cache.update({"session": session_name, "env_stamp": stamp})
            write_json(cpath, cache)
            return

    print(f"[colab-dev] Syncing Python environment on {session_name} ({mode})...", file=sys.stderr)
    env_prefix = f"UV_CACHE_DIR={REMOTE_CACHE_ROOT}/uv"
    if mode == "uv_project":
        extra = shlex.join(uv_sync_extra_args) if uv_sync_extra_args else "--dev"
        body = f"{env_prefix} uv sync {extra}"
    else:
        req_file = mode.split(":", 1)[1]
        body = (
            f"(test -x .venv/bin/python || {env_prefix} uv venv .venv) && "
            f"{env_prefix} uv pip install --python .venv/bin/python -r {shlex.quote(req_file)}"
        )

    install_cmd = (
        f"cd {shlex.quote(ws.remote_root)} && {body} && "
        f"printf '%s' {shlex.quote(stamp)} > {shlex.quote(stamp_path)}"
    )
    res = run_remote(session_name, install_cmd, capture=False)
    if res.returncode != 0:
        raise RuntimeError(
            f"Remote environment sync failed on {session_name} (exit {res.returncode})."
        )
    cache.update({"session": session_name, "env_stamp": stamp})
    write_json(cpath, cache)


def build_remote_exec_command(
    ws: WorkspaceInfo,
    argv: list[str],
    *,
    env_vars: dict[str, str] | None = None,
    use_venv: bool = True,
    timeout_seconds: int | None = None,
) -> str:
    """Build remote shell command with local-SSD caches, `.venv` on PATH, and optional timeout."""
    exports = [
        f"export UV_CACHE_DIR={shlex.quote(REMOTE_CACHE_ROOT + '/uv')}",
        f"export TRITON_CACHE_DIR={shlex.quote(REMOTE_CACHE_ROOT + '/triton')}",
        f"export TORCHINDUCTOR_CACHE_DIR={shlex.quote(REMOTE_CACHE_ROOT + '/torch/inductor')}",
    ]
    if use_venv:
        venv_dir = f"{ws.remote_root}/.venv"
        exports.append(
            f"if [ -d {shlex.quote(venv_dir + '/bin')} ]; then "
            f"export VIRTUAL_ENV={shlex.quote(venv_dir)}; "
            f'export PATH={shlex.quote(venv_dir + "/bin")}:"$PATH"; fi'
        )
    exports.extend(f"export {k}={shlex.quote(v)}" for k, v in (env_vars or {}).items())

    body = shlex.join(argv)
    if timeout_seconds and timeout_seconds > 0:
        body = f"timeout --foreground --kill-after=10s {timeout_seconds}s {body}"
    return f"cd {shlex.quote(ws.remote_cwd)} && {'; '.join(exports)} && exec {body}"
