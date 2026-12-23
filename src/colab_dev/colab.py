"""Wrappers around the `google-colab-cli` (`colab`) binary and interactive auth handling."""

from __future__ import annotations

import contextlib
import io
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from colab_dev.targets import SINGLE_SHAPE_TYPES, Target

DEFAULT_PROVISION_WAIT_SECONDS = 600
_RETRY_DELAY_SECONDS = 3

_SESSION_LINE_RE = re.compile(r"^\[([^\]]+)\]\s+(\S+)")
_TRANSIENT_ERR_RE = re.compile(
    r"\bHTTP (502|503|504)\b|Service Unavailable|Bad Gateway|Gateway Timeout",
    re.IGNORECASE,
)
_UNAUTH_MARKERS = (
    "To authorize colab-cli",
    "Enter the authorization code",
    "No valid default credentials found",
    "EOFError",
)


def find_colab_bin() -> str:
    """Locate the `colab` CLI binary, preferring PATH then the active Python environment."""
    if found := shutil.which("colab"):
        return found
    sibling = Path(sys.executable).parent / "colab"
    if sibling.is_file():
        return str(sibling)
    raise FileNotFoundError(
        "Could not find `colab` CLI on PATH. Install it with: uv tool install google-colab-cli"
    )


def is_unauthenticated_output(stdout: str, stderr: str) -> bool:
    """Return True if captured `colab` output indicates a missing/uninitialized login."""
    combined = f"{stdout}\n{stderr}"
    return any(marker in combined for marker in _UNAUTH_MARKERS)


def is_interactive_tty() -> bool:
    """Return True if both stdin and stderr are attached to a live interactive terminal."""
    return bool(sys.stdin.isatty() and sys.stderr.isatty())


def run_colab(
    args: list[str],
    *,
    capture: bool = False,
    check: bool = True,
    non_interactive: bool | None = None,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a `colab` CLI subcommand.

    Captured calls default to `stdin=DEVNULL` so an unauthenticated `colab` OAuth prompt
    fails immediately instead of hanging invisibly behind captured output.
    """
    cmd = [find_colab_bin(), *args]
    detach_stdin = capture if non_interactive is None else non_interactive
    proc_env = {**os.environ, **env} if env is not None else None
    return subprocess.run(
        cmd,
        text=True,
        stdin=subprocess.DEVNULL if detach_stdin else None,
        capture_output=capture,
        check=check,
        env=proc_env,
    )


def clear_cached_colab_token() -> None:
    """Best-effort clear of cached `google-colab-cli` OAuth token (macOS Keychain / legacy file)."""
    legacy = Path("~/.config/colab-cli/token.json").expanduser()
    try:
        legacy.unlink(missing_ok=True)
    except OSError:
        pass
    if sys.platform == "darwin" and shutil.which("security"):
        subprocess.run(
            ["security", "delete-generic-password", "-s", "google-colab-cli", "-a", "oauth_token"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )


def interactive_login(*, reauth: bool = False) -> None:
    """Guide the user through `google-colab-cli` OAuth login in an interactive terminal."""
    if not is_interactive_tty():
        raise RuntimeError(
            "Not signed in to Google Colab (non-interactive shell). "
            "Run `colab-dev login` in your terminal and check 'Select all' on Google's "
            "permission screen."
        )

    if reauth:
        clear_cached_colab_token()

    print(
        "[colab-dev] Google Colab sign-in required.\n"
        "[colab-dev] Tip: open the URL below (use Incognito if signed into multiple Google "
        "accounts) and check 'Select all' on Google's permission screen before clicking Continue.",
        file=sys.stderr,
    )
    res = run_colab(["whoami"], capture=False, check=False, non_interactive=False)
    if res.returncode != 0:
        raise RuntimeError(
            "Google Colab sign-in failed. Make sure you checked 'Select all' on Google's "
            "permission screen, then retry `colab-dev login`."
        )


def ensure_colab_auth(*, allow_interactive: bool = True) -> bool:
    """Verify valid Colab credentials; trigger interactive login in a TTY if unauthenticated.

    Returns True if already authenticated, or False if interactive login just completed.
    """
    res = run_colab(["whoami"], capture=True, check=False)
    if res.returncode == 0:
        if "auth/colaboratory" not in res.stdout:
            raise RuntimeError(
                "Your cached Google token is missing the 'colaboratory' scope. "
                "Run `colab-dev login --reauth` and check 'Select all' on Google's consent screen."
            )
        return True

    if is_unauthenticated_output(res.stdout, res.stderr):
        if allow_interactive and is_interactive_tty():
            interactive_login()
            return False
        raise RuntimeError(
            "Not signed in to Google Colab. Run `colab-dev login` in your terminal "
            "(and check 'Select all' on Google's permission screen)."
        )

    detail = (res.stderr or res.stdout or "").strip()
    raise RuntimeError(f"Colab authentication check failed (exit {res.returncode}): {detail}")


def _parse_session_entries(stdout: str) -> tuple[list[str], bool]:
    """Return (named_sessions, has_untracked) parsed from `colab sessions` output."""
    names: list[str] = []
    has_untracked = False
    for line in stdout.splitlines():
        m = _SESSION_LINE_RE.match(line.strip())
        if m:
            name = m.group(1)
            if name == "?":
                has_untracked = True
            else:
                names.append(name)
    return names, has_untracked


def parse_session_names(stdout: str) -> list[str]:
    """Extract named sessions from `colab sessions` output."""
    names, _ = _parse_session_entries(stdout)
    return names


def list_sessions_state() -> tuple[list[str], bool]:
    """Return (named_sessions, has_untracked) from `colab sessions`."""
    res = run_colab(["sessions"], capture=True, check=False)
    if res.returncode != 0 and is_unauthenticated_output(res.stdout, res.stderr):
        ensure_colab_auth(allow_interactive=True)
        res = run_colab(["sessions"], capture=True, check=False)
    if res.returncode != 0:
        detail = (res.stderr or res.stdout or "").strip()
        raise RuntimeError(f"`colab sessions` failed (exit {res.returncode}): {detail}")
    return _parse_session_entries(res.stdout)


def list_active_sessions() -> list[str]:
    """Return names of active server-side Colab sessions (excluding unnamed '?' orphans)."""
    names, _ = list_sessions_state()
    return names


def session_exists(session_name: str) -> bool:
    """Check whether a named session is currently active on the Colab backend."""
    return session_name in list_active_sessions()


def create_session(target: Target, *, wait_seconds: int = DEFAULT_PROVISION_WAIT_SECONDS) -> None:
    """Provision a new Colab runtime for `target`, retrying transient 502/503/504 errors."""
    print(
        f"[colab-dev] Provisioning {target.session_name} ({target.runtime_type})...",
        file=sys.stderr,
    )
    started = time.monotonic()
    deadline = started + max(0, wait_seconds)
    attempt = 0

    while True:
        attempt += 1
        res = run_colab(
            target.new_args(),
            capture=True,
            check=False,
            env={"COLAB_CLI_ASSIGN_RETRIES": "0", "COLAB_CLI_RETRY_BACKOFF": "0"},
        )
        if res.returncode == 0:
            return

        detail = "\n".join(part.strip() for part in (res.stderr, res.stdout) if part.strip())
        now = time.monotonic()
        if not (match := _TRANSIENT_ERR_RE.search(detail)) or now >= deadline:
            if detail:
                print(detail, file=sys.stderr)
            raise RuntimeError(
                f"Failed to create Colab session '{target.session_name}' (exit {res.returncode})."
            )

        print(
            f"[colab-dev] {target.runtime_type} busy ({match.group(0)}); retrying in "
            f"{_RETRY_DELAY_SECONDS}s (attempt {attempt + 1}, {int(now - started)}s elapsed)...",
            file=sys.stderr,
        )
        time.sleep(_RETRY_DELAY_SECONDS)


def stop_session(session_name: str) -> bool:
    """Stop a Colab session; returns True if the command succeeded."""
    res = run_colab(["stop", "-s", session_name], capture=False, check=False)
    return res.returncode == 0


def _desired_accelerator_and_shape(target: Target) -> tuple[str, str]:
    acc = "NONE" if target.runtime_type == "cpu" else target.runtime_type.upper()
    shape = (
        "HIGH_RAM"
        if (target.high_mem and target.runtime_type not in SINGLE_SHAPE_TYPES)
        else "STANDARD"
    )
    return acc, shape


def _shape_label(machine_shape: str) -> str:
    return "High-RAM" if machine_shape == "HIGH_RAM" else "Standard"


def adopt_matching_session(target: Target) -> str | None:
    """Adopt an existing untracked server-side runtime (e.g. browser-created) for `target`.

    Uses `google-colab-cli`'s `StateStore` / `Client` so `colab ssh` and token refresh
    work seamlessly. Returns the adopted endpoint ID, or None if no untracked match exists.
    """
    try:
        from colab_cli.common import state as colab_state
        from colab_cli.state import SessionState
    except ImportError:
        return None

    pub_env = os.environ.get("COLAB_CLI_PUBLIC_API")
    if pub_env is not None:
        val = pub_env.strip().lower()
        if val in ("1", "true", "yes", "on"):
            colab_state.use_public_api = True
        elif val in ("0", "false", "no", "off"):
            colab_state.use_public_api = False

    # Never block on an in-process OAuth prompt or leak colab-cli output to stdout.
    diag = io.StringIO()
    old_stdin = sys.stdin
    try:
        sys.stdin = io.StringIO("")
        with contextlib.redirect_stdout(diag), contextlib.redirect_stderr(diag):
            tracked_endpoints = {s.endpoint for s in colab_state.store.list().values()}
            assignments = colab_state.client.list_assignments()
    except (Exception, SystemExit) as exc:
        if isinstance(exc, EOFError):
            reason = "colab-cli is not authenticated in-process"
        elif isinstance(exc, SystemExit):
            reason = diag.getvalue().strip() or f"colab-cli exited ({exc.code})"
        else:
            reason = str(exc).strip() or type(exc).__name__
        print(f"[colab-dev] Skipping runtime adoption: {reason}", file=sys.stderr)
        return None
    finally:
        sys.stdin = old_stdin

    desired_acc, desired_shape = _desired_accelerator_and_shape(target)

    untracked = [
        a
        for a in assignments
        if a.endpoint not in tracked_endpoints and a.accelerator.value == desired_acc
    ]
    if not untracked:
        return None

    chosen = next(
        (a for a in untracked if a.machine_shape.name == desired_shape),
        untracked[0],
    )
    proxy = chosen.runtime_proxy_info
    adopted = SessionState(
        name=target.session_name,
        token=proxy.token,
        url=proxy.url,
        endpoint=chosen.endpoint,
        token_expires_at=proxy.expires_at(),
        variant=chosen.variant.name,
        accelerator=chosen.accelerator.value,
        machine_shape=chosen.machine_shape.name,
    )
    colab_state.store.add(adopted)
    hw_lbl = "CPU" if chosen.accelerator.value == "NONE" else chosen.accelerator.value
    shape_lbl = _shape_label(chosen.machine_shape.name)
    mismatch = (
        f" (requested {_shape_label(desired_shape)})"
        if chosen.machine_shape.name != desired_shape
        else ""
    )
    print(
        f"[colab-dev] Adopted existing {hw_lbl} {shape_lbl} runtime{mismatch} "
        f"({chosen.endpoint}) as {target.session_name}",
        file=sys.stderr,
    )
    return chosen.endpoint


def forget_local_session(session_name: str) -> None:
    """Remove a session from `colab-cli`'s local store without stopping the remote VM."""
    try:
        from colab_cli.state import StateStore

        StateStore().remove(session_name)
    except Exception as exc:
        print(
            f"[colab-dev] Warning: could not detach local session '{session_name}': {exc}",
            file=sys.stderr,
        )
