"""Wrappers around the `google-colab-cli` (`colab`) binary and interactive auth handling."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

from colab_dev.targets import Target

_SESSION_LINE_RE = re.compile(r"^\[([^\]]+)\]\s+(\S+)")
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
) -> subprocess.CompletedProcess[str]:
    """Run a `colab` CLI subcommand.

    Captured calls default to `stdin=DEVNULL` so an unauthenticated `colab` OAuth prompt
    fails immediately instead of hanging invisibly behind captured output.
    """
    cmd = [find_colab_bin(), *args]
    detach_stdin = capture if non_interactive is None else non_interactive
    return subprocess.run(
        cmd,
        text=True,
        stdin=subprocess.DEVNULL if detach_stdin else None,
        capture_output=capture,
        check=check,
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


def parse_session_names(stdout: str) -> list[str]:
    """Extract named sessions from `colab sessions` output."""
    names: list[str] = []
    for line in stdout.splitlines():
        m = _SESSION_LINE_RE.match(line.strip())
        if m:
            name = m.group(1)
            if name != "?":
                names.append(name)
    return names


def list_active_sessions() -> list[str]:
    """Return names of active server-side Colab sessions (excluding unnamed '?' orphans)."""
    res = run_colab(["sessions"], capture=True, check=False)
    if res.returncode != 0 and is_unauthenticated_output(res.stdout, res.stderr):
        ensure_colab_auth(allow_interactive=True)
        res = run_colab(["sessions"], capture=True, check=False)
    if res.returncode != 0:
        detail = (res.stderr or res.stdout or "").strip()
        raise RuntimeError(f"`colab sessions` failed (exit {res.returncode}): {detail}")
    return parse_session_names(res.stdout)


def session_exists(session_name: str) -> bool:
    """Check whether a named session is currently active on the Colab backend."""
    return session_name in list_active_sessions()


def create_session(target: Target) -> None:
    """Provision a new Colab runtime for `target`."""
    print(
        f"[colab-dev] Provisioning {target.session_name} ({target.runtime_type})...",
        file=sys.stderr,
    )
    res = run_colab(target.new_args(), capture=False, check=False, non_interactive=False)
    if res.returncode != 0:
        raise RuntimeError(
            f"Failed to create Colab session '{target.session_name}' (exit {res.returncode})."
        )


def stop_session(session_name: str) -> bool:
    """Stop a Colab session; returns True if the command succeeded."""
    res = run_colab(["stop", "-s", session_name], capture=False, check=False)
    return res.returncode == 0
