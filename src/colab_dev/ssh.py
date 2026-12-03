"""Managed OpenSSH config, ControlMaster lifecycle, and remote command execution."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from colab_dev.colab import find_colab_bin
from colab_dev.targets import (
    CONFIG_DIR,
    MANAGED_SSH_CONFIG,
    SOCKETS_DIR,
    ensure_dirs,
    socket_path_for,
)

SSH_INCLUDE_BEGIN = "# >>> colab-dev >>>"
SSH_INCLUDE_END = "# <<< colab-dev <<<"
USER_SSH_CONFIG = Path("~/.ssh/config").expanduser()
SUPPORTED_KEY_NAMES = ("id_ed25519", "id_ecdsa")


def find_ssh_identity() -> Path | None:
    """Locate a Colab-compatible SSH private key (Ed25519 or ECDSA; Colab rejects RSA)."""
    ssh_dir = Path("~/.ssh").expanduser()
    for name in SUPPORTED_KEY_NAMES:
        if (priv := ssh_dir / name).is_file():
            return priv
    return None


def generate_ed25519_key() -> Path:
    """Generate a passwordless ~/.ssh/id_ed25519 keypair for Colab SSH."""
    ssh_dir = Path("~/.ssh").expanduser()
    ssh_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(ssh_dir, 0o700)
    except OSError:
        pass
    key_path = ssh_dir / "id_ed25519"
    res = subprocess.run(
        ["ssh-keygen", "-t", "ed25519", "-N", "", "-f", str(key_path)], check=False
    )
    if res.returncode != 0 or not key_path.is_file():
        raise RuntimeError("Failed to generate ~/.ssh/id_ed25519 via ssh-keygen.")
    return key_path


def ensure_ssh_config() -> Path:
    """Write/update the isolated managed SSH config under ~/.config/colab-dev/ssh_config."""
    ensure_dirs()
    colab_bin = find_colab_bin()
    identity = find_ssh_identity()
    if identity is None:
        raise FileNotFoundError(
            "No Ed25519 or ECDSA SSH key found in ~/.ssh/ (Colab rejects RSA keys). "
            "Run `colab-dev setup` or `ssh-keygen -t ed25519 -N '' -f ~/.ssh/id_ed25519`."
        )

    def _quote(p: str) -> str:
        return f'"{p}"' if any(c.isspace() for c in p) else p

    sock_template = str(SOCKETS_DIR / "%n.sock")
    if len(sock_template.encode("utf-8")) > 70:
        sock_template = str(SOCKETS_DIR / "%C.sock")

    content = (
        "# Managed by colab-dev — regenerated automatically.\n"
        "Host colab-*\n"
        "    HostName colab-runtime\n"
        "    User root\n"
        f"    IdentityFile {_quote(str(identity))}\n"
        "    IdentitiesOnly yes\n"
        "    ForwardAgent yes\n"
        "    StrictHostKeyChecking no\n"
        "    UserKnownHostsFile /dev/null\n"
        "    LogLevel ERROR\n"
        "    ServerAliveInterval 30\n"
        "    ServerAliveCountMax 3\n"
        "    ControlMaster auto\n"
        f"    ControlPath {_quote(sock_template)}\n"
        "    ControlPersist 10m\n"
        f"    ProxyCommand {_quote(colab_bin)} ssh --proxy-mode -s %n\n"
    )
    if not MANAGED_SSH_CONFIG.is_file() or MANAGED_SSH_CONFIG.read_text() != content:
        MANAGED_SSH_CONFIG.write_text(content)
        try:
            os.chmod(MANAGED_SSH_CONFIG, 0o600)
        except OSError:
            pass
    return MANAGED_SSH_CONFIG


def ssh_base_args(session_name: str, *, config_path: Path | None = None) -> list[str]:
    """Return base `ssh` argv using colab-dev's isolated config and explicit ControlPath."""
    cfg = config_path or ensure_ssh_config()
    return ["ssh", "-F", str(cfg), "-o", f"ControlPath={socket_path_for(session_name)}"]


def check_control_master(session_name: str) -> bool:
    """Return True if an active, responsive ControlMaster socket exists for `session_name`."""
    if not socket_path_for(session_name).exists():
        return False
    res = subprocess.run(
        [*ssh_base_args(session_name), "-O", "check", session_name],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return res.returncode == 0


def _close_socket(sock: Path, session_name: str) -> None:
    if not sock.exists():
        return
    if MANAGED_SSH_CONFIG.is_file():
        subprocess.run(
            [
                "ssh",
                "-F",
                str(MANAGED_SSH_CONFIG),
                "-o",
                f"ControlPath={sock}",
                "-O",
                "exit",
                session_name,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    try:
        sock.unlink(missing_ok=True)
    except OSError:
        pass


def close_control_master(session_name: str) -> None:
    """Cleanly terminate and remove any ControlMaster socket for `session_name`."""
    _close_socket(socket_path_for(session_name), session_name)


def probe_ssh(session_name: str, timeout: float = 15.0) -> bool:
    """Return True if `session_name` responds to a quick SSH echo over its proxy."""
    try:
        res = subprocess.run(
            [*ssh_base_args(session_name), "-o", "ConnectTimeout=10", session_name, "true"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            check=False,
        )
        return res.returncode == 0
    except subprocess.TimeoutExpired:
        return False


def run_remote(
    session_name: str,
    remote_cmd: str,
    *,
    capture: bool = False,
    tty: bool = False,
    timeout: float | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute a bash command string on `session_name` via multiplexed SSH."""
    args = [*ssh_base_args(session_name), "-tt" if tty else "-T", session_name, remote_cmd]
    try:
        return subprocess.run(args, text=True, capture_output=capture, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        print(
            f"\n[colab-dev] Command timed out after {timeout:g}s on {session_name}.",
            file=sys.stderr,
        )
        raise


def install_user_ssh_include() -> Path:
    """Add a single managed Include line to ~/.ssh/config pointing to colab-dev's ssh_config."""
    cfg = ensure_ssh_config()
    USER_SSH_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    block = f"{SSH_INCLUDE_BEGIN}\nInclude {cfg}\n{SSH_INCLUDE_END}\n"
    existing = USER_SSH_CONFIG.read_text() if USER_SSH_CONFIG.is_file() else ""
    cleaned = _strip_managed_block(existing)
    USER_SSH_CONFIG.write_text(block + ("\n" + cleaned.lstrip("\n") if cleaned.strip() else ""))
    try:
        os.chmod(USER_SSH_CONFIG, 0o600)
    except OSError:
        pass
    return USER_SSH_CONFIG


def uninstall_user_ssh_include() -> bool:
    """Remove the managed Include block from ~/.ssh/config."""
    if not USER_SSH_CONFIG.is_file():
        return False
    existing = USER_SSH_CONFIG.read_text()
    if SSH_INCLUDE_BEGIN not in existing:
        return False
    USER_SSH_CONFIG.write_text(_strip_managed_block(existing))
    return True


def _strip_managed_block(text: str) -> str:
    out: list[str] = []
    inside = False
    for line in text.splitlines(keepends=True):
        s = line.strip()
        if s == SSH_INCLUDE_BEGIN:
            inside = True
        elif s == SSH_INCLUDE_END:
            inside = False
        elif not inside:
            out.append(line)
    result = "".join(out)
    return result.lstrip("\n") if text.startswith(SSH_INCLUDE_BEGIN) else result


def rsync_transport_command(session_name: str) -> str:
    return shlex.join(ssh_base_args(session_name))


def has_local_rsync() -> bool:
    return shutil.which("rsync") is not None


def cleanup_all_sockets() -> int:
    """Close and remove all sockets in ~/.config/colab-dev/sockets/ (handles hashed names)."""
    if not SOCKETS_DIR.is_dir():
        return 0
    count = 0
    for sock in SOCKETS_DIR.glob("*.sock"):
        _close_socket(sock, sock.stem)
        count += 1
    return count


def remove_managed_ssh_config() -> None:
    try:
        MANAGED_SSH_CONFIG.unlink(missing_ok=True)
    except OSError:
        pass
    if CONFIG_DIR.is_dir() and not any(CONFIG_DIR.iterdir()):
        try:
            CONFIG_DIR.rmdir()
        except OSError:
            pass
