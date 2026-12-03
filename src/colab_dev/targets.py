"""Target parsing, duration parsing, shared paths, JSON state, and OS file locking."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GPU_TYPES = frozenset({"t4", "l4", "g4", "a100", "h100"})
TPU_TYPES = frozenset({"v5e1", "v6e1"})
ALL_RUNTIME_TYPES = frozenset({"cpu"}) | GPU_TYPES | TPU_TYPES
# Accelerators that only offer a single machine shape in google-colab-cli.
SINGLE_SHAPE_TYPES = frozenset({"l4", "v5e1", "v6e1"})

CONFIG_DIR = Path(os.environ.get("COLAB_DEV_CONFIG_DIR", "~/.config/colab-dev")).expanduser()
SOCKETS_DIR = CONFIG_DIR / "sockets"
STATE_DIR = CONFIG_DIR / "state"
WATCHDOG_DIR = CONFIG_DIR / "watchdogs"
MANAGED_SSH_CONFIG = CONFIG_DIR / "ssh_config"

_LABEL_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_DURATION_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([smhd]?)\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class Target:
    """A Colab runtime specification (e.g. 't4', 'a100:2', 'cpu:build', 'v6e1')."""

    runtime_type: str
    label: str | None = None
    high_mem: bool = True

    @property
    def session_name(self) -> str:
        base = f"colab-{self.runtime_type}"
        return f"{base}-{self.label}" if self.label else base

    def new_args(self) -> list[str]:
        """Build `colab new ...` arguments for this target."""
        args = ["new", "-s", self.session_name]
        if self.runtime_type in GPU_TYPES:
            args.extend(["--gpu", self.runtime_type.upper()])
        elif self.runtime_type in TPU_TYPES:
            args.extend(["--tpu", self.runtime_type])
        if self.high_mem and self.runtime_type not in SINGLE_SHAPE_TYPES:
            args.append("--high-mem")
        return args


def parse_target(spec: str, *, std_mem: bool = False) -> Target:
    """Parse '<type>[:<label>]' or an existing 'colab-<type>[-<label>]' session name."""
    raw = spec.strip().lower()
    if not raw:
        raise ValueError("Target cannot be empty (examples: cpu, t4, t4:2, a100, v6e1).")

    if raw.startswith("colab-"):
        parts = raw[len("colab-") :].split("-", 1)
        runtime_type, label = parts[0], (parts[1] if len(parts) > 1 else None)
    elif ":" in raw:
        runtime_type, label = raw.split(":", 1)
    else:
        runtime_type, label = raw, None

    if runtime_type not in ALL_RUNTIME_TYPES:
        supported = ", ".join(sorted(ALL_RUNTIME_TYPES))
        raise ValueError(f"Unknown runtime type {runtime_type!r}. Supported: {supported}.")
    if label is not None and not _LABEL_RE.match(label):
        raise ValueError(
            f"Invalid instance label {label!r}. Use lowercase letters, digits, '-' or '_'."
        )
    return Target(runtime_type=runtime_type, label=label, high_mem=not std_mem)


def looks_like_target(arg: str) -> bool:
    """Return True if arg is a valid runtime target (e.g. 't4', 't4:2', 'cpu')."""
    try:
        parse_target(arg)
        return True
    except ValueError:
        return False


def parse_duration_seconds(spec: str) -> int:
    """Parse a duration like '30s', '15m', '2h', '1d', or '0' into whole seconds."""
    match = _DURATION_RE.match(spec)
    if not match:
        raise ValueError(f"Invalid duration {spec!r}. Use e.g. 30s, 15m, 2h, or 0.")
    mult = {"s": 1, "m": 60, "h": 3600, "d": 86400}[(match.group(2) or "s").lower()]
    return int(round(float(match.group(1)) * mult))


def ensure_dirs() -> None:
    """Create colab-dev config/state/socket directories with owner-only permissions."""
    for d in (CONFIG_DIR, SOCKETS_DIR, STATE_DIR, WATCHDOG_DIR):
        d.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(d, 0o700)
        except OSError:
            pass


def socket_path_for(session_name: str) -> Path:
    """Return a short Unix socket path safely under macOS's 104-byte sun_path limit."""
    candidate = SOCKETS_DIR / f"{session_name}.sock"
    if len(str(candidate).encode("utf-8")) <= 95:
        return candidate
    digest = hashlib.sha256(session_name.encode("utf-8")).hexdigest()[:16]
    return SOCKETS_DIR / f"{digest}.sock"


def read_json(path: Path, default: Any) -> Any:
    """Read JSON from `path`, returning `default` if missing or unreadable."""
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def write_json(path: Path, data: Any, *, mode: int | None = None) -> None:
    """Atomically write JSON to `path` via a sibling temp file."""
    tmp = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    if mode is not None:
        try:
            os.chmod(tmp, mode)
        except OSError:
            pass
    tmp.replace(path)


@contextmanager
def file_lock(name: str) -> Iterator[None]:
    """Acquire an OS-level exclusive lock (auto-released by kernel even on SIGKILL)."""
    ensure_dirs()
    fd = os.open(STATE_DIR / f"{name}.lock", os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
