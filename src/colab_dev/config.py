"""Project config ([tool.colab-dev], .colab-dev*.toml) and unified session settings."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from colab_dev.targets import STATE_DIR, ensure_dirs, read_json, write_json

REMOTE_WORK_ROOT = "/content/work"


@dataclass(frozen=True)
class SyncSpec:
    """One-way sync mapping from a local file/directory to a remote Colab path."""

    local_path: Path
    remote_path: str

    def to_dict(self) -> dict[str, str]:
        return {"local_path": str(self.local_path), "remote_path": self.remote_path}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SyncSpec:
        return cls(Path(str(data["local_path"])), str(data["remote_path"]))

    def format_short(self) -> str:
        return f"{self.local_path} -> {self.remote_path}"


@dataclass(frozen=True)
class ProjectConfig:
    """Merged project-level defaults from pyproject.toml / .colab-dev*.toml."""

    syncs: tuple[SyncSpec, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    idle: str | None = None
    uv_args: tuple[str, ...] | None = None


@dataclass
class SessionConfig:
    """Persisted per-session settings (survive VM crashes, cleared on explicit `stop`)."""

    syncs: list[SyncSpec] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    idle: str | None = None

    def is_empty(self) -> bool:
        return not self.syncs and not self.env and self.idle is None


def parse_env_pairs(pairs: list[str] | None) -> dict[str, str]:
    """Parse ['KEY=VALUE', ...] with strict identifier validation."""
    out: dict[str, str] = {}
    for item in pairs or []:
        if "=" not in item:
            raise ValueError(f"Invalid --env {item!r}; expected KEY=VALUE.")
        k, v = item.split("=", 1)
        if not k or not k.replace("_", "").isalnum() or k[0].isdigit():
            raise ValueError(f"Invalid environment variable name {k!r}.")
        out[k] = v
    return out


def parse_sync_spec(
    raw: str,
    *,
    base_dir: Path | None = None,
    must_exist: bool = True,
) -> SyncSpec:
    """Parse `LOCAL[:REMOTE]` into a canonical absolute local path and remote path."""
    text = raw.strip()
    if not text:
        raise ValueError("Path cannot be empty (expected LOCAL or LOCAL:REMOTE).")
    local_raw, _, remote_raw = text.partition(":")
    if not local_raw.strip():
        raise ValueError(f"Invalid path spec {raw!r}: missing local path before ':'.")

    expanded = Path(local_raw.strip()).expanduser()
    local_path = (
        expanded if expanded.is_absolute() else (base_dir or Path.cwd()) / expanded
    ).resolve()
    if must_exist and not local_path.exists():
        raise FileNotFoundError(f"Local path does not exist: {local_path}")

    remote_clean = remote_raw.strip()
    if not remote_clean:
        safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in local_path.name) or "item"
        remote_path = f"{REMOTE_WORK_ROOT}/{safe}"
    elif remote_clean.startswith("/"):
        remote_path = remote_clean.rstrip("/") or "/"
    else:
        remote_path = f"{REMOTE_WORK_ROOT}/{remote_clean.strip('/')}"
    return SyncSpec(local_path=local_path, remote_path=remote_path)


def _load_toml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        raise ValueError(f"Failed to parse TOML config {path}: {exc}") from exc


def load_project_config(project_root: Path) -> ProjectConfig:
    """Merge pyproject.toml [tool.colab-dev] < .colab-dev.toml < .colab-dev.local.toml."""
    layers: list[tuple[Path, dict[str, Any]]] = []
    pyproject = project_root / "pyproject.toml"
    tool_cfg = _load_toml(pyproject).get("tool", {}).get("colab-dev")
    if isinstance(tool_cfg, dict):
        layers.append((pyproject, tool_cfg))
    for name in (".colab-dev.toml", ".colab-dev.local.toml"):
        cfg_file = project_root / name
        if data := _load_toml(cfg_file):
            layers.append((cfg_file, data))

    syncs: list[SyncSpec] = []
    env_vars: dict[str, str] = {}
    idle: str | None = None
    uv_args: tuple[str, ...] | None = None

    for cfg_file, layer in layers:
        for key in ("add", "sync"):
            if isinstance(raw_syncs := layer.get(key), list):
                syncs.extend(parse_sync_spec(str(e), base_dir=cfg_file.parent) for e in raw_syncs)
        if isinstance(raw_env := layer.get("env"), dict):
            env_vars.update(parse_env_pairs([f"{k}={v}" for k, v in raw_env.items()]))
        if layer.get("idle") is not None:
            idle = str(layer["idle"])
        if isinstance(raw_uv := layer.get("uv_args"), list):
            uv_args = tuple(str(x) for x in raw_uv)
        elif isinstance(raw_uv, str):
            uv_args = tuple(raw_uv.split())

    return ProjectConfig(
        syncs=tuple(merge_sync_specs(syncs)),
        env=env_vars,
        idle=idle,
        uv_args=uv_args,
    )


def _session_config_path(session_name: str) -> Path:
    ensure_dirs()
    return STATE_DIR / f"config-{session_name}.json"


def load_session_config(session_name: str) -> SessionConfig:
    """Load persisted settings for `session_name`."""
    raw = read_json(_session_config_path(session_name), {})
    if not isinstance(raw, dict):
        return SessionConfig()
    syncs = [
        SyncSpec.from_dict(item)
        for item in raw.get("syncs", [])
        if isinstance(item, dict) and "local_path" in item and "remote_path" in item
    ]
    raw_env = raw.get("env")
    env = {str(k): str(v) for k, v in raw_env.items()} if isinstance(raw_env, dict) else {}
    idle = str(raw["idle"]) if raw.get("idle") is not None else None
    return SessionConfig(syncs=syncs, env=env, idle=idle)


def save_session_config(session_name: str, cfg: SessionConfig) -> None:
    """Persist `cfg` for `session_name` with owner-only permissions (0600)."""
    p = _session_config_path(session_name)
    if cfg.is_empty():
        p.unlink(missing_ok=True)
        return
    write_json(
        p,
        {"syncs": [s.to_dict() for s in cfg.syncs], "env": cfg.env, "idle": cfg.idle},
        mode=0o600,
    )


def add_session_sync(session_name: str, spec: SyncSpec) -> tuple[SessionConfig, bool]:
    """Attach `spec` to `session_name` (updating destination if local_path already attached)."""
    cfg = load_session_config(session_name)
    for i, item in enumerate(cfg.syncs):
        if item.local_path == spec.local_path:
            if item.remote_path == spec.remote_path:
                return cfg, False
            cfg.syncs[i] = spec
            save_session_config(session_name, cfg)
            return cfg, True
    cfg.syncs.append(spec)
    save_session_config(session_name, cfg)
    return cfg, True


def remove_session_sync(session_name: str, selector: str) -> list[SyncSpec]:
    """Remove matching sync(s) by local path, remote path, or basename."""
    cfg = load_session_config(session_name)
    if not cfg.syncs:
        return []
    raw = selector.strip()
    try:
        resolved: Path | None = Path(raw.partition(":")[0]).expanduser().resolve()
    except Exception:
        resolved = None

    kept, removed = [], []
    for item in cfg.syncs:
        if (
            (resolved is not None and item.local_path == resolved)
            or item.remote_path == raw.rstrip("/")
            or item.local_path.name == raw
        ):
            removed.append(item)
        else:
            kept.append(item)
    if removed:
        cfg.syncs = kept
        save_session_config(session_name, cfg)
    return removed


def clear_session_config(session_name: str) -> bool:
    """Remove all persisted settings for `session_name`."""
    p = _session_config_path(session_name)
    existed = p.is_file()
    p.unlink(missing_ok=True)
    return existed


def list_configured_sessions() -> list[str]:
    """Return session names that currently have persisted settings."""
    if not STATE_DIR.is_dir():
        return []
    return sorted(p.stem[len("config-") :] for p in STATE_DIR.glob("config-*.json"))


def merge_sync_specs(
    *groups: list[SyncSpec] | tuple[SyncSpec, ...],
    skip_local: Path | None = None,
    skip_remote: str | None = None,
) -> list[SyncSpec]:
    """Deduplicate sync specs in order, skipping any identical to the primary workspace."""
    out: list[SyncSpec] = []
    seen: set[tuple[Path, str]] = set()
    for group in groups:
        for spec in group:
            if spec.local_path == skip_local and spec.remote_path == skip_remote:
                continue
            key = (spec.local_path, spec.remote_path)
            if key not in seen:
                seen.add(key)
                out.append(spec)
    return out
