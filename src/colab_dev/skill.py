"""Install, remove, and print the bundled SKILL.md for coding agents."""

from __future__ import annotations

from importlib import resources
from pathlib import Path

AGENT_SKILL_TARGETS: dict[str, Path] = {
    "agy": Path("~/.gemini/config/skills/colab-dev/SKILL.md").expanduser(),
    "claude": Path("~/.claude/skills/colab-dev/SKILL.md").expanduser(),
    "codex": Path("~/.agents/skills/colab-dev/SKILL.md").expanduser(),
}

AGENT_ROOT_MARKERS: dict[str, tuple[Path, ...]] = {
    "agy": (Path("~/.gemini").expanduser(),),
    "claude": (Path("~/.claude").expanduser(),),
    "codex": (Path("~/.codex").expanduser(), Path("~/.agents").expanduser()),
}


def read_bundled_skill() -> str:
    """Read the SKILL.md bundled inside the colab_dev package."""
    return resources.files("colab_dev").joinpath("SKILL.md").read_text(encoding="utf-8")


def resolve_agents(agent: str) -> list[str]:
    """Resolve 'auto', 'all', or a specific agent name into target keys."""
    key = agent.strip().lower()
    if key == "all":
        return list(AGENT_SKILL_TARGETS.keys())
    if key == "auto":
        detected = [
            name for name, markers in AGENT_ROOT_MARKERS.items() if any(m.exists() for m in markers)
        ]
        return detected or list(AGENT_SKILL_TARGETS.keys())
    if key in AGENT_SKILL_TARGETS:
        return [key]
    choices = ", ".join(["auto", "all", *AGENT_SKILL_TARGETS.keys()])
    raise ValueError(f"Unknown agent {agent!r}. Choose from: {choices}.")


def install_skills(agent: str = "auto") -> list[tuple[str, Path]]:
    """Write bundled SKILL.md to the selected coding agent skill directories."""
    content = read_bundled_skill()
    installed: list[tuple[str, Path]] = []
    for name in resolve_agents(agent):
        dest = AGENT_SKILL_TARGETS[name]
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
        installed.append((name, dest))
    return installed


def uninstall_skills(agent: str = "all") -> list[tuple[str, Path]]:
    """Remove installed colab-dev SKILL.md files and empty parent dirs."""
    removed: list[tuple[str, Path]] = []
    for name in resolve_agents(agent):
        dest = AGENT_SKILL_TARGETS[name]
        if dest.is_file():
            dest.unlink()
            try:
                if dest.parent.is_dir() and not any(dest.parent.iterdir()):
                    dest.parent.rmdir()
            except OSError:
                pass
            removed.append((name, dest))
    return removed
