# colab-dev

[![PyPI](https://img.shields.io/pypi/v/colab-dev)](https://pypi.org/project/colab-dev/)
[![Python 3.12+](https://img.shields.io/pypi/pyversions/colab-dev)](https://pypi.org/project/colab-dev/)
[![CI](https://github.com/Boffee/colab-dev/actions/workflows/ci.yml/badge.svg)](https://github.com/Boffee/colab-dev/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

**Run any local command on Google Colab GPUs, TPUs, and CPUs as if it were local.**

`colab-dev` turns Google Colab runtimes (`cpu`, `t4`, `l4`, `g4`, `a100`, `h100`, `v5e1`, `v6e1`) into fast, persistent remote dev environments — for both humans and AI coding agents (Antigravity, Claude Code, Codex, Cursor, etc.).

Keep your code, Git branches, IDE, and coding agents **permanently on your local machine**, and prefix any command with `colab-dev <target>` to run it on Colab in ~150ms.

## Why `colab-dev`?

- **No notebooks, no manual `git push`, no SSH boilerplate:** Edit locally, run `colab-dev t4 pytest tests/` or `colab-dev a100 python train.py`, and stream stdout, stderr, and exit codes straight back to your terminal.
- **Fast Git-aware delta sync (~150ms):** Mirrors tracked and non-ignored files one-way (`local -> /content/work/<repo>`) via `rsync` (with automatic `tar` fallback), leaving remote `.venv` and caches untouched.
- **Automatic Python environments:** Detects `pyproject.toml`/`uv.lock` or `requirements.txt`, hashes them, and runs `uv sync` only when dependencies actually change.
- **Safe concurrency:** Run multiple commands simultaneously against the same runtime (shared SSH connection + serialized setup lock) or spin up parallel runtimes with `:label` (`t4:1`, `t4:2`, `a100:train`).
- **Idle auto-stop & hang timeouts:** Automatically stop idle GPUs (`--idle 30m`) without interrupting active jobs or GPU processes, and cap single runs with `--timeout 10m`.
- **Zero `~/.ssh/config` pollution:** Keeps its own isolated SSH config under `~/.config/colab-dev/` and uninstalls cleanly with zero leftovers.

## Prerequisites

- **macOS or Linux** with Python **3.12+** and OpenSSH (`ssh`)
- A **Google Colab** account (`google-colab-cli` is installed automatically as a dependency)

## Install & Setup

```bash
# Install with uv (recommended)
uv tool install colab-dev

# Or with pip
pip install colab-dev
```

Run the guided first-time setup (Google Colab sign-in, Ed25519 SSH key, optional coding-agent skills & IDE Remote-SSH):

```bash
colab-dev setup
```

*(Or skip `setup` and jump straight into `colab-dev t4 nvidia-smi` — interactive terminals prompt you to sign in automatically on first use. Run `colab-dev doctor` anytime to check your setup.)*

## Quick Start

> **Flag placement:** Put `colab-dev` flags **before** the remote command:
> `colab-dev <target> [colab-dev-flags] <command> [command-flags]`

```bash
# Run tests, training, evaluation, or any CLI tool on a Colab GPU
colab-dev t4 pytest tests/
colab-dev a100 python train.py --epochs 10
colab-dev t4 nvidia-smi

# Run multiple jobs concurrently on the same runtime, or use separate runtimes
colab-dev t4:1 python eval.py --split val
colab-dev t4:2 python eval.py --split test
colab-dev a100 --idle 30m python train.py

# Guard against hung processes with a hard wall-clock timeout (exits 124)
colab-dev t4 --timeout 10m python script.py

# Persist settings on a runtime (extra repos/data, env vars, idle timer)
# Settings survive VM restarts until you run `colab-dev stop`
colab-dev config t4 --add ../shared-lib --env HF_TOKEN=hf_xxx --idle 45m
colab-dev config t4                  # view settings (env values are masked)
colab-dev config t4 --remove shared-lib --unset-env HF_TOKEN

# Sync files explicitly or pull remote outputs back to your machine
colab-dev push t4
colab-dev pull t4 outputs/metrics.json
colab-dev t4 --pull outputs/checkpoint.pt python train.py

# Open an interactive remote shell in your synced workspace
colab-dev shell t4

# Check active runtimes, settings, and compute balance; stop when done
colab-dev ls
colab-dev stop t4
colab-dev stop --all
```

## Targets

| Target | Accelerator | Notes |
| --- | --- | --- |
| `cpu` | CPU | High-RAM by default (`--std-mem` for standard RAM) |
| `t4`, `l4`, `g4`, `a100`, `h100` | NVIDIA GPU | High-RAM by default where supported (`--std-mem` to disable) |
| `v5e1`, `v6e1` | Google TPU | Single-chip TPU runtimes |

Append `:label` to any target to run multiple independent instances side by side (e.g., `t4:1`, `t4:2`, `a100:eval`).

## Project & Local Configuration (Optional)

Define shared project defaults in `[tool.colab-dev]` inside `pyproject.toml` (or `.colab-dev.toml`), and put personal/secret overrides in an untracked `.colab-dev.local.toml`:

```toml
# pyproject.toml (shared team defaults)
[tool.colab-dev]
add = ["../shared-utils"]
uv_args = ["--dev"]
idle = "30m"

[tool.colab-dev.env]
PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
```

```toml
# .colab-dev.local.toml (gitignored personal overrides & tokens)
idle = "15m"

[env]
HF_TOKEN = "hf_xxx"
WANDB_API_KEY = "wandb_xxx"
```

**Precedence (highest to lowest):** CLI flags (`--add`, `--env`, `--idle`) > persisted session `colab-dev config` > `.colab-dev.local.toml` > `.colab-dev.toml` / `[tool.colab-dev]`.

## Coding Agents (Antigravity, Claude Code, Codex)

`colab-dev` ships a bundled `SKILL.md` so AI coding agents know how to run tests, training scripts, and benchmarks on Colab without hanging on interactive prompts:

```bash
# Auto-detect installed agents and install SKILL.md
colab-dev skill install

# Or target a specific agent: agy, claude, codex, all
colab-dev skill install --agent all

# Print the skill to stdout for any other agent/editor
colab-dev skill print
```

## Optional IDE Remote-SSH

`colab-dev` never edits `~/.ssh/config` by default. If you also want raw `ssh colab-t4` or VS Code / Cursor Remote-SSH access to your running Colab runtimes:

```bash
colab-dev ssh-config install      # adds one managed Include line
colab-dev ssh-config uninstall    # cleanly removes it
```

## How It Works

1. **Isolated SSH multiplexing:** Manages `~/.config/colab-dev/ssh_config` with OpenSSH `ControlMaster` sockets, automatically recovering stale connections and recreating dead runtimes.
2. **One-way delta sync:** Uses `git ls-files` + `rsync` (or `tar` over SSH when `rsync` isn't available) to sync only non-ignored project files and prune deleted files, keeping remote `.venv` and cache directories intact. Use `colab-dev pull` or `--pull` to copy generated outputs back locally.
3. **Hash-stamped `uv` environments:** Hashes `pyproject.toml` + `uv.lock` (or `requirements.txt`) and runs `uv sync` only on changes (`--reinstall` to force, `--no-env` to skip, `--raw` to bypass `.venv/bin`). Stores `uv`, Triton, and TorchInductor caches on Colab's fast local SSD.
4. **Idle watchdog vs. command timeout:**
   - `--idle 30m` runs a lightweight local watchdog that stops the runtime only after 30 minutes with no active `colab-dev` commands, interactive SSH PTYs, or running GPU processes (`nvidia-smi`).
   - `--timeout 10m` enforces a remote GNU `timeout` on a single command so wedged jobs exit cleanly (`124`) and free GPU memory.

## Uninstall

Remove all local state, sockets, timers, optional SSH hooks, and installed agent skills, then uninstall the CLI:

```bash
colab-dev clean --all
uv tool uninstall colab-dev   # or: pip uninstall colab-dev
```

## License

[Apache-2.0](LICENSE)
