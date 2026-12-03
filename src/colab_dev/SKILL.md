---
name: colab-dev
description: Run tests, benchmarks, profilers (ncu/nsys/cuobjdump), and scripts on remote Google Colab CPU/GPU/TPU runtimes as if they were local using the `colab-dev` CLI. Use when asked to execute, debug, profile, or benchmark code on a Colab T4, L4, G4, A100, H100, TPU, or CPU runtime.
---

# Skill: `colab-dev` Remote Runtime Workflow

Use `colab-dev` to run commands from the local workspace directly on persistent Google Colab runtimes without manual `git push`, `rsync`, or SSH setup.

## Mental Model
- **Local repo is the source of truth.** Edit files locally with native editor/file tools, run linters/typecheckers/CPU tests locally, and prefix GPU/TPU/Linux commands with `colab-dev <target> [tool-flags] <cmd> [cmd-flags]`.
- **Tool flags go BEFORE the remote command** (e.g., `colab-dev t4 --timeout 5m pytest -k sm75`).
- **One-way delta sync (`local -> /content/work/<repo>`).** Automatically syncs Git non-ignored files, syncs `.venv` via `uv` only when `pyproject.toml`/`uv.lock` changes, puts `.venv/bin` on `PATH`, and streams stdout/stderr/exit code back. Use `colab-dev pull` or `--pull` to fetch remote output files back.
- **Supported targets:** `cpu`, `t4`, `l4`, `g4`, `a100`, `h100`, `v5e1`, `v6e1`. Append `:label` for multiple parallel runtimes (`t4:1`, `t4:2`, `a100:bench`). High-RAM is enabled by default where supported (`--std-mem` for standard RAM).

## Common Commands
```bash
# Run tests, benchmarks, or Nsight Compute on a Colab T4 (auto-creates colab-t4)
colab-dev t4 pytest tests/path/to/test.py -k pattern
colab-dev t4 python benchmarks/bench.py
colab-dev t4 ncu --set basic --launch-count 1 python script.py

# Guard against hung GPU kernels with a per-command wall-clock timeout (exits 124)
colab-dev t4 --timeout 5m pytest tests/test_kernel.py

# Persist session settings (survive VM crashes; cleared on `colab-dev stop`)
colab-dev config t4 --add ../sibling-repo --idle 45m --env TRITON_DEFAULT_FP_FUSION=1
colab-dev config t4
colab-dev config t4 --remove sibling-repo

# One-shot extra path or artifact pull
colab-dev t4 --add ../sibling-repo --pull outputs/profile.ncu-rep python bench.py
colab-dev pull t4 outputs/report.json

# Fast status/GPU check without re-syncing files or env
colab-dev t4 --no-sync --no-env nvidia-smi

# Inspect active runtimes & compute balance, or stop runtimes
colab-dev ls
colab-dev stop t4
colab-dev stop --all
```

## Best Practices for Agents
1. **Run cheap checks locally first** (`ruff`, `pyright`, CPU tests) before hitting the remote runtime.
2. **Never run `colab-dev shell` interactively** from a non-TTY agent tool call — always pass an explicit command (`colab-dev t4 <cmd>`).
3. **Pass `--timeout <duration>`** (e.g., `--timeout 5m`) when testing new GPU kernels that could deadlock.
4. **Set `--idle <duration>`** (e.g., `colab-dev config a100 --idle 30m`) on expensive GPUs so idle VMs auto-stop cleanly without killing active jobs.
5. **Use `--no-sync --no-env`** for quick remote inspection commands (`nvidia-smi`, `df -h`, checking logs).
6. **If a runtime dies or gets wedged**, pass `--fresh` once or run `colab-dev stop <target>` and re-run.
