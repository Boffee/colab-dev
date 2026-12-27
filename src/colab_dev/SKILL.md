---
name: colab-dev
description: Run tests, training, evaluation, benchmarks, profilers, and scripts on remote Google Colab CPU/GPU/TPU runtimes as if they were local using the `colab-dev` CLI. Use when asked to execute, debug, train, benchmark, or profile code on a Colab T4, L4, G4, A100, H100, TPU, or CPU runtime.
---

# Skill: `colab-dev` Remote Runtime Workflow

Use `colab-dev` to run commands from the local workspace directly on persistent Google Colab runtimes without manual `git push`, `rsync`, or SSH setup.

## Mental Model
- **Local repo is the source of truth.** Edit files locally with native editor/file tools, run linters/typecheckers/CPU tests locally, and prefix GPU/TPU/Linux commands with `colab-dev <target> [tool-flags] <cmd> [cmd-flags]`.
- **Tool flags go BEFORE the remote command** (e.g., `colab-dev t4 --timeout 5m pytest tests/`).
- **One-way delta sync (`local -> /content/work/<repo>`).** Automatically syncs Git non-ignored files, syncs `.venv` via `uv` only when `pyproject.toml`/`uv.lock` changes, puts `.venv/bin` on `PATH`, and streams stdout/stderr/exit code back. Use `colab-dev pull` or `--pull` to fetch remote output files back.
- **Supported targets:** `cpu`, `t4`, `l4`, `g4`, `a100`, `h100`, `v5e1`, `v6e1`. Append `:label` for multiple parallel runtimes (`t4:1`, `t4:2`, `a100:train`). High-RAM is enabled by default where supported (`--std-mem` for standard RAM).

## Common Commands
```bash
# Run tests, scripts, training, or benchmarks on a Colab GPU (auto-creates colab-t4)
colab-dev t4 pytest tests/
colab-dev a100 python train.py --epochs 5
colab-dev t4 python eval.py

# Guard against hung processes with a per-command wall-clock timeout (exits 124)
colab-dev t4 --timeout 10m python script.py

# Adjust how long provisioning retries on transient 503/busy capacity (default: 10m, 0 to fail fast)
colab-dev l4 --wait 20m pytest tests/

# Persist session settings (survive VM restarts; cleared on `colab-dev stop`)
colab-dev config t4 --add ../sibling-repo --idle 45m --env CUDA_LAUNCH_BLOCKING=1
colab-dev config t4
colab-dev config t4 --remove sibling-repo --unset-env CUDA_LAUNCH_BLOCKING

# One-shot extra path, env var, or artifact pull
colab-dev t4 --add ../sibling-repo --env LOG_LEVEL=debug --pull outputs/report.json python eval.py
colab-dev pull t4 outputs/report.json

# Fast status/GPU check without waiting in the queue or re-syncing files/env
colab-dev t4 --no-queue --no-sync --no-env nvidia-smi

# Cap how long to wait behind other queued jobs (0 to fail fast) or raise priority (default: 0)
colab-dev a100 --queue-wait 5m --priority 10 pytest tests/

# Inspect active runtimes, live queue & balance, reprioritize, or cancel/stop jobs
colab-dev ls
colab-dev queue a100             # list full queue (or: top <id> / bottom <id> / priority <id> <N>)
colab-dev cancel t4              # cancel running job (or `cancel t4 <id>` / `--all`)
colab-dev stop t4
colab-dev stop --all
```

## Best Practices for Agents
1. **Run cheap checks locally first** (`ruff`, `pyright`, CPU unit tests) before hitting the remote runtime.
2. **Never run `colab-dev shell` interactively** from a non-TTY agent tool call — always pass an explicit command (`colab-dev t4 <cmd>`).
3. **Pass `--timeout <duration>`** (e.g., `--timeout 10m`) when running code that could hang or deadlock.
4. **Set `--idle <duration>`** (e.g., `colab-dev config a100 --idle 30m`) on expensive GPUs so idle VMs auto-stop cleanly without killing active jobs.
5. **Use `--no-queue --no-sync --no-env`** for quick read-only remote inspection commands (`nvidia-smi`, `df -h`, checking logs).
6. **Concurrent commands serialize automatically** via a VM-owned FIFO queue (covering sync, `.venv`, execution, and `--pull`), so multiple agents can share one runtime without coordinating. `--timeout` counts execution time only (not queue wait); `--fresh` refuses to recreate while the queue is busy unless `--no-queue` is passed.
7. **If a runtime dies or gets wedged**, run `colab-dev cancel <target>` to kill a stuck job, or pass `--fresh` / run `colab-dev stop <target>` and re-run.
