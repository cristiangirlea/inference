# inference

Self-hosted model serving for hrn (the owner's agent harness, `cristiangirlea/harness`): the
serving stack, model and quantization choices, and the measurements behind them. hrn reaches a
model here only through a standard HTTP API (the OpenAI-compatible `/v1` endpoints or the
Anthropic-style `/v1/messages`), so the harness never depends on how it is served. Today it is
llama.cpp's `llama-server` (Vulkan) on the owner's Windows PC, started on demand and stopped
when idle by `scripts/ondemand.py` (README, "Running a model").

`PLAN.md` is the work queue and the record: phases, hardware facts, every measured number and the
choice it justified. Read the phase you are working on before changing anything.

## Layout

| Path | Holds |
|---|---|
| `PLAN.md` | Phases 0-2, the measurement tables, what is left out on purpose and why. |
| `scripts/ondemand.py`, `models.json` | The front door on `127.0.0.1:8081`: starts the model a request names, stops it after idle minutes, one at a time; `start`, `stop`, `status`. Standard library only. |
| `scripts/serve.sh` | Launches the Phase 1 Gemma 4 26B server on `127.0.0.1:8081` with the measured settings (`N_CPU_MOE`, `PORT` override; `SLOT_DIR` turns on the KV cache on disk). |
| `scripts/throughput.py` | Total decode throughput of a running server at 1, 4 and 8 concurrent requests. Standard library only. |
| `scripts/check_profile.py`, `docs/vllm-profile.md` | Opt-in check and Linux candidate setup for chat, tools and embeddings on explicitly selected endpoints. |
| `scripts/kv_slots.py` | Warms a prompt prefix into a slot and saves, restores or erases its KV cache on disk; `restore --longest` picks the longest saved prefix of a prompt; `route` picks one for a task by embedding. Standard library only. |
| `tests/` | Offline tests (`unittest`) for the scripts: a fake server and stand-in `llama-server`s (`tests/fake_llama_server.py`), no model or GPU. |
| `.bin/`, `.models/` | Git-ignored, only in the owner's main checkout: llama.cpp builds (`.bin/vulkan`, `.bin/rocm-10.0`), GGUF files, `SHA256SUMS`, server logs. A worktree has neither, so `serve.sh` cannot run there. |

Related repos: launch settings for the multi-model sweep live in `cristiangirlea/llm-agent-benchmark`
(`sweeps/local-7900xt.json`); quality runs in `hrn-evals`; the cluster in `infra`. Agent loop,
eval suites and cluster manifests do not belong here.

## Checks

CI runs these on GitHub's hosted runners. Before a PR (`/check` runs them), with Python 3 and nothing installed:

```bash
bash -n scripts/serve.sh
python -m py_compile scripts/throughput.py scripts/kv_slots.py scripts/ondemand.py scripts/check_profile.py
python -m unittest discover -s tests -v
git diff --check origin/main
```

Never download model weights, unpack llama.cpp builds or start `llama-server` as part of a check.
Those are measurement runs: the owner's GPU is shared with their desktop and the numbers depend
on what else is running.

Models run through `scripts/ondemand.py` only: never start `llama-server` by hand and leave it
running (on 2026-12-10 two forgotten ones held 30 GB). A measurement (`throughput.py`,
`kv_slots.py`, `bench sweep`) runs its own server in the foreground on another port (README,
"Running a model") and stops it when it ends, pass or fail; stop only servers you started. The
tests' stand-in servers bind loopback and end with the test.

## Measurements are evidence

- Never change a recorded number, table row or "Chosen:" line in `PLAN.md` without re-measuring.
  A new run gets its own dated section or row, with the model file, llama.cpp build, backend,
  flags and tool (`llama-bench`, `scripts/throughput.py`, `bench sweep`) that produced it.
- Keep each choice next to the numbers that justify it. If a script's flags change, the
  comment in it and the matching `PLAN.md` text change in the same PR, with the measurement.
- Facts that decide every sizing: RX 7900 XT, 20 GiB VRAM of which about 13 GiB is free with
  the desktop running; always `-dev Vulkan0` (Vulkan1 is the CPU's integrated GPU); ROCm on
  Windows sees no device. Measure with nothing on the CPU first; move expert layers off
  (`--n-cpu-moe`) only when shared memory grows past the desktop's 2.5 GiB baseline.
- A model file is identified by name and SHA-256 (`.models/SHA256SUMS`). Check its licence
  before proposing it; weights and binaries are never committed (`.gitignore`).

## Working rules

- One branch per change, one PR. **Everything is tested before a merge**: the full local checks
  (`/check`), CI green, and tests for every behaviour the change adds or alters. Only
  then may an agent merge its PR, and only through the PR (`gh pr merge <n> --merge
  --delete-branch --match-head-commit <sha>`), when an independent review ran and its findings
  are fixed, a security read of the diff has nothing open, and the head being merged is the
  commit all of that ran on. What could not be tested (a measurement on the shared GPU) is said
  in the PR and waits for the owner. Never auto-merge (`--auto`) or `--admin`, never push to
  `main`, never tag, release or deploy: hand the owner the command.
- Commit messages: plain sentences with a lowercase area first, as in the log
  (`plan: six smaller models measured with quality, ...`). No conventional-commit prefixes, no
  emoji, no AI attribution lines.
- CI runs on GitHub's hosted runners (`.github/workflows/ci.yml`): this repository is public, so
  never point it at the owner's runners. CI runs the offline checks only, never a model download,
  a `llama-server` start or a measurement.
- Secrets (`.env`, API keys, Hugging Face tokens) are never read, printed or committed.
- Small diffs: don't restyle what you didn't change. Not sure? Ask, with one proposal.
- **Changelog and releases.** `CHANGELOG.md` follows Keep a Changelog. A change users get has its
  line under `## [Unreleased]`, added in one Markdown-only changelog PR after the code PRs merge
  (one per batch; CI-, test- and internal-docs-only changes skip it). A release, only when a
  maintainer asks, is a prep PR that moves those lines under `## [X.Y.Z] - YYYY-MM-DD`, leaves
  Unreleased empty, updates the compare links and every place naming the version, and says "Part
  of #N", never a closing keyword; after it merges with CI green, a maintainer tags `vX.Y.Z` on that
  merge commit and the GitHub release notes are that section.
