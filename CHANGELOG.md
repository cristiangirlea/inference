# Changelog

All notable changes to this project are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- `scripts/ondemand.py` is a front door on `127.0.0.1:8081` that starts the model a request names
  (`models.json`), stops it after 10 idle minutes and keeps one loaded at a time, with `serve`,
  `start`, `stop` and `status` commands.
- `scripts/serve.sh` can keep a prompt's KV cache on disk: set `SLOT_DIR` to a folder and the
  server saves and restores slots there (with `--swa-full`, which sliding-window models need to
  reuse a restored cache). `scripts/kv_slots.py` warms a prompt prefix into a slot, saves it, and
  restores it after a restart or a model switch.
- `scripts/kv_slots.py restore --longest PROMPT_FILE` restores the longest saved prefix that a
  prompt starts with, and exits 3 when none matches so the prompt can be sent without a cache.
- `scripts/kv_slots.py route TASK_FILE --out PROMPT_FILE` picks the saved prefix closest to a task
  by embedding (an OpenAI-compatible embedding server at `--embed-url`, default `$EMBED_URL`),
  restores it and writes the prompt to send: the prefix as warmed, the chunks sorted, then the
  task. `warm --describe TEXT` keeps what `route` needs next to the saved cache. With no prefix
  at or above `--min-similarity` (0.62), it exits 3 and writes the prompt to send without a cache.
- `scripts/kv_slots.py warm` and `route` take `--embed-model` (default `$EMBED_MODEL`) for an
  embedding server that needs the model named in each request.
- `scripts/check_profile.py` checks chat, tool calls and embedding dimensions on independently
  configured endpoints and reports timings and failures.

### Fixed

- Interrupting an on-demand model start now stops the child process and lets waiting stop or
  shutdown requests finish.
- `scripts/ondemand.py` rejects idle and startup timeouts that are not positive and finite in
  seconds. An explicit `--idle-minutes` now overrides a malformed `ONDEMAND_IDLE_MINUTES` value.

### Security

- `scripts/serve.sh` refuses a `--host` argument: its server checks no API key, so it stays on
  `127.0.0.1`.

[Unreleased]: https://github.com/cristiangirlea/inference/commits/main
