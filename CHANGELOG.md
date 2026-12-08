# Changelog

All notable changes to this project are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- `scripts/serve.sh` can keep a prompt's KV cache on disk: set `SLOT_DIR` to a folder and the
  server saves and restores slots there (with `--swa-full`, which sliding-window models need to
  reuse a restored cache). `scripts/kv_slots.py` warms a prompt prefix into a slot, saves it, and
  restores it after a restart or a model switch.
- `scripts/kv_slots.py restore --longest PROMPT_FILE` restores the longest saved prefix that a
  prompt starts with, and exits 3 when none matches so the prompt can be sent without a cache.

[Unreleased]: https://github.com/cristiangirlea/inference/commits/main
