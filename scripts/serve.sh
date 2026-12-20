#!/usr/bin/env bash
# Serves the Phase 1 model on this PC with the settings measured in PLAN.md (Phase 1).
# Expects llama.cpp's Windows Vulkan build unpacked in .bin/vulkan and the model in .models/
# (both git-ignored); /v1/messages needs a recent build (b11321, the one PLAN.md measures with, has it).
# Endpoints on http://127.0.0.1:${PORT:-8081}: the OpenAI-compatible /v1 and the Anthropic-style
# POST /v1/messages. Everyday clients (hrn's api backend, ANTHROPIC_BASE_URL=http://127.0.0.1:8081)
# use the front door below instead. No API key is checked: a client that requires one gets a dummy
# key, never a real one. Loopback only: a --host argument is refused.
# For everyday use, scripts/ondemand.py starts this same launch (models.json, gemma4-26b-a4b) on
# demand and stops it when idle; this script is for measurements, on another port while the front
# door holds 8081 (PORT=8085; 8082 is kv_slots.py's embedding server).
#
#   -dev Vulkan0       the RX 7900 XT; Vulkan1 is the CPU's integrated GPU
#   --n-cpu-moe 8      8 expert layers on the CPU: the rest fits the ~13 GiB of VRAM the desktop
#                      leaves free, so nothing spills into shared memory
#   --parallel 4       4 slots of 8k context each; 4 concurrent requests double total throughput
#   -ctk/-ctv q8_0     KV cache at 8 bits, half the VRAM of f16
#
# Opt-in, off by default (PLAN.md, "KV cache on disk"):
#   SLOT_DIR=<folder>  a folder of its own, where scripts/kv_slots.py saves a slot's KV cache and
#                      restores it after a restart (--slot-save-path). Adds --swa-full, without which a
#                      sliding-window model such as Gemma 4 recomputes a restored prompt; it costs
#                      VRAM not yet measured on this card. .slots/ in the checkout is git-ignored.
set -euo pipefail
for arg in "$@"; do
  case "$arg" in
    --host|--host=*)
      echo "serve.sh: --host is refused: the server checks no API key, so it stays on 127.0.0.1" >&2
      exit 2 ;;
  esac
done
root="$(cd "$(dirname "$0")/.." && pwd)"
slot_args=()
if [ -n "${SLOT_DIR:-}" ]; then
  mkdir -p -- "$SLOT_DIR"
  slot_args=(--slot-save-path "$SLOT_DIR" --swa-full)
fi
exec "$root/.bin/vulkan/llama-server.exe" \
  -m "$root/.models/gemma-4-26B-A4B-it-Q4_0.gguf" \
  -dev Vulkan0 -ngl 99 --n-cpu-moe "${N_CPU_MOE:-8}" -fa on -t 16 \
  -c 32768 --parallel 4 -ctk q8_0 -ctv q8_0 \
  --host 127.0.0.1 --port "${PORT:-8081}" ${slot_args[@]+"${slot_args[@]}"} "$@"
