# inference: self-hosted model serving for hrn

This file is the work queue for the `inference` repository. Written 2026-09-30. Nothing here
is built yet, on purpose: the first phase answers questions that decide everything after it.

## Why this repository exists

hrn runs on hosted models today: Claude through the API or Claude Code, and Codex. That is
the right default. A local model earns its place only for work where one of these matters
more than quality: cost at volume (evals repeated nightly, bulk classification), data that
must not leave the machine, or availability when a provider is down or a subscription limit
is reached. This repository is where serving such a model lives, so the harness never has to
know how a model is served, only where its endpoint is.

## Boundaries

- **Inside this repository:** the serving stack, model choices and their quantization,
  launch configuration, deployment manifests for the local cluster, and the measurements
  that justify each choice.
- **Not here:** the agent loop, tools, budgets and records (hrn); the cluster itself
  (`infra`); eval suites (`hrn-evals`, which gains a local-model variant once a model runs).
- **Contract with hrn:** an OpenAI-compatible HTTP endpoint. opencode already speaks it, so
  hrn can use a local model through its opencode backend with no harness change; a native
  hrn backend comes only if that path proves too limited.

## Phase 0: facts first (no code)

Answer and record here:

1. Which machine serves, and which GPU and how much VRAM. The model size and the
   quantization follow from that. AMD cards need ROCm, and ROCm under WSL on Windows is
   limited, so a Linux host is the likely target.
2. Which workloads move off hosted models, with their current monthly cost from
   `hrn report`, so the saving can be compared with the hardware and power it takes.
3. The quality floor: which `hrn-evals` suites a local model must pass before it is used
   for anything.

### Phase 0 answers (2026-10-01)

1. **This PC serves.** AMD Radeon RX 7900 XT (gfx1100, 20 GiB VRAM), Ryzen 9 9950X (16 cores),
   64 GB RAM, Windows 11, driver 32.0.31041. **The desktop already holds about 6.6 GiB of that
   VRAM** with no model loaded (compositor, Chrome, Parsec, Discord, Steam), so about 13 GiB is
   really free. Every sizing decision below starts from 13, not 20.
   - Vulkan (`llama-b11321-bin-win-vulkan-x64`) sees the card and works natively on Windows.
   - ROCm for Windows (`llama-b11321-bin-win-rocm-10.0-x64`) lists **no devices**, with its
     bundled HIP runtime and with the driver's own (10.0.3679). gfx1100 is compiled in, so the
     cause is the runtime and driver pairing, not the target. Not pursued: Vulkan is good enough
     (below), and ROCm belongs with a Linux host if one comes.
   - Vulkan also lists the CPU's integrated GPU (`Vulkan1`). Always pass `-dev Vulkan0`, or the
     model may be split onto the iGPU.
2. **First workload: `datagen`** (bulk synthetic data for evals and fixtures). There is no
   hosted API key yet, so there is no monthly cost to compare against; the saving is "possible
   at all" against "not possible".
3. **Quality floor:** still open. It needs an `hrn-evals` variant that points at this endpoint
   (through hrn's opencode backend), and a datagen calibration set (datagen P2).

## Phase 1: one model, measured

- Serve one model with an OpenAI-compatible server: `llama.cpp`'s `llama-server` for GGUF
  quantizations (simplest, runs on ROCm, Vulkan and CPU), or vLLM where the hardware
  supports it (continuous batching and paged attention for throughput when several agents
  call at once).
- Measure, and write the numbers here: time to first token (prefill) and tokens per second
  (decode) at the context lengths hrn uses, memory at load and under load, and the
  `hrn-evals` pass rates next to the hosted models.
- Compare two quantizations of the same model (for example Q8_0 against Q4_K_M) on the same
  suites. A quantization is accepted only when the suite results say the quality loss does
  not matter for the workload; tool-calling and structured-output tasks usually suffer
  first.

### Phase 1 measurements (2026-10-01)

Model: `ggml-org/gemma-4-26B-A4B-it-GGUF`, file `gemma-4-26B-A4B-it-Q4_0.gguf` (13.6 GiB,
Apache-2.0, mixture of experts with about 4B parameters active per token, SHA-256 in
`.models/SHA256SUMS`). llama.cpp build b11321, Vulkan. Launch: `scripts/serve.sh`.
Throughput: `scripts/throughput.py` (fixed 256-token completions, `ignore_eos`).

**Everything on the GPU spills.** 13.6 GiB of weights into about 13 GiB free: Windows pages the
rest into shared system memory (observed 6.1 GiB shared), and every token then reads it over
PCIe. Moving some expert layers to the CPU on purpose (`--n-cpu-moe`) is much faster than
letting the driver spill at random:

`llama-bench`, prefill 2048 tokens / decode 128, flash attention on, 16 threads:

| expert layers on CPU | prefill t/s | decode t/s |
|---:|---:|---:|
| 0 (all on GPU, spilling) | 286 | 45.5 |
| 4 | 312 | 70.3 |
| 5 | 289 | 66.8 |
| **6** | **1055** | **65.0** |
| 8 | 909 | 58.1 |
| 12 | 675 | 48.2 |
| 18 | 512 | 38.1 |

Below 6 the prefill buffers still spill (the cliff between 5 and 6). The server also holds the
KV cache, so its best value is higher. `llama-server`, 4 slots, 32k context (8k per slot), KV
cache q8_0:

| expert layers on CPU | 1 request, t/s | 4 concurrent, total t/s | VRAM dedicated / shared |
|---:|---:|---:|---|
| 0, f16 KV, 64k context (first try) | 30.5 | 64.2 | 19.0 / 6.1 GiB (spilling) |
| 6 | 43.7 | 82.6 | n/a |
| **8** | **44–51** | **97–114** | 18.5 / 2.5 GiB (2.5 is the desktop's own) |
| 10 | 40.4 | 85.5 | 17.8 / 2.5 GiB |
| 12 | 42.8 | 81.8 | 17.1 / 2.5 GiB |

**Chosen: `--n-cpu-moe 8`, 4 slots, q8_0 KV.** Four concurrent requests give about twice the
total throughput of one; 8 concurrent gain nothing more with 4 slots. These numbers move with
whatever else is using the GPU: Parsec streaming this desktop showed about 19% video-encode
load during the runs, and closing the browser frees about 1.6 GiB.

What that means for `datagen`: a QA record of about 150 output tokens at about 100 t/s total is
roughly 0.6 records per second, about 2,000 generated records an hour before filtering.

Behaviour that clients must know:

- **Gemma 4 thinks before answering.** With a 400-token limit, a structured-output request
  came back with empty content: the whole budget went to reasoning (`finish_reason: length`).
  Send `"chat_template_kwargs": {"enable_thinking": false}` for generation work, or give a
  budget that covers the reasoning.
- **JSON Schema output works** (`response_format` with `json_schema`): valid, schema-shaped
  output on every try.
- **Same seed, same output** was observed for two sequential identical requests. It is not
  promised under concurrency: requests batched together can change the numerics. Clients that
  need reproducibility (datagen) should rely on their own cache, not on the seed.

### Phase 1, continued: six smaller models and quality (2026-10-01)

Measured by `bench sweep` (cristiangirlea/llm-agent-benchmark), whose
`sweeps/local-7900xt.json` now holds the launch settings for every model; `scripts/serve.sh`
stays the Gemma 4 26B launch measured above. Every model: 4 slots of 24k context, q8_0 KV cache.
Quality is `hrn-evals` (7 tasks, 3 attempts each) through hrn's api backend against this server,
next to Claude Sonnet and Codex through their CLIs. Full table and failure analysis:
`docs/results/2026-10-01.md` in llm-agent-benchmark.

| model (file) | GiB | CPU expert layers | decode t/s | total t/s ×4 | passed |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-4B Q4_K_M | 2.6 | 0 | 124 | 303 | 14/21 |
| Gemma 4 E4B Q4_0 | 4.3 | 0 | 95 | 304 | 19/21 |
| Granite 4.2 8B Q4_K_M | 5.0 | 0 | 82 | 257 | 20/21 |
| Qwen3.5-9B Q4_K_M | 5.3 | 0 | 83 | 226 | 19/21 |
| **Ornith-1.5-9B Q4_K_M** | 5.4 | 0 | 101 | 279 | **21/21** |
| **gpt-oss-20b MXFP4** | 11.3 | 0 | **164** | 288 | 20/21 |
| Gemma 4 26B-A4B Q4_0 | 13.6 | 12 | 43 | 96 | 20/21 |
| *Claude Sonnet (CLI)* | | | | | *20/21* |
| *Codex (CLI)* | | | | | *21/21* |

All seven files are listed with their SHA-256 in `.models/SHA256SUMS` (git-ignored, beside the
files). Gemma 4 26B runs 12 layers on the CPU here, not the 8 measured best above, because 24k of
context per slot needs more VRAM than 8k.

**gpt-oss-20b: offload only what does not fit.** The sweep first ran it with 8 expert layers on
the CPU by analogy with Gemma 4 26B: 45 t/s. It fits on the GPU entirely, and every layer moved
off costs speed (`llama-bench`, prefill 2048 / decode 128):

| expert layers on CPU | prefill t/s | decode t/s |
|---:|---:|---:|
| **0** | **3399** | **157.7** |
| 2 | 1796 | 49.9 |
| 4 | 1217 | 42.6 |
| 8 | 770 | 35.2 |
| 12 | 673 | 31.5 |

As a server with 4 slots and 96k context: 168 t/s for one request, 305 t/s total for four, 18.4
GiB dedicated, shared memory at the desktop's own 2.5 GiB. The rule for this card: measure first
with nothing on the CPU; move expert layers off only when shared memory grows past the baseline.

**What it means for the workloads.** For agent work, a 9B fine-tune (Ornith) matched the hosted
agents on these small tasks at about 100 t/s, and gpt-oss-20b is the fastest model that still
passes nearly everything. The larger Gemma 4 26B gained nothing here and is the slowest, because it
does not fit. The tasks are small, though; a harder suite is what would show whether the larger
models earn their cost.

Not measured yet: Q8_0 against Q4_0 for the same model, harder suites (multi-file changes,
longer contexts), and a judge model from another family for datagen (planned: Qwen3.6-35B-A3B,
20.4 GiB at Q4_K_M, so part of it on the CPU).

### KV cache on disk (2026-12-07)

An agent sends the same long prefix (instructions, tools, the files it reads first) on every
task, and the server processes it again after every restart or model switch. llama-server can
save a slot's KV cache to a file and load it back (`--slot-save-path`, `POST
/slots/{id}?action=save|restore|erase`), so that work becomes a file read.

Measured on a second machine, because the RX 7900 XT was busy: RTX 5080 Laptop GPU (16 GiB),
llama.cpp b11321 CUDA build, `-ngl 99 -fa on -ctk q8_0 -ctv q8_0 --jinja -t 8 -c 131072
--parallel 2 --slot-save-path <folder>` (2 slots of 64k), the same gpt-oss-20b MXFP4 and
Ornith-1.5-9B Q4_K_M files as above (SHA-256 checked). The prompt: about 95 KB of Python source
(24,076 tokens for gpt-oss, 25,413 for Ornith), then a short question; the requests are the ones
`scripts/kv_slots.py` sends. VRAM is `nvidia-smi` for the whole GPU, which ran nothing else.

| q8_0 KV | gpt-oss-20b | Ornith-1.5-9B |
|---|---:|---:|
| VRAM | 12.9 GiB (14.5 with `--swa-full`) | 7.8 GiB |
| Prompt, cold | 5.5 s | 9.1 s |
| Next question, cache in memory | 12 tokens, 0.4 s | 13 tokens, 0.6 s |
| Cache file | 317 MB | 496 MB |
| Save / restore | 0.6 s / 0.4 s | 1.0 s / 0.6 s |
| Next question after a restore | 11 tokens, 0.5 s (`--swa-full`) | 15 tokens, 0.6 s (clean cut) |

Across a model switch: Ornith's cache saved, gpt-oss loaded and used, Ornith loaded again (10 s),
its file restored in 0.7 s, then the question processed 12 tokens in 0.67 s instead of 9.4 s.

**Two traps decide whether a restored cache is reused at all.** Without them the restore
succeeds and the next request still processes the whole prompt:

- Sliding-window attention (gpt-oss, Gemma 4) keeps only the window unless the server runs with
  `--swa-full`; without it gpt-oss processed all 24,073 tokens after a restore. `--swa-full`
  costs VRAM: +1.6 GiB for gpt-oss at 2 × 64k.
- Recurrent layers (Ornith, which is Qwen3.5-based) cannot roll back even one token, so the saved
  prefix must end exactly where the next request's new text starts, on a token boundary the
  following text does not extend. Saved after a request that ended "Answer: ...", or cut on a
  newline that the next text continues, Ornith processed the whole prompt again (25,425 and
  25,428 tokens); cut after
  `Question:` with the next text starting with a space, it processed 15.

**4-bit KV** (`-ctk q4_0 -ctv q4_0`, same runs, both with `--swa-full`): gpt-oss 14.5 → 13.0 GiB,
Ornith 7.8 → 6.8 GiB; cache files 317 → 168 MB and 496 → 288 MB (Ornith's recurrent state is not
quantized, so its file shrinks less). Prompt, save and restore times unchanged within noise, and
restored caches are still reused. Quality is not measured: the 32-token answers were too short to
compare.

**In this repository:** `SLOT_DIR=<folder> bash scripts/serve.sh` adds `--slot-save-path` and
`--swa-full` (off by default; use a folder of its own, a save replaces a file of the same name;
`.slots/` is git-ignored). `python scripts/kv_slots.py warm NAME PREFIX_FILE` processes a prefix
file in slot 0 and saves it, on a server no client is using yet (a best-effort check reports a
saved token count that differs from the warmed one); `restore NAME` loads it back after a restart,
and `--slot N` picks another slot. A client then sends `id_slot` with a prompt that starts with
exactly that text. The prefix must fit one slot: the measurements above used 64k per slot, while the
Gemma 4 26B launch has 8k.

When a folder holds several saved prefixes, `restore --longest PROMPT_FILE` picks one: it tokenizes
the whole prompt through the server (with special tokens, as `/completion` does), reads the token
list at the start of each `.bin` file in `--dir` (default `SLOT_DIR`, so it runs on the server's
machine), and restores the longest file whose tokens all begin the prompt's; exit 3 when none does,
so the caller sends the prompt cold. Only the headers are read, a few bytes per token. A saved
prefix matches only if the prompt's tokens split at the same place, so end it where the new text
starts a token (a newline before the question). Keep one model's files per folder: the files do not
record the model, so another model with the same tokenizer could match and restore a cache that is
not its own.

### KV cache on disk with the Gemma 4 26B launch (2026-12-08)

`scripts/serve.sh` itself, unchanged except `-dev Vulkan1` passed last, on the same laptop: the
llama.cpp b11321 **Vulkan** build copied from `.bin/vulkan`, `gemma-4-26B-A4B-it-Q4_0.gguf`
(SHA-256 matches `SHA256SUMS`), so 4 slots of 8k, q8_0 KV, 8 expert layers on the CPU. On that
machine Vulkan0 is the integrated GPU. The prefix: this repository's `AGENTS.md` and `PLAN.md`
(6,273 tokens), then a 23-token question; `scripts/kv_slots.py` for the slot steps, VRAM from
`nvidia-smi`, shared GPU memory from the `GPU Adapter Memory` counters; the GPU ran nothing else.

| | default launch | `SLOT_DIR` set (adds `--swa-full`) |
|---|---:|---:|
| VRAM | 11.8 GiB | 14.5 GiB (+2.7 GiB) |
| Shared GPU memory | 1.7 GiB | 1.7 GiB |
| Cold prompt | prefix + question, 6,296 tokens, 6.4 s | `warm`, prefix only, 6,273 tokens, 5.9 s |
| Save / restore | n/a (HTTP 501, the script says to set `SLOT_DIR`) | 0.09 s / 0.05 s, 180 MB |
| Question after a restore | n/a | 23 tokens, 0.77 s |
| Question after a server restart and a restore | n/a | 23 tokens, 0.54 s (restore 0.10 s) |

The trap holds for Gemma 4 (`gemma4.attention.sliding_window` is 1024 in the file): started with
`--slot-save-path` but without `--swa-full`, the restore succeeded and the question still processed
all 6,296 tokens (5.0 s). `kv_slots.py --slot 4` on this 4-slot server was refused before any change.
The first cold run, right after the model file was copied to that machine, took 26 s; the table is
the second run.

The answers differed at temperature 0: every fully processed prompt answered "8 expert layers"
(right, `--n-cpu-moe 8`), and every prompt answered from a reused cache answered "12": the cache
kept in memory on the default launch, the restore on the same server and the restore after a
restart alike. So a disk restore behaves like ordinary prompt caching, and reusing a q8_0 cache can
change a greedy answer.

What it means for the RX 7900 XT: the default launch fits its ~13 GiB free, but `--swa-full` adds
about 2.7 GiB for 4 × 8k, so with `SLOT_DIR` the card will likely need more expert layers on the CPU
(`N_CPU_MOE`) to stay out of shared memory. Not measured yet there: that VRAM figure and the
`N_CPU_MOE` it needs, restore times from its disk, answer quality after a reused cache and 4-bit KV
quality on a real suite, and the largest context that fits at 4 bits.

`restore --longest`, same launch with `SLOT_DIR`, same day: two files saved, the first half of the
prefix (cut after a newline, 2,803 tokens) and the whole of it (6,273). Each prompt below ran after
an `erase`. The prefix plus the question picked the 6,273-token file (restore 0.10 s) and then
processed 23 tokens in 0.11 s (6.4 s cold, in the table above); the half plus the question picked
the 2,803-token file and processed 23 tokens; an unrelated 8-token prompt matched nothing (exit 3).

### Routing a task to a saved prefix by embedding (2026-12-08)

`kv_slots.py warm NAME PREFIX_FILE --describe TEXT` also keeps `NAME.txt` (the exact text) and
`NAME.json` (embeddings of the description and of the text in pieces of about 1,500 characters, the
embedding model's name, and the hashes of `NAME.txt` and of the saved tokens) next to `NAME.bin`.
`kv_slots.py route TASK_FILE --out PROMPT_FILE [--chunks CHUNKS]` then:
1. embeds the task (its first piece, for a task longer than one);
2. picks the saved prefix with the best cosine over its embeddings, if that is at least
`--min-similarity`;
3. restores it;
4. writes the prompt to send: the prefix text exactly as warmed, then the chunks sorted by source
and start, then the task.

With no prefix close enough, it exits 3 and writes the prompt without one, to send cold. Before
restoring, it tokenizes the built prompt and refuses a prefix whose saved tokens do not begin it. It
also refuses a prefix that is stale or has no embeddings: embedded by another model, its text edited,
or its cache saved again since it was described. Either way it reports why.

Same laptop and Gemma 4 26B launch with `SLOT_DIR` as above. The embedding server:
- `nomic-embed-text-v1.5.gguf` (GGUF f16, 274 MB, SHA-256
`970aa74c0a90ef7482477cf803618e776e173c007bf957f635f1015bfcfef0e6`, Apache-2.0);
- on the llama.cpp b11321 CUDA build: `--embeddings -c 2048 -b 2048 -ub 2048 -ngl 99`, port 8082;
- the model's own prefixes: `search_document: ` and `search_query: `.

It took 528 MiB of VRAM, 15.4 GiB in all with Gemma. The run used the branch's first version; the
review fixes after it changed the checks and file handling, not the scoring or the prompt layout.

Three prefixes, each ending on a newline:
- this repository's `AGENTS.md` and `PLAN.md` (6,271 tokens);
- the harness repository's `AGENTS.md` and `README.md` (5,303 tokens);
- the PHP-Python bridge repository's `AGENTS.md` (3,338 tokens).

The tasks: eight one-line questions, two per repository and two about nothing in them. Each one ran
after an `erase`.

| | inference | harness | bridge | routed to (bar 0.62) | expected | then processed |
|---|---:|---:|---:|---|---:|---|
| inference 1 (and a 40-line `serve.sh` chunk) | **0.691** | 0.602 | 0.601 | inference | 6,690 − 6,271 = 419 | 419 tokens, 0.58 s |
| inference 2 | **0.770** | 0.583 | 0.595 | inference | 6,294 − 6,271 = 23 | 23 tokens, 0.11 s |
| harness 1 | 0.713 | **0.772** | 0.635 | harness | 5,326 − 5,303 = 23 | 23 tokens |
| harness 2 | 0.617 | 0.586 | 0.592 | none: cold | — | 17 tokens, no prefix |
| bridge 1 | 0.554 | 0.574 | **0.680** | bridge | 3,358 − 3,338 = 20 | 20 tokens |
| bridge 2 | 0.677 | 0.643 | **0.714** | bridge | 3,361 − 3,338 = 23 | 23 tokens |
| unrelated 1 | 0.575 | 0.576 | 0.593 | none: cold | — | 13 tokens |
| unrelated 2 | 0.551 | 0.517 | 0.524 | none: cold | — | 13 tokens |

**Chosen: `--min-similarity` 0.62.** It is the default, measured for this embedding model with its
prefixes. The strongest unrelated match was 0.593, and the weakest correct one 0.680. "harness 2"
asks why a batch gate is stopped after fifteen minutes. The harness files in the prefix do not cover
that, and its best match was the wrong repository (0.617). Below the bar, it went cold rather than
to the wrong cache. A routed prompt processed only what followed the prefix, the chunk and the
question: "expected" is `route`'s own count, prompt tokens minus prefix tokens. A cold 6.3k-token
prefix takes 6.4 s, as in the table above.

**A first run embedded only the one-line descriptions:**
- 5 of the 6 related tasks went to the right repository;
- the strongest unrelated match (0.549) was above the weakest correct one (0.532), so no bar
separated them;
- so `--describe` now also embeds the text in pieces.

**The same first run also showed the boundary rule.** The inference prefix then ended with
"Question:", and a chunk header after it ("# file") changed the last token. `route` refused it
before restoring.

Not measured:
- more than eight tasks;
- another embedding model (it needs its own bar);
- answer quality: these were raw `/completion` prompts to an instruct model, and the answers
rambled;
- the RX 7900 XT, where the embedding server would share the card with the Gemma launch.

### Foundry Local as a second runtime (2026-12-08)

Foundry Local serves ONNX models from its own catalog behind an OpenAI-compatible HTTP server. It
has no slot save or restore, so it could only take the embedding or the chat role, never the KV
cache on disk. Installed as the Python SDK `foundry-local-sdk` 2.5.0 from PyPI, in a venv outside the
repository, with its model cache, settings and logs in the same folder and
`disable_nonessential_telemetry` set. Its CLI could not be installed: the GitHub release behind
`winget install Microsoft.FoundryLocal` returned 404 that day. It takes no launch flags of ours: the
SDK picks the backend and the model's settings itself.

**No GPU backend could be installed on either machine.** The SDK downloads its hardware backends on
first use, and every one either failed to download or failed to start:

| Machine | Backend | What happened |
|---|---|---|
| this PC (RX 7900 XT and the integrated Radeon) | AMD GPU | downloaded; ONNX Runtime refused to register it ("an allocator that is already registered"), alone or with others |
| this PC | WebGPU | download refused (HTTP 403); the Windows backend catalog also lists it as not trusted |
| laptop (RTX 5080 Laptop) | CUDA | download refused (HTTP 403) |
| laptop | TensorRT-RTX | registered, but loading `qwen2.5-7b-instruct-trtrtx-gpu:2` failed: "Error loading onnxruntime-genai-cuda.dll" (not installed; the refused CUDA download is the likely source) |
| laptop | OpenVINO | registered; its catalog variants are the `-openvino-gpu` and `-openvino-npu` builds, for Intel hardware |

So chat speed on a GPU was not measured. With nothing but the CPU, the catalog has 51 models (for
example `qwen2.5-7b` and `gpt-oss-20b`); CPU chat was not measured either.

**Embeddings on the CPU work with `--embed-model`.** Its `/v1/embeddings` refuses a request without a
`model` field (HTTP 400), so `warm` and `route` got `--embed-model` (default `$EMBED_MODEL`). With it,
the reply names the variant, which `NAME.json` records like any other model name. The model:
`qwen3-embedding-0.6b-generic-cpu:1` (495 MB, Apache-2.0, 1,024 values), on the Ryzen 9 9950X.

The routing table above, rebuilt with this model:
- the same three descriptions;
- the prefix texts in the same pieces;
- the same eight tasks;
- documents sent plain, queries with the model's instruction ("Instruct: Given a question about a
software project, retrieve the project documentation that answers it\nQuery: ").

| | inference | harness | bridge | best |
|---|---:|---:|---:|---|
| inference 1 | **0.519** | 0.425 | 0.428 | inference |
| inference 2 | **0.747** | 0.400 | 0.330 | inference |
| harness 1 | 0.535 | **0.669** | 0.479 | harness |
| harness 2 | 0.422 | **0.447** | 0.333 | harness |
| bridge 1 | 0.253 | 0.301 | **0.558** | bridge |
| bridge 2 | 0.407 | 0.371 | **0.638** | bridge |
| unrelated 1 | 0.222 | 0.252 | 0.230 | (none) |
| unrelated 2 | 0.144 | 0.168 | 0.164 | (none) |

- **Separation:** the strongest unrelated match was 0.252, and the weakest correct one 0.447. With
  `nomic-embed-text-v1.5` those were 0.593 and 0.680.
- **"harness 2"** now goes to the right repository; with nomic it went cold.
- **Without the instruction,** "harness 2" went to the wrong one (inference 0.415, harness 0.394).
- **Time per call:** a median 329 ms for a description or a task (19 calls), and 694 ms for a
  1,500-character piece (34 calls), so describing a 20,000-character prefix takes about 10 s. Timed
  by a script around `kv_slots.embed`: the wall time of each `/v1/embeddings` request, one at a
  time.
- **Against nomic on the same CPU:** `nomic-embed-text-v1.5` on llama-server b11321 (`--embeddings
  -dev none -c 2048 -b 2048 -ub 2048`, 16 threads), timed the same way on the same texts with its
  own prefixes, took 24 ms and 101 ms (19 and 34 calls).
  That compares setups, not runtimes: nomic is the smaller model.
- **The bar** was not set for this model: 0.62 would route only three of the six related tasks here.

**Chosen: no role for Foundry Local while its GPU backends cannot be installed.** Without a GPU it
offers nothing llama-server lacks here, and its CPU embeddings were 7 to 14 times slower than nomic's
on llama-server. The better separation may come from the embedding model rather than the runtime;
the comparison changed both, and the machine, at once. Measuring Qwen3-Embedding on llama-server, with
its own bar, would tell them apart.

**The llama.cpp side of the chat comparison (2026-12-09).** This is the baseline that Foundry Local's
TensorRT-RTX build of the same model would be measured against. The run:
- the laptop (RTX 5080 Laptop, 16 GiB) with nothing else on the GPU (12 MiB in use before the
  start);
- the model: Qwen2.5-7B-Instruct `Q4_K_M` in two files, checked against the publisher's SHA-256:
  - `qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf`:
    `dfce12e3862a5283ccfb88221b48480e58745165de856439950d0f22590580db`;
  - `qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf`:
    `539cf93f78e887edea1c04e2d7d8cdaca9d01dae9c9025bcb8accbe29df3d72a`;
- the server: llama-server b11321 CUDA 13 with `-ngl 99 -fa on -c 16384 --parallel 4 --jinja`;
- the tool: a stdlib script outside the repository. It sends one warm-up request, then the requests
  below to `/v1/chat/completions` (non-streaming, temperature 0), and times each by its wall time.
  Load is timed from the process start until `/health` answers, polled every 0.5 s.

| What | Result |
|---|---|
| load | 4.2 s; 5,436 MiB in use once loaded |
| prefill, 2,158 prompt tokens (a one-line instruction and the first 8,000 characters of a prefix text, `max_tokens 1`, median of 3, wall time of the request) | 0.59 s, 3,677 tokens/s |
| decode, 256 tokens, one request at a time (median of 3, wall time including the short prompt) | 97.0 tokens/s |
| decode, 4 requests of 256 tokens at once (wall time of all four) | 265.3 tokens/s in total (1,024 tokens, 3.9 s) |

Foundry Local was tried again in the same run, with the CUDA backend requested before TensorRT-RTX.
The CUDA download was still refused (HTTP 403), and the TensorRT-RTX load still failed without
`onnxruntime-genai-cuda.dll`. So the comparison still has only this side.

Not measured:
- Foundry Local's chat speed on any GPU (no backend would run);
- the AMD backend with the integrated Radeon turned off, the likely cause of its registration
  failure;
- Foundry Local's embeddings on a GPU.

Try again when the backend downloads work.

### Foundry Local on the 7900 XT, tried again (2026-12-19)

Foundry Local's CLI now installs (`winget install Microsoft.FoundryLocal`, 0.14.0; its runtime
2.4.1). The Python SDK `foundry-local-sdk` 2.5.0 (ONNX Runtime 1.32.0, GenAI 0.20.0) was set up
again in a venv outside the repository, with its data, model cache and logs there too. Non-essential
telemetry was off (`disable_nonessential_telemetry`); its log says process info still uploads. The
laptop is gone, so this PC is the only machine.

| Backend | What happened |
|---|---|
| AMD GPU | refused again: "an allocator that is already registered". The CLI's daemon stops at startup when any backend fails ("startup failed at step sdk.eps"), so the CLI cannot serve here; its `config` keys (port, cache directory, idle timeout, log level) and `server start` options offer no way to skip one. |
| WebGPU | now downloads (bundle `webgpu-ep-0.2.1`) and registers. Through the SDK, registering it alone (`download_and_register_eps(["WebGpuExecutionProvider"])`) works. |

**Chat on WebGPU against llama.cpp on Vulkan, same model.** Qwen3.5-9B is in both catalogs (so are
Qwen3.5-4B and gpt-oss-20b); the 9B was picked because `models.json` already serves it here.
- Foundry Local: `qwen3.5-9b-generic-gpu:4` (Apache-2.0), ONNX with 4-bit weights
  (`MatMulNBits`, 4 bits, block size 32, on all 249 weight matrices) and a 2.0 GB unquantized
  embedding table; `text.onnx.data` SHA-256
  `fe639179a1d5a750586804c9a51495ccffdbc8bceaa410d840199d5ad78d3449`. The SDK's defaults: context
  262,144, its web service on a loopback port, no other settings. Loaded in 18-22 s; the card's
  dedicated memory in use was 13.0 GiB after the load (no reading before it).
- llama.cpp: `Qwen3.5-9B-Q4_K_M.gguf` (SHA-256 under "Local models on real repository tasks"
  below), b11321 Vulkan, `models.json`'s `qwen35-9b` launch (`-dev Vulkan0 -ngl 99 -fa on -ctk q8_0
  -ctv q8_0 --jinja -t 16 -c 98304 --parallel 4`) on another port; up in 3 s.
- The tools: `scripts/throughput.py` on llama.cpp (one pass, `/completion` with `ignore_eos`), and
  for both runtimes a stdlib script outside the repository that sends the same story prompt as a
  chat message to `/v1/chat/completions` (Foundry Local has no `/completion`) with `max_tokens`
  256, temperature 0.8 and a seed per request; it does not force 256 tokens, but every request
  returned 256. It sends one warm-up, then three runs at each level, and divides the total
  completion tokens by the wall time of all requests.
- Conditions: the desktop and other sessions running, about 2 GB of RAM free and commit memory
  nearly used up by other programs; no other model server on the card; one server at a time,
  each stopped when its run ended.

| Concurrent requests | llama.cpp Vulkan, chat script | llama.cpp Vulkan, `throughput.py` | Foundry Local WebGPU |
|---:|---:|---:|---:|
| 1 | 80-82 tokens/s | 75 tokens/s | 35-45 tokens/s (two runs) |
| 4 | 208-233 tokens/s in total | 224 tokens/s | the process died, both runs |
| 8 | 203-223 tokens/s in total | 215 tokens/s | not reached |

At 4 concurrent requests Foundry Local's process died with a segmentation fault (exit code 139) in
both runs. The first logged a WebGPU "CommandEncoder is already finished" error; the second logged
`ID3D12Device::CreateHeap` out-of-memory errors first. With memory this short, that failure
belongs to these conditions as much as to the runtime. Right after, llama.cpp's same launch no
longer loaded either ("unable to allocate Vulkan0 buffer", with 6 GiB of the card in use), so prompt
processing was not measured on either side.

**Chosen: still no role for Foundry Local.** Chat: under the same conditions its one working GPU
backend decoded at about half llama.cpp's single-request speed on the same model, and its CLI does
not start while the AMD backend fails. Embeddings: the earlier reason ("while its GPU backends
cannot be installed") no longer holds for WebGPU, but nothing measured here gives it an edge over
llama-server. Not measured: prompt processing; concurrent requests with memory to spare; embeddings
on WebGPU (`qwen3-embedding-0.6b-generic-gpu:1` is in the catalog); the VRAM a small model takes;
the AMD backend with the integrated Radeon turned off (a system setting). What it cannot do here
(no KV cache save or restore, no GGUF, none of our launch flags) is in the section of 2026-12-08
above.

### Starting models on demand (2026-12-10)

On 2026-12-10 the PC ran out of commit memory: sessions had started `llama-server` by hand and
nothing stopped them (an eval server on 8092 idle for hours with 16 GB, another on 8093 with
13.6 GB). Since then `scripts/ondemand.py` is the one way a model runs here: a front door on 8081
that starts the model a request names, stops it after 10 idle minutes and keeps one loaded at a
time (`models.json` holds the launches measured above: `serve.sh`'s for Gemma 4 26B, the sweep's
for the rest). No new measurement: the launches are unchanged, only when they run.

Considered, not chosen: a serving engine for Linux with ROCm and many users at once, which cannot keep
mixture-of-experts layers on the CPU (`--n-cpu-moe`) to fit 35B models in 20 GB; and a pod in the
k3d cluster, which reaches the GPU only through WSL's DirectX bridge and loses the Vulkan speed.

### Local models on real repository tasks (2026-12-09)

How good are the local models' answers on real repository work, beyond the seven small
`hrn-evals` tasks of 2026-10-01? Measured for issue #21 with three models on the 7900 XT,
llama.cpp b13101 (Vulkan, `-dev Vulkan0`).

Method:
- Tasks: eight closed issues whose fix was merged, from public repositories:
  `adanext-os` #169 and #86, `harness` #867, `jobpilot-core` #63, `php-python-ai-bridge` #216
  and #198, `people-index` #9, `tidedesk-keyboard-share` #25. The merged pull request is the
  reference answer.
- Each model got the issue text and the files the fix touched, as they were before it, with one
  fixed instruction (reply with a unified diff, then at most five sentences), through the
  OpenAI-compatible chat endpoint with `max_tokens` 12,000. Nothing else: no repository access,
  no tools, one attempt. Sampling: temperature 0 for both Qwen models; Gemma 4 26B with its
  recommended sampling (temperature 1.0, top_p 0.95, top_k 64).
- Grading: a frontier model, through its CLI, graded the answers blind (model names hidden,
  order shuffled per task) against the reference fix on a 0-3 rubric (3: merge as is or with
  trivial edits; 2: right approach with a real gap; 1: partly right but wrong in an important
  way; 0: unusable, empty or cut off), with one line of reason per answer.
- Two grading rounds. Round 1 graded the three models as above. Round 2 graded Qwen4-35B-A3B
  alone in three setups: the one-shot answer above, an agent run with tools in the repository,
  and a plan-then-implement split.

The answers, grades and per-task outcomes are kept outside this repository by a maintainer's
choice; this section records how they were produced, not what they were.

Model files (SHA-256):

| Model | File | SHA-256 |
|---|---|---|
| Qwen4-35B-A3B `Q4_K_M` | `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` | `3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c` |
| | `Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf` | `5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634` |
| | `Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf` | `70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7` |
| Gemma 4 26B-A4B `Q4_0` | `gemma-4-26B-A4B-it-Q4_0.gguf` | `d208665ab1cd3a69f7a9a4bc59430e8448c8093d9b06334f566ac59d6d504a03` |
| Qwen3.5-9B `Q4_K_M` | `Qwen3.5-9B-Q4_K_M.gguf` | `03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8` |

Launches, from the `llama-server` logs of the runs (VRAM is dedicated GPU memory in use, the
desktop's share included). All three: `-ngl 99 -fa on -ctk q8_0 -ctv q8_0 --parallel 1 --jinja`,
32,768 context, one request at a time.

| Model | CPU expert layers | Loaded in | VRAM before / loaded | Shared memory |
|---|---|---|---|---|
| Qwen4-35B-A3B | `--n-cpu-moe 20` (with 0 it does not load: "unable to allocate Vulkan0 buffer") | 21 s, from disk | not recorded | not recorded |
| Gemma 4 26B-A4B | some, value not recorded | 6 s | 4.9 / 16.8 GiB | 1.3 GiB, unchanged |
| Qwen3.5-9B | none | 5 s | 4.6 / 10.2 GiB | 1.3 GiB, unchanged |

Qwen4-35B-A3B's speed on the card, as the issue asked (a serving measurement, not a quality
result): prompt processing 270-337 tokens/s on prompts of 1.7k-15k tokens (the first, cold
request: 157 tokens/s); decode 30-36 tokens/s, about 33, on one request. Its agent and
plan-then-implement runs used the same flags except `-c 65536`, with the `--n-cpu-moe` value not
recorded: loaded in 9 s with the files cached, VRAM 4.4 / 16.5 GiB, shared memory unchanged at
1.2 GiB. Not measured: 4 requests at once (every run used `--parallel 1`).

What it led to: a plan stage in hrn batches (`cristiangirlea/harness` #1024, done in PR #1026),
where one backend plans the change and writes its tests and another implements it.

## Phase 2: in the cluster

A deployment for the local cluster in `infra` (GPU access, model files on a persistent
volume, a readiness check that sends a real request), and a variant in `hrn-evals` that
points at it.

On this PC, containers in k3d (Docker Desktop, WSL 2) cannot use the 7900 XT, and the Vulkan
path above is a Windows process. Until there is a Linux host, the server stays on Windows and the
cluster reaches it as an external service at `host.k3d.internal:8081`: a Service without a
selector, plus the readiness check. Moving the model into the cluster comes with the Linux host.

## Left out on purpose

Fine-tuning and distillation: without a measured gap that prompting, retrieval and a better
hosted model cannot close, they cost more than they return. Speculative decoding: a
throughput optimisation to reach for after Phase 1's numbers show decode speed is the
bottleneck, not before.
