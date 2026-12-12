# Linux vLLM profile

This is a candidate for an authorized Linux test host. The checker has been exercised against
offline loopback fixtures. The model pair, GPU sizing and performance still need a live run.
The host runs two vLLM instances so clients can choose the chat and embedding endpoints independently.

## Candidate setup

Use Linux x86-64, Python 3.12 and an NVIDIA Ampere or newer GPU with a driver that supports the
CUDA 13.0 wheels. Budget a dedicated 16 GiB GPU, 16 GiB of host RAM and 30 GB of free disk for the
environment, kernels and models. These are starting allocations. FP16 chat weights alone take about
3 GiB. Runtime buffers, activations and the KV cache also use memory. The two example launches
reserve 60% and 20% of device memory and bound the context and concurrent sequences. Measure actual
headroom before trying a smaller device or a larger workload.
[vLLM 0.35.0 GPU installation](https://docs.vllm.ai/en/v0.35.0/getting_started/installation/gpu/)

Use a fresh environment on the test host. Model and tokenizer revisions are pinned together in the
launch commands below. The package and model downloads are setup steps for the hardware run.

```bash
uv venv --python 3.12 .venv-vllm
source .venv-vllm/bin/activate
uv pip install 'vllm==0.35.0' --torch-backend=cu130
vllm download-kernels
```

Use these shell settings in each terminal, including the terminal that runs the check. Set `GPU_DEVICE`
to the selected GPU index or UUID if it differs from the example. The example uses Qwen2.5's Hermes
tool template and BGE Small's 384-dimensional embeddings.
[Tool calling](https://docs.vllm.ai/en/v0.35.0/features/tool_calling/) ·
[Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) ·
[BGE checkpoint](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a) ·
[BGE model card](https://huggingface.co/BAAI/bge-small-en-v1.5/blob/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/README.md)

```bash
GPU_DEVICE=0
BIND_HOST=127.0.0.1
CHAT_PORT=8000
EMBED_PORT=8001
CHAT_MODEL=Qwen/Qwen2.5-1.5B-Instruct
CHAT_REV=989aa7980e4cf806f80c7fef2b1adb7bc71aa306
EMBED_MODEL=BAAI/bge-small-en-v1.5
EMBED_REV=5c38ec7c405ec4b44b94cc5a9bb96e735b38267a
```

Start chat in one foreground terminal with `.venv-vllm` active.

```bash
CUDA_VISIBLE_DEVICES="$GPU_DEVICE" vllm serve "$CHAT_MODEL" --host "$BIND_HOST" --port "$CHAT_PORT" \
  --runner generate --revision "$CHAT_REV" --tokenizer-revision "$CHAT_REV" \
  --load-format safetensors --dtype float16 --max-model-len 2048 --max-num-seqs 8 \
  --gpu-memory-utilization 0.60 --enable-auto-tool-choice --tool-call-parser hermes
```

Start embeddings in a second foreground terminal with `.venv-vllm` active. For a second GPU, select it
in that terminal and record the per-device allocation. Stop both foreground servers when the run ends.
[Serving arguments](https://docs.vllm.ai/en/v0.35.0/cli/serve/)

```bash
CUDA_VISIBLE_DEVICES="$GPU_DEVICE" vllm serve "$EMBED_MODEL" --host "$BIND_HOST" --port "$EMBED_PORT" \
  --runner pooling --revision "$EMBED_REV" --tokenizer-revision "$EMBED_REV" \
  --load-format safetensors --dtype float16 --max-model-len 512 --max-num-seqs 32 \
  --gpu-memory-utilization 0.20
```

## Check the endpoints

From the repository root, after both servers are ready, run the standard-library checker.
For a protected endpoint, set its `PROFILE_CHAT_API_KEY` or `PROFILE_EMBEDDING_API_KEY` in the
environment. For remote keyed endpoints use HTTPS with a trusted certificate or connect via a local
SSH forward. Specify the exact model ID the API returns, including any `--served-model-name` alias.

```bash
CHAT_BASE="http://$BIND_HOST:$CHAT_PORT"
EMBED_BASE="http://$BIND_HOST:$EMBED_PORT"
python scripts/check_profile.py --chat-url "$CHAT_BASE/v1" --chat-model "$CHAT_MODEL" \
  --embedding-url "$EMBED_BASE/v1" --embedding-model "$EMBED_MODEL" --embedding-dimensions 384
```

The JSON Lines output records a non-streaming wall time in milliseconds for each attempted check.
It covers a text reply, an automatic fixture tool call, a second completion that uses the fixture
result, and one embedding with the expected number of finite values. Each response must identify
the requested model. Verify the actual model revisions from the server launch record. The process
exits `0` when all checks pass, `1` for failures, `2` for invalid configuration and `130` on Ctrl+C.
`--timeout` sets the socket timeout in seconds. A failed tool call skips its dependent result check.
Ctrl+C closes the active connection and stops the check. The checker sends requests directly to the
configured endpoints without redirects or fallback.

## Collect hardware evidence

1. Record the date, Linux and kernel versions, CPU and RAM, GPU model and driver (`nvidia-smi`),
   Python version and `uv pip freeze`. Save both launch commands, model revisions and startup logs.
   Record used device memory before launch and after both services are ready. Keep credentials and
   private host identifiers out of shared evidence.
2. Record startup time from launch to readiness. Run the check once after a fresh start with
   weights already cached, then repeat against the same warm processes. Retain the raw timings
   and count passes and failures. Any tool-call failure needs its own record alongside the model
   and template revision.
3. Use a fixed synthetic chat load and input lengths at chosen concurrency levels. Run it with
   the embedding endpoint idle and again while sending a fixed batch of synthetic documents for
   indexing. Record input and output lengths, batch size, rate and run duration. Report chat
   latency percentiles, output tokens/s and embedding documents/s. Save each endpoint's `/metrics`
   before and after each window. Report chat queue latency with
   `vllm:request_queue_time_seconds` and sample peak GPU memory with `nvidia-smi`. Record unavailable
   metrics as such and report host memory separately.
   [vLLM production metrics](https://docs.vllm.ai/en/v0.35.0/usage/metrics/)
4. To test removing GPU contention, repeat the mixed load with the same embedding checkpoint on a
   separate CPU endpoint. Use the pinned runtime's CPU build and record the CPU type, thread count,
   dtype, memory and any other differences. Pass that URL explicitly to the check and record it as
   a separate run. [vLLM CPU installation](https://docs.vllm.ai/en/v0.35.0/getting_started/installation/cpu/)

Keep the run record with the measured host and configurations. Update the profile's evidence once
there is a live result.
