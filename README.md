# inference

**Problem.** Keeping a local model loaded uses memory even when none of your tools are using it.

**Who it’s for.** Developers running their own models for agents, evaluation, or experimentation.

**When to use it.** Point compatible clients at one loopback endpoint. The launcher starts a configured model on request and unloads idle processes so they do not keep holding RAM or VRAM.

Self-hosted model serving for [hrn](https://github.com/cristiangirlea/harness): the serving
stack, model and quantization choices, and the measurements behind them. hrn reaches a model
here through a standard HTTP API, so the harness never depends on how it is served: the
OpenAI-compatible `/v1` endpoints, and the Anthropic-style `POST /v1/messages` that hrn's `api`
backend uses (`ANTHROPIC_BASE_URL=http://127.0.0.1:8081`). Both come from llama.cpp's
`llama-server`; `/v1/messages` needs a recent build (b11321, the one PLAN.md measures with, has it).

`llama-server` here checks no API key and listens on loopback only. A client that requires a key
gets a dummy value, never a real one: nothing here needs it, and it would go to whatever listens
on the port.

[PLAN.md](PLAN.md) records the serving decisions and the measurements behind them.

## Release status

Run from a source checkout; there is no GitHub release yet. Bring your own
`llama-server` executable and model files. The defaults below describe the Windows-oriented
setup. For a Linux vLLM host, start with the [profile checklist](docs/vllm-profile.md).
To check the launcher logic without loading models, run `python -B -m unittest discover -s tests`
from the repository root.

## Running a model: on demand, stopped when idle

`scripts/ondemand.py` starts local models on demand. It keeps a small front door
on `http://127.0.0.1:8081` (where clients already point: the OpenAI-compatible `/v1` endpoints
and the Anthropic-style `/v1/messages`). A request starts the model it names (`"model"` in the
body, one of the names in [models.json](models.json)) with `llama-server`, waits until it is
healthy, then answers. After 10 idle minutes the model's `llama-server` exits and frees its VRAM
and RAM. One model is loaded at a time: a request for another stops the idle one first, or waits
until the busy one has answered. A request with no model named goes to the loaded model, or the
default. Only a request that sends something (a POST) loads a model: a GET goes to the loaded
model, and gets a 503 when none is.

```bash
python scripts/ondemand.py serve              # the front door in the foreground (Ctrl+C stops it and its model)
python scripts/ondemand.py start gpt-oss-20b  # load a model now; starts the front door in the background if needed
python scripts/ondemand.py status             # what is loaded, idle for how long (exit 3: no front door)
python scripts/ondemand.py stop               # stop every loaded model, after the requests in flight
python scripts/ondemand.py stop gpt-oss-20b   # stop one
```

Settings, as flags before the command or in the environment: `--idle-minutes`
(`ONDEMAND_IDLE_MINUTES`, default 10), `--start-timeout` (seconds to load, default 300),
`--max-models` (`ONDEMAND_MAX_MODELS`, default 1),
`--port` (`ONDEMAND_PORT`, 8081), `--config` (`ONDEMAND_CONFIG`, `models.json`),
`--llama-server` (`LLAMA_SERVER`, `.bin/vulkan/llama-server.exe`), `--models-dir`
(`MODELS_DIR`, `.models`), `--log-dir` (`ONDEMAND_LOG_DIR`, `.logs`: one log per model).
Both timeouts must be positive and finite when expressed in seconds.

The front door and every model it starts listen on loopback only, and it refuses requests from web
pages (an `Origin`, `Sec-Fetch-Site` or `Host` that is not loopback). It stops only the `llama-server` processes it started; on Windows they
end with it, however it ends.

Sessions, evals and scripts send their requests here and never start `llama-server` by hand. A
measurement needs a server of its own, with nothing between it and the client: `throughput.py`,
`kv_slots.py` (a saved slot needs `SLOT_DIR`, and an idle stop or a switch would drop the slot it
warmed) and `bench sweep`. Run it on another port in the foreground (`PORT=8085 scripts/serve.sh`,
then `python scripts/throughput.py http://127.0.0.1:8085` or `kv_slots.py --url
http://127.0.0.1:8085`), and stop it when the run ends, pass or fail.

## Checking a Linux vLLM profile

Run `python scripts/check_profile.py --help` to see the inputs for the opt-in check. It
probes explicit chat and embedding endpoints with synthetic data. See the [Linux vLLM
profile](docs/vllm-profile.md) for a pinned setup and the hardware measurement procedure.

## Ollama: only when asked (the owner's steps)

Ollama is installed under `%LOCALAPPDATA%\AMD\AI_Bundle\Ollama` and keeps its own
server and models in memory. On 2026-12-10 it had no startup entry, service or scheduled task
and was not running. To keep it that way:

1. Check it does not start at login: Settings > Apps > Startup (or Task Manager > Startup apps):
   if "Ollama" is listed, switch it off. Also look in `shell:startup` (Win+R) for an
   `Ollama.lnk` and delete it. An Ollama update can add it back; check after updating.
2. Set how long it keeps an idle model loaded, so the choice is written down rather than left
   to its default (5 minutes; a request can still ask for longer). In PowerShell:

   ```powershell
   [Environment]::SetEnvironmentVariable('OLLAMA_KEEP_ALIVE', '5m', 'User')
   ```

   Then quit Ollama (its tray icon > Quit) so the next start reads it.
3. Start it only when you want it: run `ollama app.exe` from that folder (or `ollama serve`),
   and quit it from the tray icon when done. Its server keeps running after its models unload.
