"""One way to run local models on this PC: start a model on demand, stop it when idle.

`serve` runs a small front door on 127.0.0.1 (port 8081 by default, where clients already point).
A request to it (the OpenAI-compatible /v1 endpoints, the Anthropic-style /v1/messages, anything
llama-server answers) starts the model it names with llama-server on a loopback port of its own,
waits for /health and passes the request on. After --idle-minutes with no request (default 10)
the model's llama-server exits, which frees its VRAM and RAM. At most --max-models (default 1)
are loaded at once: a request for another model stops the idle one first, or waits until the
loaded one has no request in flight.

    python scripts/ondemand.py serve              # the front door, in the foreground
    python scripts/ondemand.py start MODEL        # load MODEL now (starts the front door if needed)
    python scripts/ondemand.py stop [MODEL]       # stop MODEL, or every loaded model
    python scripts/ondemand.py status             # what is loaded, and for how long it has been idle

Models are the entries of models.json (or --config / $ONDEMAND_CONFIG). Settings come from flags
or the environment: ONDEMAND_PORT, ONDEMAND_IDLE_MINUTES, ONDEMAND_MAX_MODELS, LLAMA_SERVER,
MODELS_DIR, ONDEMAND_LOG_DIR. The front door only ever stops the llama-server processes it started.
Standard library only.
"""
import argparse
import contextlib
import http.client
import http.server
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOOPBACK = "127.0.0.1"
DEFAULT_PORT = 8081
DEFAULT_IDLE_MINUTES = 10.0
DEFAULT_BACKEND_PORT = 8180
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
# The front door sets these itself; a models.json entry may not.
RESERVED_ARGS = {"-m", "--model", "--host", "--port", "--api-key", "--api-key-file"}
# Headers that belong to one connection, not to the request or response passed on.
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer",
       "trailers", "transfer-encoding", "upgrade", "host", "content-length"}
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


class OnDemandError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


# ---------------------------------------------------------------- models.json


def load_config(path):
    """{"default": name, "models": {name: {"file": gguf, "args": [...]}}}, checked."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    models = data.get("models")
    if not isinstance(models, dict) or not models:
        raise ValueError(f"{path}: 'models' must name at least one model")
    for name, entry in models.items():
        if not NAME.match(name):
            raise ValueError(f"{path}: model name {name!r} must be letters, digits, '.', '_' or '-'")
        if not isinstance(entry, dict) or not isinstance(entry.get("file"), str) or not entry["file"]:
            raise ValueError(f"{path}: model {name} needs a 'file'")
        args = entry.get("args", [])
        if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
            raise ValueError(f"{path}: model {name}: 'args' must be a list of strings")
        reserved = sorted(RESERVED_ARGS.intersection(a.split("=", 1)[0] for a in args))
        if reserved:
            raise ValueError(f"{path}: model {name}: the front door sets {', '.join(reserved)} itself")
    default = data.get("default")
    if default is not None and default not in models:
        raise ValueError(f"{path}: default {default!r} is not one of the models")
    return {"default": default, "models": models}


# ---------------------------------------------------------------- child processes


class _KillWithParent:
    """Windows: a job object that kills every llama-server we started when this process ends,
    however it ends. Elsewhere the front door stops its models on exit (SIGINT, SIGTERM)."""

    def __init__(self):
        self.job = None
        if os.name != "nt":
            return
        import ctypes
        from ctypes import wintypes

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [(n, ctypes.c_ulonglong) for n in ("r", "w", "o", "rb", "wb", "ob")]

        class BASIC(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class EXTENDED(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", BASIC), ("IoInfo", IO_COUNTERS),
                        ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        job = k32.CreateJobObjectW(None, None)
        info = EXTENDED()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if job and k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
            self.job, self._assign = job, k32.AssignProcessToJobObject
        else:
            print(f"ondemand: no job object (error {ctypes.get_last_error()}); a hard kill of the front "
                  "door would leave its models running", file=sys.stderr, flush=True)

    def add(self, proc):
        if self.job and not self._assign(self.job, int(proc._handle)):
            print("ondemand: could not tie llama-server to the front door's lifetime", file=sys.stderr, flush=True)


def _port_in_use(port):
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex((LOOPBACK, port)) == 0


def _healthy(port, timeout=2.0):
    try:
        with urllib.request.urlopen(f"http://{LOOPBACK}:{port}/health", timeout=timeout) as r:
            return r.status == 200
    except (OSError, urllib.error.URLError, http.client.HTTPException):
        return False


class Backend:
    """One llama-server the front door started. `active` counts requests in flight; the idle
    stop and a switch to another model touch only a backend that is "ready" with none."""

    def __init__(self, name, port):
        self.name, self.port = name, port
        self.state = "starting"  # starting -> ready -> stopping
        self.proc = None
        self.log = None
        self.active = 0
        self.last_used = 0.0


class Manager:
    def __init__(self, config, server_cmd, models_dir, log_dir, idle_seconds=DEFAULT_IDLE_MINUTES * 60,
                 max_models=1, backend_port=DEFAULT_BACKEND_PORT, start_timeout=300.0, clock=time.monotonic):
        self.config, self.server_cmd = config, list(server_cmd)
        self.models_dir, self.log_dir = Path(models_dir), Path(log_dir)
        self.idle_seconds, self.max_models = idle_seconds, max(1, int(max_models))
        self.backend_port, self.start_timeout, self.clock = backend_port, start_timeout, clock
        self.cond = threading.Condition()
        self.backends = {}
        self.closed = False
        self.jobs = _KillWithParent()

    # -- which model a request means

    def resolve(self, requested):
        """The model a request names; with none named, the loaded one, else the default."""
        models = self.config["models"]
        if requested is not None:
            if requested not in models:
                raise OnDemandError(404, f"unknown model {requested!r}; known: {', '.join(sorted(models))}")
            return requested
        with self.cond:
            loaded = [b for b in self.backends.values() if b.state != "stopping"]
            if loaded:
                return max(loaded, key=lambda b: b.last_used).name
        if self.config["default"]:
            return self.config["default"]
        raise OnDemandError(400, f"name a model; known: {', '.join(sorted(models))}")

    # -- a request holds a backend from acquire to release

    def acquire(self, name, load=True):
        """Returns the ready backend for `name` with one more request counted on it, starting the
        model (and stopping an idle one to make room) when needed. It waits as long as a stop, a
        load or a busy model is in the way: only the load itself has a time limit (_start). With
        load=False it never starts a model."""
        with self.cond:
            while True:
                if self.closed:
                    raise OnDemandError(503, "the front door is shutting down")
                b = self.backends.get(name)
                if b is not None and b.state == "ready" and b.proc.poll() is not None:
                    del self.backends[name]  # it died on its own; start it again
                    self._close_log(b)
                    self.cond.notify_all()
                    continue
                if b is not None and b.state == "ready":
                    b.active += 1
                    b.last_used = self.clock()
                    return b
                if b is None and not load:
                    raise OnDemandError(503, f"{name} is not loaded; a POST naming it, or "
                                             f"`ondemand.py start {name}`, loads it")
                if b is None and len(self.backends) < self.max_models:
                    return self._start(name)  # releases the lock while the model loads
                if b is None:
                    victims = [o for o in self.backends.values() if o.state == "ready" and o.active == 0]
                    if victims:
                        victim = min(victims, key=lambda o: o.last_used)
                        victim.state = "stopping"
                        self._stop_unlocked(victim)
                        continue
                self.cond.wait(1.0)

    def release(self, b):
        with self.cond:
            b.active -= 1
            b.last_used = self.clock()
            self.cond.notify_all()

    # -- start and stop; both are called with self.cond held and drop it while they wait

    def _start(self, name):
        port = self._free_port()
        b = Backend(name, port)
        entry = self.config["models"][name]
        argv = [*self.server_cmd, "-m", str(self.models_dir / entry["file"]), *entry.get("args", []),
                "--host", LOOPBACK, "--port", str(port)]
        try:
            self.backends[name] = b
            return self._launch(b, argv)
        except BaseException:
            # Even an interruption must let stop and shutdown finish.
            b.state = "stopping"
            self._stop_unlocked(b)
            raise

    def _launch(self, b, argv):
        name, port = b.name, b.port
        error = None
        self.cond.release()
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            b.log = open(self.log_dir / f"{name}.log", "ab")
            b.log.write(f"\n--- {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(argv)}\n".encode())
            b.log.flush()
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            b.proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=b.log, stderr=subprocess.STDOUT,
                                      creationflags=flags)
            self.jobs.add(b.proc)
            deadline = self.clock() + self.start_timeout
            while not _healthy(port, timeout=0.5):
                if b.proc.poll() is not None:
                    error = f"llama-server for {name} exited with {b.proc.returncode}; see {b.log.name}"
                    break
                if self.closed:
                    error = "the front door is shutting down"
                    break
                if self.clock() > deadline:
                    error = f"llama-server for {name} not healthy after {self.start_timeout:.0f}s; see {b.log.name}"
                    break
                time.sleep(0.2)
        except Exception as e:
            error = f"could not start llama-server for {name}: {e}"
        finally:
            self.cond.acquire()
        if error is None and self.closed:
            error = "the front door is shutting down"
        if error is not None:
            raise OnDemandError(503, error)
        b.state = "ready"
        b.active = 1
        b.last_used = self.clock()
        self.cond.notify_all()
        return b

    def _stop_unlocked(self, b):
        """Ends b's process. b is already "stopping", so no request can attach to it meanwhile."""
        self.cond.release()
        try:
            if b.proc is not None and b.proc.poll() is None:
                b.proc.terminate()
                try:
                    b.proc.wait(15)
                except subprocess.TimeoutExpired:
                    b.proc.kill()
                    b.proc.wait(15)
        except (OSError, subprocess.TimeoutExpired) as e:
            self._cleanup_error(f"could not stop {b.name} (pid {b.proc.pid}): {e}")
        finally:
            self.cond.acquire()
            if self.backends.get(b.name) is b:
                del self.backends[b.name]
            self.cond.notify_all()
            try:
                self._close_log(b)
            except OSError as e:
                self._cleanup_error(f"could not close the log for {b.name}: {e}")

    @staticmethod
    def _cleanup_error(message):
        # stderr can be on the same full disk as the log. Preserve the startup error.
        with contextlib.suppress(OSError, ValueError):
            print(f"ondemand: {message}", file=sys.stderr, flush=True)

    @staticmethod
    def _close_log(b):
        if b.log is not None and not b.log.closed:
            b.log.close()

    def _free_port(self):
        taken = {b.port for b in self.backends.values()}
        for port in range(self.backend_port, self.backend_port + 100):
            if port not in taken and not _port_in_use(port):
                return port
        raise OnDemandError(503, f"no free port from {self.backend_port}")

    # -- the idle stop, the control command's stop, and shutdown

    def reap(self):
        """Stops every loaded model that has had no request in flight for idle_seconds."""
        stopped = []
        with self.cond:
            now = self.clock()
            for b in list(self.backends.values()):
                if b.state == "ready" and b.active == 0 and now - b.last_used >= self.idle_seconds:
                    b.state = "stopping"
                    self._stop_unlocked(b)
                    stopped.append(b.name)
        return stopped

    def stop(self, name=None, drain=True):
        """Stops `name` (or every loaded model) once its requests in flight have finished
        (at once with drain=False, on shutdown). Requests that arrive meanwhile wait, then start
        it again."""
        with self.cond:
            while any(b.state == "starting" for b in self.backends.values() if name in (None, b.name)):
                self.cond.wait()
            targets = [b for b in self.backends.values() if name in (None, b.name) and b.state == "ready"]
            for b in targets:
                b.state = "stopping"
            while drain and any(b.active for b in targets):
                self.cond.wait()
            for b in targets:
                self._stop_unlocked(b)
        return [b.name for b in targets]

    def shutdown(self):
        with self.cond:
            self.closed = True
            self.cond.notify_all()
        self.stop(drain=False)

    def status(self):
        with self.cond:
            now = self.clock()
            return [{"model": b.name, "state": b.state, "port": b.port, "pid": b.proc.pid if b.proc else None,
                     "in_flight": b.active,
                     "idle_seconds": round(now - b.last_used, 1) if b.state == "ready" and not b.active else 0}
                    for b in sorted(self.backends.values(), key=lambda b: b.name)]

    def run_reaper(self, stop_event):
        interval = max(0.05, min(5.0, self.idle_seconds / 5))
        while not stop_event.wait(interval):
            try:
                self.reap()
            except Exception as e:  # one failed stop must not end the idle stop for good
                print(f"ondemand: idle stop failed: {e!r}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------- the front door


def _host_of(value):
    """The host part of a Host header or an Origin URL, lower-case, without port or brackets."""
    if "://" in value:
        value = urllib.parse.urlsplit(value).netloc
    value = value.rsplit("@", 1)[-1]
    if value.startswith("["):
        return value[1:value.find("]")].lower()
    return value.split(":", 1)[0].lower()


class Handler(http.server.BaseHTTPRequestHandler):
    server_version = "ondemand"

    def log_message(self, fmt, *args):
        if self.server.verbose:
            super().log_message(fmt, *args)

    def do_GET(self):
        self._handle()

    do_POST = do_PUT = do_DELETE = do_PATCH = do_HEAD = do_OPTIONS = do_GET

    def _reply(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _error(self, status, message):
        self._reply(status, {"error": {"message": message, "type": "ondemand"}})

    def _handle(self):
        manager = self.server.manager
        # Loopback only, and not reachable from a web page: a Host that is not loopback is DNS
        # rebinding, an Origin that is not loopback is another site's page.
        # Browsers mark every request with Sec-Fetch-Site, an <img> or a link without Origin too;
        # scripts and SDKs send neither.
        host, origin = self.headers.get("Host"), self.headers.get("Origin")
        fetch_site = self.headers.get("Sec-Fetch-Site")
        if ((host and _host_of(host) not in LOOPBACK_HOSTS) or (origin and _host_of(origin) not in LOOPBACK_HOSTS)
                or (fetch_site and fetch_site.lower() not in ("same-origin", "none"))):
            return self._error(403, "the front door answers loopback clients only")
        path = urllib.parse.urlsplit(self.path).path
        try:
            body = self._read_body()
        except ValueError as e:
            return self._error(400, str(e))

        if path.startswith("/ondemand/"):
            return self._control(manager, path, body)
        if path == "/health":
            return self._reply(200, {"status": "ok"})
        if path in ("/v1/models", "/models") and self.command == "GET":
            return self._reply(200, {"object": "list", "data": [
                {"id": n, "object": "model", "owned_by": "local"} for n in sorted(manager.config["models"])]})

        requested = None
        if body:
            try:
                parsed = json.loads(body)
            except (ValueError, UnicodeDecodeError):
                parsed = None
            if isinstance(parsed, dict) and isinstance(parsed.get("model"), str) and parsed["model"]:
                requested = parsed["model"]
        try:
            # Only a request that sends something loads a model; a GET goes to the loaded one.
            backend = manager.acquire(manager.resolve(requested), load=self.command not in ("GET", "HEAD"))
        except OnDemandError as e:
            return self._error(e.status, str(e))
        try:
            self._forward(backend, body)
        finally:
            manager.release(backend)

    def _read_body(self):
        if "chunked" in self.headers.get("Transfer-Encoding", "").lower():
            parts = []
            while True:
                line = self.rfile.readline(1024)
                try:
                    size = int(line.split(b";", 1)[0].strip(), 16)
                except ValueError:
                    raise ValueError("bad chunked body") from None
                if size == 0:
                    while self.rfile.readline(1024) not in (b"\r\n", b"\n", b""):
                        pass  # trailers
                    return b"".join(parts)
                parts.append(self.rfile.read(size))
                self.rfile.readline(1024)
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            raise ValueError("bad Content-Length") from None
        return self.rfile.read(length) if length > 0 else b""

    def _forward(self, backend, body):
        conn = http.client.HTTPConnection(LOOPBACK, backend.port, timeout=self.server.request_timeout)
        try:
            headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
            try:
                conn.request(self.command, self.path, body=body if body or self.command in ("POST", "PUT", "PATCH")
                             else None, headers=headers)
                resp = conn.getresponse()
            except OSError as e:
                return self._error(502, f"{backend.name} did not answer: {e}")
            self.send_response(resp.status, resp.reason)
            for k, v in resp.getheaders():
                if k.lower() not in HOP or k.lower() == "content-length":
                    self.send_header(k, v)
            self.end_headers()
            # One read at a time and a flush after each, so a stream (server-sent events) reaches the
            # client as it is generated. A client that goes away ends the request to the model too.
            while self.command != "HEAD":
                chunk = resp.read1(65536)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        finally:
            conn.close()

    def _control(self, manager, path, body):
        if path == "/ondemand/status" and self.command == "GET":
            return self._reply(200, {"pid": os.getpid(), "idle_minutes": manager.idle_seconds / 60,
                                     "max_models": manager.max_models, "default": manager.config["default"],
                                     "models": sorted(manager.config["models"]), "loaded": manager.status()})
        if self.command != "POST" or path not in ("/ondemand/start", "/ondemand/stop"):
            return self._error(404, "control: GET /ondemand/status, POST /ondemand/start, POST /ondemand/stop")
        # A JSON content type cannot be sent cross-site without a preflight this server never allows.
        if self.headers.get_content_type() != "application/json":
            return self._error(415, "send Content-Type: application/json")
        try:
            args = json.loads(body or b"{}")
        except (ValueError, UnicodeDecodeError):
            return self._error(400, "the body is not JSON")
        model = args.get("model") if isinstance(args, dict) else None
        if model is not None and not isinstance(model, str):
            return self._error(400, "model must be a string")
        try:
            if path == "/ondemand/start":
                name = manager.resolve(model)
                manager.release(manager.acquire(name))
                return self._reply(200, {"started": name, "loaded": manager.status()})
            if model is not None and model not in manager.config["models"]:
                return self._error(404, f"unknown model {model!r}")
            return self._reply(200, {"stopped": manager.stop(model), "loaded": manager.status()})
        except OnDemandError as e:
            return self._error(e.status, str(e))


class FrontDoor(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def __init__(self, manager, port, request_timeout=3600.0, verbose=False, reaper=True):
        self.manager, self.request_timeout, self.verbose = manager, request_timeout, verbose
        super().__init__((LOOPBACK, port), Handler)
        self._reaper_stop = threading.Event()
        if reaper:  # tests that drive reap() by hand turn it off
            threading.Thread(target=manager.run_reaper, args=(self._reaper_stop,), daemon=True).start()

    def server_close(self):
        self._reaper_stop.set()
        super().server_close()
        self.manager.shutdown()


# ---------------------------------------------------------------- settings and the command line


def _env(name, default):
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def server_command(path):
    """The llama-server to run; a .py stand-in (the tests' fake) runs under this Python."""
    return [sys.executable, path] if str(path).endswith(".py") else [str(path)]


def _base(port):
    return f"http://{LOOPBACK}:{port}"


def _call(port, method, path, payload=None, timeout=600):
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(_base(port) + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.load(e)
        except ValueError:
            return e.code, {"error": {"message": str(e)}}


def _front_door_up(port):
    try:
        status, payload = _call(port, "GET", "/ondemand/status", timeout=3)
        return status == 200
    except (OSError, urllib.error.URLError, ValueError):
        return False


def _spawn_front_door(args):
    """Starts `serve` in the background with the same settings, and waits for it."""
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    argv = [sys.executable, str(Path(__file__).resolve()), "--port", str(args.port),
            "--config", str(Path(args.config).resolve()), "--idle-minutes", str(args.idle_minutes),
            "--max-models", str(args.max_models), "--llama-server", str(Path(args.llama_server).resolve()),
            "--models-dir", str(Path(args.models_dir).resolve()), "--log-dir", str(log_dir.resolve()),
            "--backend-port", str(args.backend_port), "--start-timeout", str(args.start_timeout), "serve"]
    log = open(log_dir / "ondemand.log", "ab")
    if os.name == "nt":
        # Out of the caller's job where Windows allows it, so the front door outlives the shell
        # that started it; its own models stay tied to it (_KillWithParent).
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
        try:
            proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                    creationflags=flags | subprocess.CREATE_BREAKAWAY_FROM_JOB, close_fds=True)
        except OSError:
            proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                    creationflags=flags, close_fds=True)
    else:
        proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True, close_fds=True)
    log.close()
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and proc.poll() is None:
        if _front_door_up(args.port):
            return True
        time.sleep(0.2)
    return _front_door_up(args.port)  # it may have lost a race with another front door on the port


def _print_status(payload):
    loaded = payload.get("loaded", [])
    print(f"front door: pid {payload.get('pid')}, idle stop after {payload.get('idle_minutes'):g} min, "
          f"at most {payload.get('max_models')} loaded")
    if not loaded:
        print("no model loaded")
    for m in loaded:
        print(f"{m['model']}: {m['state']} on port {m['port']} (pid {m['pid']}), "
              f"{m['in_flight']} in flight, idle {m['idle_seconds']:g}s")


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def main(argv=None):
    try:
        return _main(argv)
    except (OSError, urllib.error.URLError, http.client.HTTPException) as e:
        print(f"ondemand: {e}", file=sys.stderr)
        return 1


def _main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--port", type=int, default=int(_env("ONDEMAND_PORT", DEFAULT_PORT)),
                        help="the front door's loopback port (ONDEMAND_PORT, default %(default)s)")
    parser.add_argument("--config", default=_env("ONDEMAND_CONFIG", str(ROOT / "models.json")))
    parser.add_argument("--idle-minutes", type=float,
                        default=_env("ONDEMAND_IDLE_MINUTES", DEFAULT_IDLE_MINUTES))
    parser.add_argument("--max-models", type=int, default=int(_env("ONDEMAND_MAX_MODELS", 1)))
    parser.add_argument("--llama-server", default=_env("LLAMA_SERVER", str(ROOT / ".bin" / "vulkan" / "llama-server.exe")))
    parser.add_argument("--models-dir", default=_env("MODELS_DIR", str(ROOT / ".models")))
    parser.add_argument("--log-dir", default=_env("ONDEMAND_LOG_DIR", str(ROOT / ".logs")))
    parser.add_argument("--backend-port", type=int, default=DEFAULT_BACKEND_PORT,
                        help="first loopback port for the models' own servers (default %(default)s)")
    parser.add_argument("--start-timeout", type=float, default=300.0, help="seconds a model may take to load")
    parser.add_argument("-v", "--verbose", action="store_true", help="log every request")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("serve", help="run the front door in the foreground")
    p = sub.add_parser("start", help="load a model now (starts the front door if it is not running)")
    p.add_argument("model", nargs="?", help="default: the models.json default")
    p = sub.add_parser("stop", help="stop a loaded model, or all of them")
    p.add_argument("model", nargs="?")
    sub.add_parser("status", help="what is loaded")
    args = parser.parse_args(argv)
    idle_seconds = args.idle_minutes * 60
    if not math.isfinite(idle_seconds) or idle_seconds <= 0:
        parser.error("--idle-minutes must give a finite, positive number of seconds")
    if not math.isfinite(args.start_timeout) or args.start_timeout <= 0:
        parser.error("--start-timeout must be finite and above 0")
    if args.max_models < 1:
        parser.error("--max-models must be at least 1")

    if args.command == "serve":
        config = load_config(args.config)
        manager = Manager(config, server_command(args.llama_server), args.models_dir, args.log_dir,
                          idle_seconds=idle_seconds, max_models=args.max_models,
                          backend_port=args.backend_port, start_timeout=args.start_timeout)
        try:
            door = FrontDoor(manager, args.port, verbose=args.verbose)
        except OSError as e:
            print(f"ondemand: cannot listen on {_base(args.port)}: {e}", file=sys.stderr)
            return 1
        if os.name != "nt":
            signal.signal(signal.SIGTERM, _interrupt)
        print(f"ondemand: {_base(args.port)}, models {', '.join(sorted(config['models']))}; "
              f"idle stop after {args.idle_minutes:g} min", flush=True)
        try:
            door.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            door.server_close()
        return 0

    up = _front_door_up(args.port)
    if args.command == "status":
        if not up:
            print(f"front door not running on {_base(args.port)}; no model loaded by it")
            return 3
        _print_status(_call(args.port, "GET", "/ondemand/status")[1])
        return 0
    if args.command == "stop":
        if not up:
            print("front door not running; nothing to stop")
            return 0
        status, payload = _call(args.port, "POST", "/ondemand/stop", {"model": args.model} if args.model else {},
                                timeout=None)
    else:  # start
        if not up and not _spawn_front_door(args):
            print(f"ondemand: the front door did not come up; see {Path(args.log_dir) / 'ondemand.log'}",
                  file=sys.stderr)
            return 1
        status, payload = _call(args.port, "POST", "/ondemand/start", {"model": args.model} if args.model else {},
                                timeout=None)
    if status != 200:
        print(f"ondemand: {payload.get('error', {}).get('message', payload)}", file=sys.stderr)
        return 1
    if args.command == "stop":
        print("stopped: " + (", ".join(payload["stopped"]) or "nothing was loaded"))
    else:
        print(f"started: {payload['started']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
