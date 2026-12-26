"""scripts/ondemand.py against a stand-in llama-server (tests/fake_llama_server.py): no model, no GPU."""
import http.client
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
sys.path.insert(0, str(ROOT / "scripts"))
import ondemand  # noqa: E402

FAKE = TESTS / "fake_llama_server.py"
BASH = shutil.which("bash")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(condition, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.05)
    return False


class Fixture:
    """Model files for the fake and a models.json naming them."""

    def __init__(self, test, models=None):
        tmp = tempfile.TemporaryDirectory()
        test.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.models_dir = self.dir / "models"
        self.models_dir.mkdir()
        self.log_dir = self.dir / "logs"
        models = models or {"a": {}, "b": {}}
        entries = {}
        for name, spec in models.items():
            if spec is not None:
                (self.models_dir / f"{name}.gguf").write_text(json.dumps(spec))
            entries[name] = {"file": f"{name}.gguf", "args": ["-ngl", "99"]}
        self.config_path = self.dir / "models.json"
        self.config_path.write_text(json.dumps({"default": next(iter(models)), "models": entries}))
        self.config = ondemand.load_config(self.config_path)


class FrontDoorTest(unittest.TestCase):
    """A front door in this process, on a free loopback port."""

    def start(self, models=None, idle=600.0, max_models=1, clock=None, start_timeout=20, backend_port=None):
        self.fx = Fixture(self, models)
        kwargs = {"clock": clock} if clock else {}
        self.manager = ondemand.Manager(self.fx.config, ondemand.server_command(str(FAKE)), self.fx.models_dir,
                                        self.fx.log_dir, idle_seconds=idle, max_models=max_models,
                                        backend_port=backend_port or free_port(), start_timeout=start_timeout,
                                        **kwargs)
        # A test with a fake clock drives reap() itself; the background one would race it.
        self.door = ondemand.FrontDoor(self.manager, 0, reaper=clock is None)
        self.port = self.door.server_address[1]
        thread = threading.Thread(target=self.door.serve_forever, daemon=True)
        thread.start()

        def close():
            self.door.shutdown()
            self.door.server_close()  # stops every model it started
            thread.join(10)
        self.addCleanup(close)

    def request(self, method, path, payload=None, headers=None, timeout=30):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            body = json.dumps(payload).encode() if payload is not None else None
            conn.request(method, path, body=body, headers={"Content-Type": "application/json", **(headers or {})})
            resp = conn.getresponse()
            data = resp.read()
            try:
                return resp.status, json.loads(data)
            except ValueError:
                return resp.status, data.decode()
        finally:
            conn.close()

    def chat(self, model=None, **extra):
        payload = {"messages": [{"role": "user", "content": "hi"}], **extra}
        if model is not None:
            payload["model"] = model
        return self.request("POST", "/v1/chat/completions", payload)

    def loaded(self):
        return {m["model"]: m for m in self.manager.status()}

    def proc(self, name):
        return self.manager.backends[name].proc


class InterruptedStartup(unittest.TestCase):
    def test_interrupted_arguments_leave_no_starting_entry(self):
        fx = Fixture(self)
        manager = ondemand.Manager(fx.config, ondemand.server_command(str(FAKE)),
                                   fx.models_dir, fx.log_dir, backend_port=free_port(), start_timeout=10)
        interruption = KeyboardInterrupt()
        with patch.object(manager, "models_dir") as models:
            models.__truediv__.side_effect = interruption
            with self.assertRaises(KeyboardInterrupt) as caught:
                manager.acquire("a")
        self.assertIs(caught.exception, interruption)
        self.assertEqual(manager.status(), [])
        retry = manager.acquire("a")
        self.addCleanup(self.stop_if_alive, retry.proc)
        manager.release(retry)
        manager.shutdown()
        self.assertIsNotNone(retry.proc.poll())

    def new_manager(self):
        fx = Fixture(self)
        return ondemand.Manager(fx.config, ondemand.server_command(str(FAKE)),
                                fx.models_dir, fx.log_dir, backend_port=free_port())

    def test_errors_before_a_child_is_available(self):
        for error in (KeyboardInterrupt(), SystemExit(2), RuntimeError("launch failed")):
            with self.subTest(error=type(error)), patch.object(subprocess, "Popen", side_effect=error):
                manager = self.new_manager()
                if isinstance(error, RuntimeError):
                    with self.assertRaisesRegex(ondemand.OnDemandError, "launch failed") as caught:
                        manager.acquire("a")
                    self.assertEqual(caught.exception.status, 503)
                else:
                    with self.assertRaises(type(error)) as caught:
                        manager.acquire("a")
                    self.assertIs(caught.exception, error)
                self.assertEqual(manager.status(), [])
                manager.shutdown()

    def test_log_errors_do_not_replace_the_startup_error(self):
        def check(error, failed_operation):
            manager = self.new_manager()
            with patch("builtins.open") as opened, patch("sys.stderr") as stderr, \
                    patch.object(subprocess, "Popen", side_effect=error):
                log = opened.return_value
                log.closed = False
                log.close.side_effect = OSError("flush failed")
                if failed_operation:
                    getattr(stderr, failed_operation).side_effect = OSError("disk full")
                if isinstance(error, KeyboardInterrupt):
                    with self.assertRaises(KeyboardInterrupt) as caught:
                        manager.acquire("a")
                    self.assertIs(caught.exception, error)
                else:
                    with self.assertRaisesRegex(ondemand.OnDemandError, "launch failed") as caught:
                        manager.acquire("a")
                    self.assertEqual(caught.exception.status, 503)
                log.close.assert_called_once_with()
                self.assertTrue(stderr.write.called)
                if failed_operation == "flush":
                    self.assertTrue(stderr.flush.called)
            self.assertEqual(manager.status(), [])
            manager.shutdown()

        for op in (None, "write", "flush"):
            for error in (KeyboardInterrupt(), RuntimeError("launch failed")):
                with self.subTest(operation=op, error=type(error)):
                    check(error, op)

    def test_stop_diagnostic_does_not_replace_the_startup_error(self):
        def check(error, stream_error):
            manager = self.new_manager()
            with patch.object(subprocess, "Popen") as launch, patch.object(manager.jobs, "add"), \
                    patch.object(ondemand, "_healthy", side_effect=error), patch("sys.stderr") as stderr:
                child = launch.return_value
                child.poll.return_value = None
                child.terminate.side_effect = OSError("stop failed")
                stderr.write.side_effect = stream_error
                if isinstance(error, KeyboardInterrupt):
                    with self.assertRaises(KeyboardInterrupt) as caught:
                        manager.acquire("a")
                    self.assertIs(caught.exception, error)
                else:
                    with self.assertRaisesRegex(ondemand.OnDemandError, "launch failed") as caught:
                        manager.acquire("a")
                    self.assertEqual(caught.exception.status, 503)
                child.terminate.assert_called_once_with()
                stderr.write.assert_called_once()
            self.assertEqual(manager.status(), [])
            manager.shutdown()

        for stream_error in (OSError("disk full"), ValueError("closed stream")):
            for error in (KeyboardInterrupt(), RuntimeError("launch failed")):
                with self.subTest(stream_error=type(stream_error), error=type(error)):
                    check(error, stream_error)

    @staticmethod
    def stop_if_alive(proc):
        if proc.poll() is None:
            proc.kill()
            proc.wait(5)

    def test_interrupt_stops_the_child_and_wakes_waiters(self):
        for shutdown in (False, True):
            with self.subTest(shutdown=shutdown):
                self.check_interrupt(shutdown)

    def check_interrupt(self, shutdown):
        started = None
        fx = Fixture(self)
        manager = ondemand.Manager(fx.config, ondemand.server_command(str(FAKE)),
                                   fx.models_dir, fx.log_dir, backend_port=free_port(), start_timeout=10)
        interrupted = KeyboardInterrupt()
        waiting = threading.Event()
        finished = threading.Event()

        def stop():
            # Hold the condition until stop or shutdown waits for startup.
            with manager.cond:
                waiting.set()
                if shutdown:
                    manager.shutdown()
                else:
                    manager.stop("a")
            finished.set()

        waiter = threading.Thread(target=stop, daemon=True)
        healthy = ondemand._healthy

        def interrupt(port, timeout):
            nonlocal started
            started = manager.backends["a"]
            self.addCleanup(self.stop_if_alive, started.proc)
            # The child is listening, but the manager has not recorded readiness.
            self.assertTrue(wait_for(lambda: healthy(port, timeout)))
            waiter.start()
            self.assertTrue(waiting.wait(5))
            raise interrupted

        def cleanup():
            # A regression must leave neither a stuck shutdown nor a live child.
            with manager.cond:
                for b in list(manager.backends.values()):
                    b.state = "stopping"
                    manager._stop_unlocked(b)
            if waiter.ident is not None:
                waiter.join(5)

        self.addCleanup(cleanup)
        began = time.monotonic()
        with patch.object(ondemand, "_healthy", interrupt):
            with self.assertRaises(KeyboardInterrupt) as caught:
                manager.acquire("a")
        self.assertIs(caught.exception, interrupted)
        self.assertTrue(finished.wait(5))
        self.assertLess(time.monotonic() - began, 10)
        self.assertEqual(manager.status(), [])
        self.assertIsNotNone(started.proc.poll())
        self.assertTrue(started.log.closed)
        self.assertFalse(ondemand._port_in_use(started.port))
        if not shutdown:
            retry = manager.acquire("a")
            self.addCleanup(self.stop_if_alive, retry.proc)
            self.assertEqual(retry.state, "ready")
            manager.release(retry)
            manager.shutdown()
            self.assertIsNotNone(retry.proc.poll())


class StartOnDemand(FrontDoorTest):
    def test_a_request_starts_the_model_it_names(self):
        self.start()
        self.assertEqual(self.loaded(), {})
        status, body = self.chat("b")
        self.assertEqual(status, 200, body)
        self.assertEqual(body["model_file"], "b.gguf")
        self.assertEqual(body["path"], "/v1/chat/completions")
        self.assertEqual(self.loaded()["b"]["state"], "ready")
        self.assertEqual(body["pid"], self.loaded()["b"]["pid"])

    def test_anthropic_messages_go_through_too(self):
        self.start()
        status, body = self.request("POST", "/v1/messages", {"model": "a", "max_tokens": 8, "messages": []})
        self.assertEqual(status, 200, body)
        self.assertEqual((body["path"], body["model_file"]), ("/v1/messages", "a.gguf"))

    def test_no_model_named_uses_the_loaded_one_then_the_default(self):
        self.start()
        self.assertEqual(self.chat()[1]["model_file"], "a.gguf")  # the default
        self.chat("b")
        self.assertEqual(self.chat()[1]["model_file"], "b.gguf")  # the loaded one

    def test_health_and_the_model_list_start_nothing(self):
        self.start()
        self.assertEqual(self.request("GET", "/health"), (200, {"status": "ok"}))
        status, body = self.request("GET", "/v1/models")
        self.assertEqual([m["id"] for m in body["data"]], ["a", "b"])
        self.assertEqual(self.loaded(), {})

    def test_an_unknown_model_is_refused_and_nothing_starts(self):
        self.start()
        status, body = self.chat("nope")
        self.assertEqual(status, 404)
        self.assertIn("known: a, b", body["error"]["message"])
        self.assertEqual(self.loaded(), {})

    def test_a_model_that_fails_to_start_is_a_503_and_leaves_nothing(self):
        self.start({"a": {}, "broken": {"exit": 2}, "missing": None})
        for name in ("broken", "missing"):
            status, body = self.chat(name)
            self.assertEqual(status, 503, body)
            self.assertIn("exited with", body["error"]["message"])
        self.assertEqual(self.loaded(), {})
        self.assertEqual(self.chat("a")[0], 200)

    def test_a_model_that_died_on_its_own_starts_again(self):
        self.start()
        first = self.chat("a")[1]["pid"]
        self.proc("a").kill()
        self.proc("a").wait(10)
        status, body = self.chat("a")
        self.assertEqual(status, 200, body)
        self.assertNotEqual(body["pid"], first)

    def test_a_stream_reaches_the_client_whole(self):
        self.start()
        status, body = self.chat("a", stream=True)
        self.assertEqual(status, 200)
        self.assertEqual(body, "data: 0\n\ndata: 1\n\ndata: 2\n\n")

    def test_a_stream_arrives_as_it_is_generated(self):
        self.start()
        self.chat("a")
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        self.addCleanup(conn.close)
        conn.request("POST", "/v1/chat/completions", json.dumps({"model": "a", "stream": True, "gap": 0.5}),
                     {"Content-Type": "application/json"})
        resp = conn.getresponse()
        first = resp.read1(65536)
        got_first = time.monotonic()
        rest = resp.read()
        self.assertEqual(first, b"data: 0\n\n")  # not held back until the end
        self.assertGreater(time.monotonic() - got_first, 0.7)
        self.assertEqual(rest, b"data: 1\n\ndata: 2\n\n")

    def test_head_and_headers_pass_through(self):
        self.start()
        self.chat("a")
        status, body = self.request("HEAD", "/props")
        self.assertEqual((status, body), (200, ""))
        status, body = self.request("POST", "/v1/messages", {"model": "a"}, headers={"Authorization": "Bearer local"})
        self.assertEqual(body["authorization"], "Bearer local")
        self.assertEqual(body["host"], f"127.0.0.1:{self.loaded()['a']['port']}")

    def test_a_get_goes_to_the_loaded_model_and_never_loads_one(self):
        self.start()
        status, body = self.request("GET", "/props")
        self.assertEqual(status, 503, body)
        self.assertIn("not loaded", body["error"]["message"])
        self.assertEqual(self.loaded(), {})
        self.chat("b")
        status, body = self.request("GET", "/props")
        self.assertEqual((status, body["model_file"], body["path"]), (200, "b.gguf", "/props"))

    def test_a_chunked_body_is_read_and_a_bad_length_refused(self):
        self.start()
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        self.addCleanup(conn.close)
        parts = [b'{"model": ', b'"b"}']
        conn.request("POST", "/v1/chat/completions", iter(parts), {"Content-Type": "application/json"},
                     encode_chunked=True)
        resp = conn.getresponse()
        self.assertEqual((resp.status, json.loads(resp.read())["model_file"]), (200, "b.gguf"))
        conn.close()
        self.assertEqual(self.request("POST", "/v1/chat/completions", headers={"Content-Length": "x"})[0], 400)

    def test_a_port_someone_else_holds_is_skipped(self):
        held = socket.socket()
        self.addCleanup(held.close)
        held.bind(("127.0.0.1", 0))
        held.listen()
        port = held.getsockname()[1]
        self.start(backend_port=port)
        self.assertEqual(self.chat("a")[0], 200)
        self.assertNotEqual(self.loaded()["a"]["port"], port)

    def test_slow_start_is_waited_for(self):
        self.start({"slow": {"start_delay": 1.0}})
        status, body = self.chat("slow")
        self.assertEqual(status, 200, body)


class StopWhenIdle(FrontDoorTest):
    def test_an_idle_model_stops_and_its_process_exits(self):
        self.start(idle=0.3)
        self.assertEqual(self.chat("a")[0], 200)
        proc = self.proc("a")
        self.assertTrue(wait_for(lambda: not self.loaded()), "the idle model was not stopped")
        self.assertIsNotNone(proc.poll())
        self.assertEqual(self.chat("a")[0], 200)  # and the next request starts it again

    def test_a_request_longer_than_the_idle_time_is_not_cut(self):
        self.start(idle=0.2)
        result = {}
        thread = threading.Thread(target=lambda: result.update(r=self.chat("a", delay=1.2)))
        thread.start()
        self.assertTrue(wait_for(lambda: self.loaded().get("a", {}).get("in_flight") == 1))
        time.sleep(0.6)  # three idle periods
        self.assertIsNone(self.proc("a").poll())
        thread.join(10)
        self.assertEqual(result["r"][0], 200, result)

    def test_the_idle_stop_never_takes_a_model_with_a_request_in_flight(self):
        clock = [1000.0]
        self.start(idle=60, clock=lambda: clock[0])
        b = self.manager.acquire("a")
        clock[0] += 3600
        self.assertEqual(self.manager.reap(), [])
        self.manager.release(b)
        self.assertEqual(self.manager.reap(), [])  # idle for 0 s now
        clock[0] += 59
        self.assertEqual(self.manager.reap(), [])
        clock[0] += 1
        self.assertEqual(self.manager.reap(), ["a"])
        self.assertIsNotNone(b.proc.poll())

    def test_a_request_during_a_stop_waits_and_gets_a_fresh_model(self):
        clock = [1000.0]
        self.start(idle=60, clock=lambda: clock[0])
        old = self.manager.acquire("a")
        self.manager.release(old)
        clock[0] += 61
        stopping, go_on = threading.Event(), threading.Event()
        terminate = old.proc.terminate

        def slow_terminate():  # holds the stop half-way, with the lock released
            stopping.set()
            go_on.wait(10)
            terminate()
        old.proc.terminate = slow_terminate
        reaper = threading.Thread(target=self.manager.reap)
        reaper.start()
        self.assertTrue(stopping.wait(10))
        got = {}
        requester = threading.Thread(target=lambda: got.update(b=self.manager.acquire("a")))
        requester.start()
        requester.join(0.5)
        self.assertNotIn("b", got, "a request attached to a model that is being stopped")
        go_on.set()
        reaper.join(10)
        requester.join(20)
        self.assertIsNot(got["b"], old)
        self.assertIsNone(got["b"].proc.poll())
        self.assertIsNotNone(old.proc.poll())
        self.manager.release(got["b"])

    def test_a_request_during_a_long_draining_stop_still_succeeds(self):
        # It waits longer than a model may take to load (start_timeout) and still gets its answer.
        self.start(start_timeout=2)
        self.chat("a")
        first, results = self.loaded()["a"]["pid"], {}
        long = threading.Thread(target=lambda: results.update(long=self.chat("a", delay=3.5)))
        long.start()
        self.assertTrue(wait_for(lambda: self.loaded()["a"]["in_flight"] == 1))
        stopper = threading.Thread(target=lambda: results.update(stopped=self.manager.stop()))
        stopper.start()
        self.assertTrue(wait_for(lambda: self.loaded()["a"]["state"] == "stopping"))
        status, body = self.chat("a")
        long.join(10)
        stopper.join(10)
        self.assertEqual(status, 200, body)
        self.assertNotEqual(body["pid"], first)
        self.assertEqual((results["long"][0], results["stopped"]), (200, ["a"]))

    def test_shutdown_while_a_model_loads_is_prompt(self):
        self.start({"slow": {"start_delay": 8}})
        result = {}
        thread = threading.Thread(target=lambda: result.update(r=self.chat("slow")))
        thread.start()
        self.assertTrue(wait_for(lambda: self.loaded().get("slow", {}).get("pid")))
        proc = self.manager.backends["slow"].proc
        began = time.monotonic()
        self.manager.shutdown()
        self.assertLess(time.monotonic() - began, 4)
        thread.join(10)
        self.assertEqual(result["r"][0], 503)
        self.assertIsNotNone(proc.poll())

    def test_the_idle_stop_outlives_a_failed_stop(self):
        self.start(idle=0.2)
        reap, calls = self.manager.reap, []

        def failing_once():
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("a stop that failed")
            return reap()
        self.manager.reap = failing_once
        self.chat("a")
        self.assertTrue(wait_for(lambda: not self.loaded()), "the idle stop ended with the failure")
        self.assertGreater(len(calls), 1)

    def test_requests_racing_the_idle_stop_all_succeed(self):
        # Gaps between requests around the idle time, so stops and new requests interleave.
        self.start(idle=0.1)
        failures, done = [], []

        def client(seed):
            for i in range(8):
                status, body = self.chat("a")
                if status != 200:
                    failures.append((status, body))
                time.sleep((0.0, 0.08, 0.1, 0.12, 0.4)[(seed + i) % 5])
            done.append(seed)
        threads = [threading.Thread(target=client, args=(s,)) for s in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(120)
        self.assertEqual(len(done), 2)
        self.assertEqual(failures, [])
        starts = (self.fx.log_dir / "a.log").read_text().count("\n--- ")
        self.assertGreaterEqual(starts, 2, "the model was never stopped between requests")

    def test_stop_waits_for_the_request_in_flight(self):
        self.start()
        result = {}
        thread = threading.Thread(target=lambda: result.update(r=self.chat("a", delay=1.0)))
        thread.start()
        self.assertTrue(wait_for(lambda: self.loaded().get("a", {}).get("in_flight") == 1))
        proc = self.proc("a")
        self.assertEqual(self.manager.stop(), ["a"])
        thread.join(10)
        self.assertEqual(result["r"][0], 200, result)
        self.assertIsNotNone(proc.poll())
        self.assertEqual(self.loaded(), {})


class OneAtATime(FrontDoorTest):
    def test_another_model_stops_the_idle_one_first(self):
        self.start()
        self.chat("a")
        a = self.proc("a")
        status, body = self.chat("b")
        self.assertEqual(status, 200, body)
        self.assertIsNotNone(a.poll(), "a still runs beside b")
        self.assertEqual(list(self.loaded()), ["b"])

    def test_a_switch_waits_until_the_busy_model_has_answered(self):
        self.start()
        self.chat("a")
        result = {}
        thread = threading.Thread(target=lambda: result.update(a=self.chat("a", delay=1.0), at=time.monotonic()))
        thread.start()
        self.assertTrue(wait_for(lambda: self.loaded().get("a", {}).get("in_flight") == 1))
        status, body = self.chat("b")
        b_done = time.monotonic()
        thread.join(10)
        self.assertEqual(result["a"][0], 200, result)
        self.assertEqual(status, 200, body)
        self.assertLessEqual(result["at"], b_done)
        self.assertEqual(list(self.loaded()), ["b"])

    def test_max_models_two_keeps_both(self):
        self.start(max_models=2)
        self.chat("a")
        self.chat("b")
        self.assertEqual(sorted(self.loaded()), ["a", "b"])
        self.assertIsNone(self.proc("a").poll())


class LoopbackOnly(FrontDoorTest):
    def test_web_pages_and_rebinding_are_refused(self):
        self.start()
        self.assertEqual(self.request("GET", "/health", headers={"Host": "evil.example"})[0], 403)
        self.assertEqual(self.request("GET", "/health", headers={"Origin": "http://evil.example"})[0], 403)
        self.assertEqual(self.request("GET", "/health", headers={"Origin": f"http://localhost:{self.port}"})[0], 200)
        # An <img> or a link on another site: no Origin, but the browser says where it comes from.
        self.assertEqual(self.request("POST", "/v1/chat/completions", {"model": "a"},
                                      headers={"Sec-Fetch-Site": "cross-site"})[0], 403)
        self.assertEqual(self.request("GET", "/props", headers={"Sec-Fetch-Site": "same-site"})[0], 403)
        self.assertEqual(self.request("GET", "/health", headers={"Sec-Fetch-Site": "none"})[0], 200)
        self.assertEqual(self.request("POST", "/ondemand/start", {"model": "a"},
                                      headers={"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.loaded(), {})

    def test_the_front_door_listens_on_loopback(self):
        self.start()
        self.assertEqual(self.door.server_address[0], "127.0.0.1")
        self.chat("a")
        argv = self.proc("a").args
        self.assertEqual(argv[argv.index("--host") + 1], "127.0.0.1")


class Config(unittest.TestCase):
    def write(self, data):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "models.json"
        path.write_text(json.dumps(data))
        return path

    def test_bad_entries_are_refused(self):
        for data in ({"models": {}},
                     {"models": {"../x": {"file": "x.gguf"}}},
                     {"models": {"a": {"file": "a.gguf", "args": ["--port", "1"]}}},
                     {"models": {"a": {"file": "a.gguf", "args": ["--host=0.0.0.0"]}}},
                     {"models": {"a": {"file": "a.gguf", "args": "-ngl 99"}}},
                     {"models": {"a": {}}},
                     {"default": "b", "models": {"a": {"file": "a.gguf"}}}):
            with self.subTest(data=data), self.assertRaises(ValueError):
                ondemand.load_config(self.write(data))

    def test_the_repository_models_json_loads(self):
        config = ondemand.load_config(ROOT / "models.json")
        self.assertIn(config["default"], config["models"])

    @unittest.skipIf(BASH is None, "bash is needed to read scripts/serve.sh's launch")
    def test_the_gemma_entry_is_serve_sh_launch(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "scripts").mkdir()
        shutil.copy(ROOT / "scripts" / "serve.sh", root / "scripts" / "serve.sh")
        fake = root / ".bin" / "vulkan" / "llama-server.exe"
        fake.parent.mkdir(parents=True)
        fake.write_bytes(b'#!/usr/bin/env bash\nprintf \'%s\\n\' "$@"\n')
        fake.chmod(0o755)
        env = {k: v for k, v in os.environ.items() if k not in ("SLOT_DIR", "PORT", "N_CPU_MOE")}
        out = subprocess.run([BASH, "scripts/serve.sh"], cwd=root, env=env, capture_output=True, text=True,
                             timeout=60, check=True).stdout.splitlines()
        model = Path(out[out.index("-m") + 1]).name
        launch = out[out.index("-m") + 2:out.index("--host")]
        entry = ondemand.load_config(ROOT / "models.json")["models"]["gemma4-26b-a4b"]
        self.assertEqual((entry["file"], entry["args"]), (model, launch))


class TimeoutOptions(unittest.TestCase):
    def run_serve(self, *args, idle=""):
        # A missing config stops even an unexpectedly accepted timeout before binding a port.
        with tempfile.TemporaryDirectory() as tmp:
            return subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "ondemand.py"), "--config",
                 str(Path(tmp) / "missing.json"), *args, "serve"],
                env={**os.environ, "ONDEMAND_IDLE_MINUTES": idle},
                capture_output=True, text=True, timeout=10,
            )

    def test_invalid_timeouts_are_usage_errors(self):
        for option, values in (("--idle-minutes", ("nan", "inf", "1e308", "0")),
                               ("--start-timeout", ("nan", "inf", "0", "-1"))):
            for value in values:
                with self.subTest(option=option, value=value):
                    result = self.run_serve(option, value)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn(option, result.stderr.split("error:")[-1])

    def test_model_limit_still_requires_at_least_one(self):
        result = self.run_serve("--max-models", "0")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("--max-models", result.stderr.split("error:")[-1])

    def test_idle_environment_and_flag_precedence(self):
        for value in ("nan", "invalid"):
            with self.subTest(value=value):
                result = self.run_serve(idle=value)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("--idle-minutes", result.stderr.split("error:")[-1])
        result = self.run_serve("--idle-minutes", "0.5", "--start-timeout", "0.2", idle="invalid")
        self.assertIn("missing.json", result.stderr)


class ControlCommand(unittest.TestCase):
    """`start`, `status` and `stop` as the owner and scripts run them, front door in the background."""

    def setUp(self):
        self.fx = Fixture(self)
        self.port = free_port()
        self.common = ["--port", str(self.port), "--config", str(self.fx.config_path),
                       "--llama-server", str(FAKE), "--models-dir", str(self.fx.models_dir),
                       "--log-dir", str(self.fx.log_dir), "--backend-port", str(free_port()),
                       "--idle-minutes", "5"]
        self.addCleanup(self.kill_front_door)

    def run_cmd(self, *args):
        result = subprocess.run([sys.executable, str(ROOT / "scripts" / "ondemand.py"), *self.common, *args],
                                capture_output=True, text=True, timeout=90)
        return result.returncode, result.stdout + result.stderr

    def front_door(self):
        try:
            return ondemand._call(self.port, "GET", "/ondemand/status", timeout=3)[1]
        except OSError:
            return None

    def kill_front_door(self):
        status = self.front_door()
        if status:
            ondemand._call(self.port, "POST", "/ondemand/stop", {})
            os.kill(status["pid"], signal.SIGTERM)
            wait_for(lambda: self.front_door() is None)

    def test_start_status_stop(self):
        self.assertEqual(self.run_cmd("status")[0], 3)
        self.assertEqual(self.run_cmd("stop"), (0, "front door not running; nothing to stop\n"))
        code, out = self.run_cmd("start", "b")
        self.assertEqual((code, out), (0, "started: b\n"), out)
        code, out = self.run_cmd("status")
        self.assertEqual(code, 0, out)
        self.assertIn("b: ready on port", out)
        code, out = self.run_cmd("start", "nope")
        self.assertEqual(code, 1)
        self.assertIn("unknown model 'nope'", out)
        self.assertEqual(self.run_cmd("stop"), (0, "stopped: b\n"))
        self.assertIn("no model loaded", self.run_cmd("status")[1])

    def test_ending_the_front_door_ends_its_models(self):
        # On Windows os.kill is TerminateProcess, so this is a hard kill: the job object takes the
        # models with it. Elsewhere it is SIGTERM, and the front door stops them on its way out.
        self.assertEqual(self.run_cmd("start", "a")[0], 0)
        status = self.front_door()
        model_port, model_pid = status["loaded"][0]["port"], status["loaded"][0]["pid"]
        # If it does outlive the front door, the test still ends it (this test started it).
        self.addCleanup(lambda: ondemand._port_in_use(model_port) and os.kill(model_pid, signal.SIGTERM))
        self.assertTrue(ondemand._port_in_use(model_port))
        os.kill(status["pid"], signal.SIGTERM)
        self.assertTrue(wait_for(lambda: not ondemand._port_in_use(model_port), 15),
                        "the model outlived its front door")


if __name__ == "__main__":
    unittest.main()
