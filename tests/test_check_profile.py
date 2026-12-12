"""Exercise the profile checker with independent loopback chat and embedding endpoints."""

import contextlib
import http.client
import http.server
import io
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "check_profile.py"
sys.path.insert(0, str(SCRIPT.parent))
import check_profile  # noqa: E402


CHAT_MODEL = "test-chat"
EMBED_MODEL = "test-embed"
CHAT_PATH = "/chat-api/v1/chat/completions"
EMBED_PATH = "/embed-api/v1/embeddings"
FIXTURE_CALL = {"type": "function", "id": "fixture-call-13", "function": {
    "name": "get_fixture_code", "arguments": '{"fixture":"blue"}',
}}


def completion(content=None, *, model=CHAT_MODEL, **fields):
    return {"model": model, "choices": [{"message": {"role": "assistant", "content": content, **fields}}]}


def embedding(values=None):
    return {"model": EMBED_MODEL, "data": [{"index": 0, "embedding": [0.2, 0.3, 0.4] if values is None else values}]}


class EndpointFixture:
    def __init__(self, test, *responses):
        self.requests = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(handler):
                payload = json.loads(handler.rfile.read(int(handler.headers["Content-Length"])))
                index = len(self.requests)
                self.requests.append((handler.path, handler.headers.get("Authorization"), payload))
                if index >= len(responses):
                    handler.send_error(500)
                    return
                response = responses[index]
                if callable(response):
                    response(handler)
                    return
                status, headers, body = response if isinstance(response, tuple) else (200, {}, response)
                if not isinstance(body, bytes):
                    body = json.dumps(body).encode()
                handler.send_response(status)
                handler.send_header("Content-Length", str(len(body)))
                for name, value in headers.items():
                    handler.send_header(name, value)
                handler.end_headers()
                handler.wfile.write(body)

            def log_message(self, fmt, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        self.url = f"http://127.0.0.1:{server.server_port}"

        def stop():
            server.shutdown()
            server.server_close()
            thread.join(5)

        test.addCleanup(stop)


class ProfileTest(unittest.TestCase):
    def profile_args(self, chat_url, embed_url, *args):
        return [
            "--chat-url", chat_url + "/chat-api/v1/", "--chat-model", CHAT_MODEL,
            "--embedding-url", embed_url + "/embed-api/v1", "--embedding-model", EMBED_MODEL,
            "--embedding-dimensions", "3", *args,
        ]

    def run_profile(self, chat_url, embed_url, *args, keys=None):
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, keys or {}, clear=True), contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            try:
                code = check_profile.main(self.profile_args(chat_url, embed_url, *args))
            except SystemExit as error:
                code = error.code
        return code, [json.loads(line) for line in stdout.getvalue().splitlines()], stderr.getvalue()

    def test_round_trip_routes_and_validates_both_endpoints(self):
        chat = EndpointFixture(self, completion("READY"), completion(tool_calls=[FIXTURE_CALL]),
                               completion("The code is LANTERN-4962."))
        embed = EndpointFixture(self, embedding())
        code, records, stderr = self.run_profile(chat.url, embed.url, keys={
            "PROFILE_CHAT_API_KEY": "fake-chat-key", "PROFILE_EMBEDDING_API_KEY": "fake-embed-key",
            "OPENAI_API_KEY": "ignored-default-key",
        })
        self.assertEqual((code, stderr), (0, ""))
        self.assertEqual([(rec["check"], rec["status"], rec["model"]) for rec in records], [
            ("chat", "passed", CHAT_MODEL), ("tool_call", "passed", CHAT_MODEL),
            ("tool_result", "passed", CHAT_MODEL), ("embedding", "passed", EMBED_MODEL),
        ])
        self.assertTrue(all(rec["elapsed_ms"] >= 0 for rec in records))
        self.assertEqual(records[3]["dimensions"], 3)
        self.assertEqual([(path, auth, payload["model"]) for path, auth, payload in chat.requests],
                         [(CHAT_PATH, "Bearer fake-chat-key", CHAT_MODEL)] * 3)
        self.assertEqual(chat.requests[0][2]["messages"], [{"role": "user", "content": "Reply with the single word READY."}])
        self.assertEqual(chat.requests[1][2]["tools"][0]["function"]["name"], "get_fixture_code")
        self.assertEqual(chat.requests[1][2]["tool_choice"], "auto")
        self.assertEqual(chat.requests[2][2]["tool_choice"], "none")
        self.assertEqual(chat.requests[2][2]["messages"], [
            *chat.requests[1][2]["messages"], {"role": "assistant", "tool_calls": [FIXTURE_CALL]},
            {"role": "tool", "tool_call_id": "fixture-call-13", "content": "LANTERN-4962"},
        ])
        self.assertEqual(embed.requests, [(EMBED_PATH, "Bearer fake-embed-key", {
            "model": EMBED_MODEL, "input": "A paper boat floats in a blue basin.", "encoding_format": "float",
        })])
        self.assertNotIn("key", str(records))

    def test_missing_tool_skips_only_the_dependent_request(self):
        chat = EndpointFixture(self, completion("READY"), completion("I have no tools"))
        embed = EndpointFixture(self, embedding())
        code, records, stderr = self.run_profile(chat.url, embed.url, keys={"OPENAI_API_KEY": "ignored-default-key"})
        self.assertEqual((code, stderr), (1, ""))
        self.assertEqual([rec["status"] for rec in records], ["passed", "failed", "skipped", "passed"])
        self.assertIn("no tool call", records[1]["error"])
        self.assertEqual([auth for _, auth, _ in chat.requests + embed.requests], [None, None, None])

    def test_invalid_tool_arguments_are_not_used(self):
        for arguments, error in [("{", "malformed"), ('{"fixture":"red"}', "unexpected")]:
            with self.subTest(arguments=arguments):
                call = {**FIXTURE_CALL, "function": {**FIXTURE_CALL["function"], "arguments": arguments}}
                chat = EndpointFixture(self, completion("READY"), completion(tool_calls=[call]))
                embed = EndpointFixture(self, embedding())
                code, records, _ = self.run_profile(chat.url, embed.url)
                self.assertEqual(code, 1)
                self.assertIn(error, records[1]["error"])
                self.assertEqual(records[2]["status"], "skipped")
                self.assertEqual(len(chat.requests), 2)

    def test_assistant_must_read_the_fixture_result(self):
        chat = EndpointFixture(self, completion("READY"), completion(tool_calls=[FIXTURE_CALL]),
                               completion("A different code."))
        embed = EndpointFixture(self, embedding())
        code, records, _ = self.run_profile(chat.url, embed.url)
        self.assertEqual(code, 1)
        self.assertIn("did not return the fixture code", records[2]["error"])

    def test_malformed_reply_and_wrong_identity(self):
        chat = EndpointFixture(self, (200, {}, b"{"), completion(tool_calls=[FIXTURE_CALL], model="another-model"))
        embed = EndpointFixture(self, {"data": []})
        code, records, _ = self.run_profile(chat.url, embed.url)
        self.assertEqual(code, 1)
        self.assertIn("malformed JSON", records[0]["error"])
        self.assertIn("does not match", records[1]["error"])
        self.assertIn("missing model identity", records[3]["error"])
        self.assertNotIn("another-model", str(records))

    def test_embedding_requires_exact_dimensions_and_finite_numbers(self):
        for values, expected in [([1.0], "expected 3 embedding dimensions"),
                                 ([0, 1, float("nan")], "malformed JSON"), ([0, 1, True], "non-numeric")]:
            with self.subTest(values=values):
                chat = EndpointFixture(self, completion("READY"), completion(tool_calls=[FIXTURE_CALL]), completion("LANTERN-4962"))
                embed = EndpointFixture(self, embedding(values))
                code, records, _ = self.run_profile(chat.url, embed.url)
                self.assertEqual(code, 1)
                self.assertIn(expected, records[3]["error"])

        chat = EndpointFixture(self, completion("READY"), completion(tool_calls=[FIXTURE_CALL]), completion("LANTERN-4962"))
        embed = EndpointFixture(self, (200, {}, b'{"model":"test-embed","data":[{"index":0,"embedding":[0,1,1e400]}]}'))
        code, records, _ = self.run_profile(chat.url, embed.url)
        self.assertEqual(code, 1)
        self.assertIn("non-finite", records[3]["error"])

    def test_refuses_oversized_and_truncated_bodies(self):
        def truncated(handler):
            body = json.dumps(completion("READY")).encode()
            handler.send_response(200)
            handler.send_header("Content-Length", str(len(body) + 1))
            handler.end_headers()
            handler.wfile.write(body)

        chat = EndpointFixture(self, truncated, (200, {}, b" " * (1024 * 1024 + 1)))
        embed = EndpointFixture(self, embedding())
        code, records, _ = self.run_profile(chat.url, embed.url)
        self.assertEqual(code, 1)
        self.assertIn("incomplete HTTP response body", records[0]["error"])
        self.assertIn("response exceeds the size limit", records[1]["error"])

    def test_report_http_errors_without_following_redirect_or_echoing_body(self):
        embed = EndpointFixture(self, (404, {}, b"hidden-error-detail"))
        chat = EndpointFixture(self, (307, {"Location": embed.url + "/redirect"}, b""), (400, {}, b"hidden-error-detail"))
        code, records, _ = self.run_profile(chat.url, embed.url, keys={"PROFILE_CHAT_API_KEY": "fake-chat-key"})
        self.assertEqual(code, 1)
        self.assertEqual([records[i]["error"] for i in (0, 1, 3)], ["HTTP 307", "HTTP 400", "HTTP 404"])
        self.assertNotIn("hidden-error-detail", str(records))
        self.assertEqual([(path, auth) for path, auth, _ in embed.requests], [(EMBED_PATH, None)])

    def test_unavailable_endpoint(self):
        # Closing the reserved port makes it refuse connections. An open, bound-only socket
        # can silently drop connection attempts on Windows instead.
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            chat_url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        embed = EndpointFixture(self, embedding())
        code, records, _ = self.run_profile(chat_url, embed.url, "--timeout", "3")
        self.assertEqual(code, 1)
        self.assertIn("endpoint unavailable", records[0]["error"])
        self.assertEqual(records[3]["status"], "passed")

    def test_timeout_during_response(self):
        def hang(handler):
            handler.connection.settimeout(3)
            handler.rfile.read(1)  # Wait for the timed-out client to close.

        chat = EndpointFixture(self, hang, completion("I have no tools"))
        embed = EndpointFixture(self, embedding())
        code, records, _ = self.run_profile(chat.url, embed.url, "--timeout", "0.5")
        self.assertEqual(code, 1)
        self.assertIn("request timed out", records[0]["error"])
        self.assertEqual(records[3]["status"], "passed")

    def test_cancellation_closes_connection_and_stops_probes(self):
        request_arrived, disconnected = threading.Event(), threading.Event()

        def hang(handler):
            handler.connection.settimeout(5)
            request_arrived.set()
            if handler.rfile.read(1) == b"":
                disconnected.set()

        def interrupt(_conn):
            self.assertTrue(request_arrived.wait(5))
            signal.raise_signal(signal.SIGINT)

        chat = EndpointFixture(self, hang)
        embed = EndpointFixture(self, embedding())
        with patch.object(http.client.HTTPConnection, "getresponse", interrupt):
            code, records, stderr = self.run_profile(chat.url, embed.url)
        self.assertEqual((code, stderr), (130, ""))
        self.assertEqual([(rec["check"], rec["status"]) for rec in records], [("chat", "cancelled")])
        self.assertTrue(disconnected.wait(5))
        self.assertEqual(len(chat.requests), 1)
        self.assertEqual(embed.requests, [])

    @unittest.skipIf(os.name == "nt", "POSIX process SIGINT delivery")
    def test_sigint_interrupts_a_waiting_cli_request(self):
        request_arrived, disconnected = threading.Event(), threading.Event()

        def hang(handler):
            handler.connection.settimeout(10)
            request_arrived.set()
            if handler.rfile.read(1) == b"":
                disconnected.set()

        chat = EndpointFixture(self, hang)
        embed = EndpointFixture(self, embedding())
        environment = os.environ.copy()
        environment.pop("PROFILE_CHAT_API_KEY", None)
        environment.pop("PROFILE_EMBEDDING_API_KEY", None)
        with subprocess.Popen([sys.executable, str(SCRIPT), *self.profile_args(chat.url, embed.url)],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=environment) as process:
            try:
                self.assertTrue(request_arrived.wait(5))
                process.send_signal(signal.SIGINT)
                stdout, stderr = process.communicate(timeout=5)
            finally:
                if process.poll() is None:
                    process.kill()
        self.assertEqual((process.returncode, stderr), (130, ""))
        self.assertEqual(json.loads(stdout)["status"], "cancelled")
        self.assertTrue(disconnected.wait(5))
        self.assertEqual((len(chat.requests), len(embed.requests)), (1, 0))

    def test_invalid_configuration_prevents_all_requests(self):
        chat = EndpointFixture(self, completion("READY"))
        embed = EndpointFixture(self, embedding())
        for extra in [("--embedding-url", "ftp://example.invalid/v1"), ("--embedding-dimensions", "0"),
                      ("--chat-model", ""), ("--timeout", "nan"), ("--timeout", "1e100")]:
            with self.subTest(extra=extra):
                code, records, stderr = self.run_profile(chat.url, embed.url, *extra)
                self.assertEqual((code, records), (2, []))
                self.assertIn("error:", stderr)
        for invalid_url in ("http://user:fake-url-key@127.0.0.1/v1", "http://@127.0.0.1/v1",
                            embed.url + "?a=b", embed.url + "#v1", embed.url + "/caf\u00e9", "http://127.0.0.1:0/v1"):
            with self.subTest(url=invalid_url):
                code, records, stderr = self.run_profile(chat.url, embed.url, "--embedding-url", invalid_url)
                self.assertEqual((code, records), (2, []))
                self.assertIn("without credentials, query or fragment", stderr)
                self.assertNotIn("fake-url-key", stderr)
        for invalid_key in ("fake key", "fake\u00f6key", "fake\r\nX-Test: injection"):
            with self.subTest(key=invalid_key):
                code, records, stderr = self.run_profile(chat.url, embed.url, keys={"PROFILE_EMBEDDING_API_KEY": invalid_key})
                self.assertEqual((code, records), (2, []))
                self.assertIn("single ASCII bearer token", stderr)
                self.assertNotIn(invalid_key, stderr)
        for remote_base in ("http://example.invalid", "http://localhost.example.invalid"):
            with self.subTest(url=remote_base):
                code, records, stderr = self.run_profile(chat.url, remote_base, keys={
                    "PROFILE_EMBEDDING_API_KEY": "fake-key-never-logged",
                })
                self.assertEqual((code, records), (2, []))
                self.assertIn("requires an HTTPS or loopback endpoint", stderr)
                self.assertNotIn("fake-key-never-logged", stderr)
        self.assertEqual(chat.requests + embed.requests, [])

    def test_https_key_is_allowed_for_explicit_remote_endpoint(self):
        chat = EndpointFixture(self, completion("READY"), completion("I have no tools"))
        # Stop at the HTTPS transport boundary. This test never connects to a remote host.
        with patch.object(http.client.HTTPSConnection, "request", autospec=True,
                          side_effect=ConnectionRefusedError) as request:
            code, records, stderr = self.run_profile(chat.url, "https://example.invalid", keys={
                "PROFILE_EMBEDDING_API_KEY": "fake-https-key",
            })
        self.assertEqual((code, stderr), (1, ""))
        self.assertEqual(records[3]["status"], "failed")
        self.assertIn("endpoint unavailable", records[3]["error"])
        self.assertEqual(request.call_args.kwargs["headers"]["Authorization"], "Bearer fake-https-key")
        self.assertEqual([auth for _, auth, _ in chat.requests], [None, None])

    def test_recognizes_localhost_and_ipv6_loopback_without_dns(self):
        self.assertTrue(check_profile.loopback("localhost"))
        self.assertTrue(check_profile.loopback("::1"))

    def test_bracketed_ipv6_uses_the_expected_host_and_port(self):
        for url, transport, port in [("http://[::1]/v1", http.client.HTTPConnection, 80),
                                     ("https://[::1]/v1", http.client.HTTPSConnection, 443),
                                     ("http://[::1]:8000/v1", http.client.HTTPConnection, 8000)]:
            with self.subTest(url=url):
                endpoint = check_profile.Endpoint(check_profile.api_base(url), CHAT_MODEL, None, 1)
                with patch.object(transport, "request", autospec=True, side_effect=ConnectionRefusedError) as request:
                    with self.assertRaises(check_profile.ProfileError):
                        endpoint.post("/chat/completions")
                conn = request.call_args.args[0]
                self.assertEqual((conn.host, conn.port), ("::1", port))


if __name__ == "__main__":
    unittest.main()
