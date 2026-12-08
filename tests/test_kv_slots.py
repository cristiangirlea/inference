"""scripts/kv_slots.py against a fake llama-server: no model, no GPU."""
import contextlib
import io
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import kv_slots  # noqa: E402

NO_SLOT_PATH = "This server does not support slots action. Start it with `--slot-save-path`"


class FakeServer:
    """Answers like llama-server b11321 and records every request as (method, path, body).

    slots_error: (status, message) for every /slots/ request. saved: n_saved to report (default: the
    warmed token count). completion_reply: raw bytes to send for /completion instead of JSON.
    later_total_slots: the count /props reports from its second read on (a restarted server).
    """

    def __init__(self, total_slots=4, slots_error=None, saved=None, completion_reply=None, later_total_slots=None):
        self.requests = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                first = not any(method == "GET" for method, _, _ in fake.requests)
                fake.requests.append(("GET", self.path, None))
                total = total_slots if first or later_total_slots is None else later_total_slots
                self.reply(200, {} if total is None else {"total_slots": total})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(("POST", self.path, body))
                if self.path.startswith("/slots/") and slots_error:
                    status, message = slots_error
                    self.reply(status, {"error": {"code": status, "message": message}})
                elif self.path == "/completion":
                    if completion_reply is not None:
                        self.reply(200, raw=completion_reply)
                    else:
                        self.reply(200, {"content": "", "tokens_cached": 1234, "timings": {"prompt_n": 1200}})
                elif "action=save" in self.path:
                    self.reply(200, {"id_slot": 0, "filename": body["filename"],
                                     "n_saved": 1234 if saved is None else saved, "n_written": 5678})
                elif "action=restore" in self.path:
                    self.reply(200, {"id_slot": 0, "filename": body["filename"], "n_restored": 1234, "n_read": 5678})
                else:
                    self.reply(200, {"id_slot": 0, "n_erased": 1234})

            def reply(self, status, payload=None, raw=None):
                data = raw if raw is not None else json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def posts(self):
        return [(path, body) for method, path, body in self.requests if method == "POST"]

    def close(self):
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.httpd = None


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = kv_slots.main(list(argv))
        except SystemExit as e:  # argparse errors
            code = e.code
    return code, [json.loads(line) for line in out.getvalue().splitlines()], err.getvalue()


class KvSlotsTest(unittest.TestCase):
    def setUp(self):
        self.server = FakeServer()
        self.addCleanup(lambda: self.server.close())
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def use(self, **kwargs):
        self.server.close()
        self.server = FakeServer(**kwargs)

    def prefix(self, data: bytes, name="prefix.txt"):
        path = self.tmp / name
        path.write_bytes(data)
        return str(path)

    def test_warm_sends_the_exact_text_then_saves(self):
        text = "You are reviewing this code.\r\n\r\n# file: a.py\nprint('é')\n\nQuestion:"
        code, steps, err = run("--url", self.server.url, "warm", "repo-a", self.prefix(text.encode("utf-8")))
        self.assertEqual(code, 0, err)
        self.assertEqual([m for m, _, _ in self.server.requests], ["GET", "POST", "GET", "POST"])
        self.assertEqual(self.server.posts(), [
            ("/completion", {"prompt": text, "n_predict": 0, "cache_prompt": True, "id_slot": 0}),
            ("/slots/0?action=save", {"filename": "repo-a.bin"})])
        self.assertEqual([s["step"] for s in steps], ["warm", "save"])
        self.assertEqual((steps[0]["processed_tokens"], steps[0]["slot_tokens"]), (1200, 1234))
        self.assertEqual((steps[1]["file"], steps[1]["tokens"], steps[1]["bytes"]), ("repo-a.bin", 1234, 5678))

    def test_restore_and_erase_use_the_chosen_slot(self):
        code, steps, _ = run("--url", self.server.url, "--slot", "3", "restore", "repo-a")
        self.assertEqual(code, 0)
        self.assertEqual(self.server.posts()[-1], ("/slots/3?action=restore", {"filename": "repo-a.bin"}))
        self.assertEqual(steps, [{"step": "restore", "slot": 3, "seconds": steps[0]["seconds"],
                                  "file": "repo-a.bin", "tokens": 1234, "bytes": 5678}])
        code, steps, _ = run("--url", self.server.url, "--slot", "3", "erase")
        self.assertEqual(code, 0)
        self.assertEqual(self.server.posts()[-1], ("/slots/3?action=erase", {}))
        self.assertEqual((steps[0]["slot"], steps[0]["tokens"]), (3, 1234))

    def test_slot_past_the_last_is_refused_before_any_change(self):
        # llama-server would map slot 4 of 4 onto slot 0.
        for argv in (("erase",), ("restore", "repo-a"), ("warm", "repo-a", self.prefix(b"text"))):
            with self.subTest(argv=argv[0]):
                code, steps, err = run("--url", self.server.url, "--slot", "4", *argv)
                self.assertEqual(code, 1)
                self.assertEqual(steps, [])
                self.assertIn("slot 4 does not exist: the server has 4 (0 to 3)", err)
        self.assertEqual(self.server.posts(), [])

    def test_a_server_restarted_with_fewer_slots_gets_no_save(self):
        self.use(later_total_slots=2)
        code, steps, err = run("--url", self.server.url, "--slot", "3", "warm", "repo-a", self.prefix(b"text"))
        self.assertEqual(code, 1)
        self.assertEqual([s["step"] for s in steps], ["warm"])
        self.assertIn("slot 3 does not exist: the server has 2", err)
        self.assertEqual([path for path, _ in self.server.posts()], ["/completion"])

    def test_url_comes_from_llm_url(self):
        with mock.patch.dict("os.environ", {"LLM_URL": self.server.url + "/"}):
            code, _, _ = run("erase")
        self.assertEqual(code, 0)
        self.assertEqual(self.server.posts(), [("/slots/0?action=erase", {})])

    def test_bad_names_are_refused_before_any_request(self):
        for name in ("../escape", "a/b", "a\\b", "", ".hidden", "x" * 101, "a b", "repo..v1", "repo."):
            with self.subTest(name=name):
                code, _, err = run("--url", self.server.url, "restore", name)
                self.assertEqual(code, 2)
                self.assertIn("NAME", err)
        self.assertEqual(self.server.requests, [])

    def test_longest_and_dotted_names_are_accepted(self):
        for name in ("x" * 100, "repo.v1", "a_b-c"):
            with self.subTest(name=name):
                code, _, err = run("--url", self.server.url, "restore", name)
                self.assertEqual(code, 0, err)
                self.assertEqual(self.server.posts()[-1][1], {"filename": f"{name}.bin"})

    def test_negative_slot_is_refused(self):
        code, _, _ = run("--url", self.server.url, "--slot", "-1", "erase")
        self.assertEqual(code, 2)
        self.assertEqual(self.server.requests, [])

    def test_empty_missing_or_non_utf8_prefix_fails_without_a_request(self):
        for path in (self.prefix(b"", "empty.txt"), str(self.tmp / "missing.txt"), self.prefix(b"\xff\xfe x", "bad.txt")):
            with self.subTest(path=Path(path).name):
                code, steps, err = run("--url", self.server.url, "warm", "repo-a", path)
                self.assertEqual(code, 1)
                self.assertEqual(steps, [])
                self.assertTrue(err.startswith("kv_slots: "))
        self.assertEqual(self.server.requests, [])

    def test_server_without_slot_save_path_gets_the_serve_sh_hint(self):
        self.use(slots_error=(501, NO_SLOT_PATH))
        code, steps, err = run("--url", self.server.url, "warm", "repo-a", self.prefix(b"text"))
        self.assertEqual(code, 1)
        self.assertEqual([s["step"] for s in steps], ["warm"])  # warmed, then the save was refused
        self.assertIn(f"HTTP 501 {NO_SLOT_PATH} (scripts/serve.sh: set SLOT_DIR)", err)

    def test_other_errors_get_no_hint(self):
        self.use(slots_error=(501, "Unable to save slot: unknown error"))
        code, _, err = run("--url", self.server.url, "restore", "repo-a")
        self.assertEqual(code, 1)
        self.assertIn("HTTP 501 Unable to save slot: unknown error", err)
        self.assertNotIn("SLOT_DIR", err)

    def test_a_slot_used_between_warm_and_save_is_reported(self):
        self.use(saved=1300)
        code, steps, err = run("--url", self.server.url, "warm", "repo-a", self.prefix(b"text"))
        self.assertEqual(code, 1)
        self.assertEqual([s["step"] for s in steps], ["warm", "save"])
        self.assertIn("the slot changed between warm and save (1234 tokens warmed, 1300 saved)", err)

    def test_a_failed_warm_saves_nothing(self):
        for reply in (b"<html>not json</html>", b"[1, 2]"):
            with self.subTest(reply=reply):
                self.use(completion_reply=reply)
                code, steps, err = run("--url", self.server.url, "warm", "repo-a", self.prefix(b"text"))
                self.assertEqual(code, 1)
                self.assertEqual(steps, [])
                self.assertIn("/completion", err)
                self.assertEqual([path for path, _ in self.server.posts()], ["/completion"])

    def test_a_server_without_a_slot_count_is_refused(self):
        for total in (None, 0, "4", True):
            with self.subTest(total=total):
                self.use(total_slots=total)
                code, _, err = run("--url", self.server.url, "erase")
                self.assertEqual(code, 1)
                self.assertIn("/props: no slot count", err)
                self.assertEqual(self.server.posts(), [])

    def test_an_error_message_that_is_not_text_falls_back_to_the_reason(self):
        self.use(slots_error=(500, None))
        code, _, err = run("--url", self.server.url, "erase")
        self.assertEqual(code, 1)
        self.assertIn("HTTP 500 Internal Server Error", err)

    def test_an_upper_case_scheme_is_accepted(self):
        code, _, err = run("--url", self.server.url.replace("http://", "HTTP://"), "erase")
        self.assertEqual(code, 0, err)

    def test_no_server_is_reported(self):
        url = self.server.url
        self.server.close()
        code, _, err = run("--url", url, "erase")
        self.assertEqual(code, 1)
        self.assertIn(f"no server at {url}", err)

    def test_url_without_a_scheme_is_refused(self):
        code, _, err = run("--url", "127.0.0.1:8081", "erase")
        self.assertEqual(code, 2)
        self.assertIn("--url must start with http://", err)

    def test_an_unparseable_url_is_an_error_not_a_traceback(self):
        code, _, err = run("--url", "http://[::1", "erase")
        self.assertEqual(code, 1)
        self.assertTrue(err.startswith("kv_slots: "), err)

    def test_the_command_line_runs_as_documented(self):
        import subprocess
        script = Path(kv_slots.__file__)
        result = subprocess.run([sys.executable, "-I", str(script), "--url", self.server.url, "erase"],
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["step"], "erase")


if __name__ == "__main__":
    unittest.main()
