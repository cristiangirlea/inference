"""scripts/kv_slots.py against a fake llama-server: no model, no GPU."""
import contextlib
import io
import json
import os
import struct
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
    tokenize_reply: what /tokenize returns (default {"tokens": [1, 2, 3, 4, 5, 6]}).
    """

    def __init__(self, total_slots=4, slots_error=None, saved=None, completion_reply=None, later_total_slots=None,
                 tokenize_reply=None):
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
                elif self.path == "/tokenize":
                    self.reply(200, {"tokens": [1, 2, 3, 4, 5, 6]} if tokenize_reply is None else tokenize_reply)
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


class Wrapped:
    """A file whose read(n) passes through on_read(path, n, data), for open() in saved_tokens."""

    real_open = open

    def __init__(self, path, mode, on_read):
        self.path, self.f, self.on_read = path, Wrapped.real_open(path, mode), on_read

    @classmethod
    def hook(cls, on_read):
        return lambda path, mode="r": cls(path, mode, on_read)

    def read(self, n):
        return self.on_read(self.path, n, self.f.read(n))

    def fileno(self):
        return self.f.fileno()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.f.close()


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

    def slot_file(self, name, tokens=(), magic=0x67677371, version=3, count=None, plain=False, packed=None):
        # As llama-server b11321 saves: the file's int32 list is -1, 1, n, the n tokens, 0 media.
        if packed is None:
            packed = list(tokens) if plain else [-1, 1, len(tokens), *tokens, 0]
        folder = self.tmp / "slots"
        folder.mkdir(exist_ok=True)
        count = len(packed) if count is None else count
        (folder / name).write_bytes(struct.pack(f"<III{len(packed)}i", magic, version, count, *packed) + b"state")
        return str(folder)

    def longest(self, *extra, prompt=b"the prompt"):
        return run("--url", self.server.url, *extra, "restore", "--longest", self.prefix(prompt, "prompt.txt"),
                   "--dir", str(self.tmp / "slots"))

    def test_longest_restores_the_longest_saved_prefix(self):
        # The fake tokenizes every prompt as 1 2 3 4 5 6.
        self.slot_file("short.bin", [1, 2])
        self.slot_file("longer.bin", [1, 2, 3, 4])
        self.slot_file("whole.bin", [1, 2, 3, 4, 5, 6])
        self.slot_file("other.bin", [1, 2, 9, 4, 5])
        self.slot_file("past-the-end.bin", [1, 2, 3, 4, 5, 6, 7])
        code, steps, err = self.longest("--slot", "2", prompt="Système\r\nQuestion:".encode("utf-8"))
        self.assertEqual(code, 0, err)
        self.assertEqual(self.server.requests[0], ("POST", "/tokenize", {
            "content": "Système\r\nQuestion:", "add_special": True, "parse_special": True}))
        self.assertEqual([m for m, _, _ in self.server.requests], ["POST", "GET", "POST"])
        self.assertEqual(self.server.posts()[-1], ("/slots/2?action=restore", {"filename": "whole.bin"}))
        self.assertEqual(steps[0], {"step": "pick", "file": "whole.bin", "tokens": 6, "prompt_tokens": 6,
                                    "candidates": 5, "skipped": 0})
        self.assertEqual((steps[1]["step"], steps[1]["slot"]), ("restore", 2))

    def test_longest_prefers_the_longer_of_two_partial_matches(self):
        self.slot_file("a.bin", [1, 2, 3])
        self.slot_file("b.bin", [1])
        self.slot_file("c.bin", [1, 2, 9, 4, 5])  # longer, but not a prefix
        code, steps, err = self.longest()
        self.assertEqual(code, 0, err)
        self.assertEqual((steps[0]["file"], steps[0]["tokens"]), ("a.bin", 3))

    def test_longest_reads_a_plain_token_list_from_an_older_server(self):
        self.slot_file("old.bin", [1, 2, 3, 4, 5], plain=True)
        self.slot_file("new.bin", [1, 2, 3])
        code, steps, err = self.longest()
        self.assertEqual(code, 0, err)
        self.assertEqual((steps[0]["file"], steps[0]["tokens"]), ("old.bin", 5))

    def test_longest_with_no_match_exits_3_and_restores_nothing(self):
        self.slot_file("other.bin", [7, 8])
        code, steps, err = self.longest()
        self.assertEqual(code, 3, err)
        self.assertEqual(steps, [{"step": "pick", "file": None, "tokens": 0, "prompt_tokens": 6,
                                  "candidates": 1, "skipped": 0}])
        self.assertEqual([path for path, _ in self.server.posts()], ["/tokenize"])

    def test_longest_skips_files_that_are_not_slot_files(self):
        folder = self.tmp / "slots"
        self.slot_file("magic.bin", [1, 2], magic=0x12345678)
        self.slot_file("version.bin", [1, 2], version=2)
        self.slot_file("truncated.bin", [1, 2], count=10_000_000)  # claims 40 MB of tokens
        self.slot_file("empty-list.bin", [])
        self.slot_file("empty-plain.bin", plain=True)
        self.slot_file("record-version.bin", packed=[-1, 2, 2, 1, 2, 0])
        self.slot_file("record-count.bin", packed=[-1, 1, 5, 1, 2, 0])
        self.slot_file("record-short.bin", packed=[-1, 1, 0])
        self.slot_file("with-image.bin", packed=[-1, 1, 2, 1, 2, 1, 0])
        self.slot_file("bad name.bin", [1, 2])
        self.slot_file("repo..v1.bin", [1, 2])
        self.slot_file("notes.txt", [1, 2])  # not *.bin: not looked at
        (folder / "short.bin").write_bytes(b"ggsq")
        (folder / "dir.bin").mkdir()
        code, steps, err = self.longest()
        self.assertEqual(code, 3, err)
        self.assertEqual((steps[0]["candidates"], steps[0]["skipped"]), (0, 13))
        self.slot_file("good.bin", [1, 2])
        code, steps, err = self.longest()
        self.assertEqual(code, 0, err)
        self.assertEqual((steps[0]["file"], steps[0]["candidates"]), ("good.bin", 1))

    def test_longest_never_picks_a_name_the_server_refuses(self):
        self.slot_file("repo..bin", [1, 2, 3, 4])  # NAME "repo." would be "repo..bin" on the server
        self.slot_file("ok.bin", [1, 2])
        code, steps, err = self.longest()
        self.assertEqual(code, 0, err)
        self.assertEqual(self.server.posts()[-1], ("/slots/0?action=restore", {"filename": "ok.bin"}))
        self.assertEqual((steps[0]["candidates"], steps[0]["skipped"]), (1, 1))

    def test_longest_reads_no_more_than_the_prompt_length_of_a_longer_file(self):
        self.slot_file("long.bin", list(range(1, 50_001)))
        self.slot_file("long-plain.bin", list(range(1, 50_001)), plain=True)
        reads = []
        with mock.patch("builtins.open", Wrapped.hook(lambda path, n, data: reads.append(n) or data)):
            code, steps, err = self.longest()
        self.assertEqual(code, 3, err)
        self.assertEqual((steps[0]["candidates"], steps[0]["skipped"]), (2, 0))
        self.assertLessEqual(max(reads), 12)

    def test_a_file_cut_short_after_the_size_check_is_skipped(self):
        self.slot_file("a.bin", [1, 2, 3])
        self.slot_file("b.bin", [1])
        cut = Wrapped.hook(lambda path, n, data: data[:-1] if Path(path).name == "a.bin" and n > 12 else data)
        with mock.patch("builtins.open", cut):
            code, steps, err = self.longest()
        self.assertEqual(code, 0, err)
        self.assertEqual((steps[0]["file"], steps[0]["skipped"]), ("b.bin", 1))

    @unittest.skipUnless(os.name == "nt", "file names are case-sensitive here")
    def test_an_upper_case_extension_is_read_on_windows(self):
        self.slot_file("repo.BIN", [1, 2])
        code, steps, err = self.longest()
        self.assertEqual(code, 0, err)
        self.assertEqual(self.server.posts()[-1], ("/slots/0?action=restore", {"filename": "repo.bin"}))

    def test_an_unreadable_file_is_skipped_but_an_unreadable_folder_fails(self):
        self.slot_file("a.bin", [1, 2])
        self.slot_file("b.bin", [1])
        real_open = open

        def refuse_a(path, *args, **kwargs):
            if Path(path).name == "a.bin":
                raise PermissionError("denied")
            return real_open(path, *args, **kwargs)

        with mock.patch("builtins.open", refuse_a):
            code, steps, err = self.longest()
        self.assertEqual(code, 0, err)
        self.assertEqual((steps[0]["file"], steps[0]["skipped"]), ("b.bin", 1))
        with mock.patch.object(Path, "iterdir", side_effect=PermissionError("denied")):
            code, steps, err = self.longest()
        self.assertEqual(code, 1)
        self.assertEqual(steps, [])
        self.assertIn("denied", err)

    def test_longest_folder_comes_from_slot_dir(self):
        folder = self.slot_file("a.bin", [1, 2])
        with mock.patch.dict("os.environ", {"SLOT_DIR": folder}):
            code, steps, err = run("--url", self.server.url, "restore", "--longest", self.prefix(b"p", "prompt.txt"))
        self.assertEqual(code, 0, err)
        self.assertEqual(steps[0]["file"], "a.bin")

    def test_restore_takes_a_name_or_longest_not_both_or_neither(self):
        prompt = self.prefix(b"p", "prompt.txt")
        for argv in (("restore",), ("restore", "repo-a", "--longest", prompt, "--dir", str(self.tmp))):
            with self.subTest(argv=argv):
                code, _, err = run("--url", self.server.url, *argv)
                self.assertEqual(code, 2)
                self.assertIn("give NAME or --longest PROMPT_FILE", err)
        with mock.patch.dict("os.environ"):
            os.environ.pop("SLOT_DIR", None)
            code, _, err = run("--url", self.server.url, "restore", "--longest", prompt)
        self.assertEqual(code, 2)
        self.assertIn("give --dir or set SLOT_DIR", err)
        self.assertEqual(self.server.requests, [])

    def test_longest_fails_before_any_request_on_a_bad_folder_or_prompt(self):
        self.slot_file("a.bin", [1])
        for prompt, folder in ((b"", "slots"), (b"p", "missing")):
            with self.subTest(prompt=prompt, folder=folder):
                code, steps, err = run("--url", self.server.url, "restore", "--longest",
                                       self.prefix(prompt, "prompt.txt"), "--dir", str(self.tmp / folder))
                self.assertEqual(code, 1)
                self.assertEqual(steps, [])
                self.assertTrue(err.startswith("kv_slots: "), err)
        self.assertEqual(self.server.requests, [])

    def test_longest_refuses_an_odd_tokenize_reply(self):
        self.slot_file("a.bin", [1])
        for reply in ({}, {"tokens": "1 2"}, {"tokens": [1, True]}, {"tokens": [{"id": 1, "piece": "a"}]}):
            with self.subTest(reply=reply):
                self.use(tokenize_reply=reply)
                code, steps, err = self.longest()
                self.assertEqual(code, 1)
                self.assertIn("/tokenize: unexpected reply", err)
                self.assertEqual([path for path, _ in self.server.posts()], ["/tokenize"])

    def test_longest_checks_the_slot_before_restoring(self):
        self.slot_file("a.bin", [1])
        code, steps, err = self.longest("--slot", "4")
        self.assertEqual(code, 1)
        self.assertIn("slot 4 does not exist", err)
        self.assertEqual([path for path, _ in self.server.posts()], ["/tokenize"])

    def test_the_command_line_runs_as_documented(self):
        import subprocess
        script = Path(kv_slots.__file__)
        result = subprocess.run([sys.executable, "-I", str(script), "--url", self.server.url, "erase"],
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["step"], "erase")


if __name__ == "__main__":
    unittest.main()
