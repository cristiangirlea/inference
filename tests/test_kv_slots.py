"""scripts/kv_slots.py against a fake llama-server: no model, no GPU."""
import contextlib
import hashlib
import io
import json
import math
import os
import socket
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
    tokenize_reply: what /tokenize returns (default {"tokens": [1, 2, 3, 4, 5, 6]}); tokenizer: a function of
    the text to use instead. embed: a function from text to vector for /v1/embeddings, reported as
    embed_model (a name, or a function of the text); embed_reply: a raw reply for it instead. restored:
    a function from file name to the n_restored to report (default 1234); restore_extra: fields that
    replace the restore reply's.
    """

    def __init__(self, total_slots=4, slots_error=None, saved=None, completion_reply=None, later_total_slots=None,
                 tokenize_reply=None, tokenizer=None, embed=None, embed_model="fake-embed", embed_reply=None, restored=None,
                 restore_extra=None):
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
                elif self.path == "/tokenize" and tokenizer:
                    self.reply(200, {"tokens": tokenizer(body["content"])})
                elif self.path == "/tokenize":
                    self.reply(200, {"tokens": [1, 2, 3, 4, 5, 6]} if tokenize_reply is None else tokenize_reply)
                elif self.path == "/v1/embeddings" and embed_reply is not None:
                    self.reply(200, embed_reply)
                elif self.path == "/v1/embeddings":
                    model = embed_model(body["input"]) if callable(embed_model) else embed_model
                    self.reply(200, {"model": model, "object": "list",
                                     "data": [{"index": 0, "object": "embedding", "embedding": embed(body["input"])}]})
                elif self.path == "/completion":
                    if completion_reply is not None:
                        self.reply(200, raw=completion_reply)
                    else:
                        self.reply(200, {"content": "", "tokens_cached": 1234, "timings": {"prompt_n": 1200}})
                elif "action=save" in self.path:
                    self.reply(200, {"id_slot": 0, "filename": body["filename"],
                                     "n_saved": 1234 if saved is None else saved, "n_written": 5678})
                elif "action=restore" in self.path:
                    slot = int(self.path.split("/")[2].split("?")[0])
                    count = 1234 if restored is None else restored(body["filename"])
                    self.reply(200, {"id_slot": slot, "filename": body["filename"], "n_restored": count, "n_read": 5678,
                                     **(restore_extra or {})})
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


def by_char(text):
    return [ord(c) for c in text]


def topic(text):
    # Three directions: alpha, beta, anything else.
    return [1.0, 0.0, 0.0] if "alpha" in text else [0.0, 1.0, 0.0] if "beta" in text else [0.0, 0.0, 1.0]


def at_cosine(c):
    # A unit vector whose cosine with (0, 1, 0), a beta task, is c.
    return [math.sqrt(1 - c * c), c, 0.0]


class RouteTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.slots = self.tmp / "slots"
        self.slots.mkdir()
        no_model = mock.patch.object(kv_slots, "EMBED_MODEL", "")  # an exported $EMBED_MODEL stays out
        no_model.start()
        self.addCleanup(no_model.stop)
        self.server = None
        self.use()
        self.addCleanup(lambda: self.server.close())

    def use(self, **kwargs):
        if self.server:
            self.server.close()
        # Like llama-server: a restore reports the tokens the named file holds.
        restored = lambda filename: len(kv_slots.saved_tokens(self.slots / filename, 10**6))
        self.server = FakeServer(**{"tokenizer": by_char, "embed": topic, "restored": restored, **kwargs})

    def file(self, name, data):
        path = self.tmp / name
        path.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
        return str(path)

    def bin(self, name, tokens):
        packed = [-1, 1, len(tokens), *tokens, 0]
        (self.slots / f"{name}.bin").write_bytes(struct.pack(f"<III{len(packed)}i", 0x67677371, 3, len(packed), *packed)
                                                 + b"state")

    def prefix(self, name, text, description, model="fake-embed", embeddings=None, digest_of=None):
        """A saved, described prefix as warm --describe leaves it."""
        tokens = by_char(text)
        self.bin(name, tokens)
        (self.slots / f"{name}.txt").write_bytes(text.encode("utf-8"))
        meta = {"description": description, "doc_prefix": "", "model": model,
                "text_sha256": hashlib.sha256((text if digest_of is None else digest_of).encode("utf-8")).hexdigest(),
                "tokens": len(tokens), "tokens_sha256": hashlib.sha256(struct.pack(f"<{len(tokens)}i", *tokens)).hexdigest(),
                "embeddings": [topic(description), topic(text)] if embeddings is None else embeddings}
        (self.slots / f"{name}.json").write_text(json.dumps(meta))

    def route(self, task, *options, slot="0"):
        out = self.tmp / "prompt.txt"
        result = run("--url", self.server.url, "--slot", slot, "route", self.file("task.txt", task), "--out", str(out),
                     "--dir", str(self.slots), "--embed-url", self.server.url, *options)
        return (*result, out)

    def warm_describe(self, name, text, *options):
        return run("--url", self.server.url, "warm", name, self.file("p.txt", text), "--describe", "the alpha repository",
                   "--dir", str(self.slots), "--embed-url", self.server.url, *options)

    def test_warm_describe_keeps_the_text_and_its_embeddings(self):
        text = "System: the beta code\r\nfiles...\n"
        self.bin("repo-a", by_char(text))  # what the server's save leaves in its folder
        code, steps, err = self.warm_describe("repo-a", text, "--doc-prefix", "doc: ")
        self.assertEqual(code, 0, err)
        self.assertEqual(self.server.posts()[:2], [("/v1/embeddings", {"input": "doc: the alpha repository"}),
                                                   ("/v1/embeddings", {"input": "doc: " + text})])
        self.assertEqual([s["step"] for s in steps], ["warm", "save", "describe"])
        self.assertEqual((self.slots / "repo-a.txt").read_bytes(), text.encode("utf-8"))
        meta = json.loads((self.slots / "repo-a.json").read_text())
        self.assertEqual(meta, {"description": "the alpha repository", "doc_prefix": "doc: ", "model": "fake-embed",
                                # sha256sum of the text, and of its 32 characters as little-endian int32
                                "text_sha256": "861a34def0191b41a8e786b45fb129ca38392c70e3f7e615a40da824f7083892", "tokens": 32, "tokens_sha256": "64237f21cb20bb56021753f37546bcdab8f88ec0bff0ac62f366d1c970c90133",
                                "embeddings": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]})

    def test_a_described_prefix_routes_after_warm_describe(self):
        text = "You work on beta.\n"
        self.bin("repo-b", by_char(text))
        code, _, err = self.warm_describe("repo-b", text)
        self.assertEqual(code, 0, err)
        code, steps, err, out = self.route("Fix the beta upload.\n")
        self.assertEqual(code, 0, err)
        self.assertEqual(out.read_bytes(), b"You work on beta.\nFix the beta upload.\n")
        self.assertEqual(steps[1], {"step": "restore", "slot": 0, "seconds": steps[1]["seconds"], "file": "repo-b.bin",
                                    "tokens": 18, "bytes": 5678})

    def test_embed_model_names_the_model_in_every_embedding_request(self):
        text = "You work on beta.\n"
        self.bin("repo-b", by_char(text))
        code, _, err = self.warm_describe("repo-b", text, "--embed-model", "embed-a")
        self.assertEqual(code, 0, err)
        with mock.patch.object(kv_slots, "EMBED_MODEL", "embed-b"):  # what $EMBED_MODEL sets at import
            code, _, err, out = self.route("Fix the beta upload.\n")
        self.assertEqual(code, 0, err)
        models = [body.get("model") for path, body in self.server.posts() if path == "/v1/embeddings"]
        self.assertEqual(models, ["embed-a", "embed-a", "embed-b"])

    def test_warm_describe_refuses_a_folder_without_this_save(self):
        for existing in (None, by_char("an older text\n")):
            with self.subTest(existing=existing is not None):
                if existing:
                    self.bin("repo-a", existing)
                code, _, err = self.warm_describe("repo-a", "text\n")
                self.assertEqual(code, 1)
                self.assertIn("repo-a.bin in", err)
                self.assertIn("does not hold the text just warmed", err)
                self.assertFalse((self.slots / "repo-a.txt").exists())
                self.assertFalse((self.slots / "repo-a.json").exists())

    def test_warm_describe_needs_a_folder_and_a_description_and_embeds_first(self):
        prefix = self.file("p.txt", "text")
        with mock.patch.dict("os.environ"):
            os.environ.pop("SLOT_DIR", None)
            code, _, err = run("--url", self.server.url, "warm", "a", prefix, "--describe", "alpha")
        self.assertEqual(code, 2)
        self.assertIn("give --dir or set SLOT_DIR", err)
        code, _, err = run("--url", self.server.url, "warm", "a", prefix, "--describe", " ", "--dir", str(self.slots))
        self.assertEqual(code, 2)
        self.assertEqual(self.server.requests, [])
        self.use(embed_reply={"data": []})
        code, _, err = self.warm_describe("a", "text")
        self.assertEqual(code, 1)
        self.assertIn("/v1/embeddings: unexpected reply", err)
        self.assertEqual([path for path, _ in self.server.posts()], ["/v1/embeddings"])  # nothing warmed

    def test_warm_describe_stops_if_the_embedding_model_changes(self):
        self.use(embed_model=lambda text: "first" if "repository" in text else "second")
        code, _, err = self.warm_describe("a", "text\n")
        self.assertEqual(code, 1)
        self.assertIn("changed model while embedding; nothing was warmed", err)
        self.assertNotIn("/completion", [path for path, _ in self.server.posts()])

    def test_plain_warm_does_not_need_an_embedding_server(self):
        with mock.patch.object(kv_slots, "EMBED_URL", "not a url"):
            code, _, err = run("--url", self.server.url, "warm", "a", self.file("p.txt", "text"))
        self.assertEqual(code, 0, err)

    def test_route_restores_the_closest_prefix_and_writes_the_prompt(self):
        self.prefix("repo-a", "You work on alpha.\n", "alpha")
        self.prefix("repo-b", "You work on beta.\n", "beta")
        chunks = self.file("chunks.jsonl", "\n".join(json.dumps(c) for c in (
            {"source": "z.py", "start": 1, "text": "z = 1"},
            {"source": "a.py", "start": 40, "text": "a = 2\n"},
            {"source": "a.py", "start": 3, "text": "a = 1"})))
        code, steps, err, out = self.route("Fix the beta upload.\n", "--chunks", chunks, slot="1")
        self.assertEqual(code, 0, err)
        prompt = ("You work on beta.\n# file: a.py, from 3\na = 1\n# file: a.py, from 40\na = 2\n"
                  "# file: z.py, from 1\nz = 1\nFix the beta upload.\n")
        self.assertEqual(out.read_bytes(), prompt.encode("utf-8"))
        self.assertEqual(steps[0], {"step": "route", "file": "repo-b.bin", "similarity": 1.0, "routable": 2,
                                    "unrouted": [], "stale": []})
        self.assertEqual(self.server.posts()[-1], ("/slots/1?action=restore", {"filename": "repo-b.bin"}))
        self.assertEqual(steps[-1], {"step": "prompt", "file": str(out), "prefix_tokens": 18, "prompt_tokens": 121})

    def test_route_picks_the_best_cosine_not_the_first_or_the_largest(self):
        self.prefix("a-large", "large\n", "x", embeddings=[[100.0, 90.0, 0.0]])  # cosine 0.67, sorts first
        self.prefix("b-exact", "exact\n", "x", embeddings=[[0.0, 0.5, 0.0]])  # cosine 1.0
        code, steps, err, _ = self.route("beta")
        self.assertEqual(code, 0, err)
        self.assertEqual(steps[0]["file"], "b-exact.bin")

    def test_the_default_bar_is_0_62(self):
        for c, expected in ((0.619, None), (0.621, "p.bin")):
            with self.subTest(cosine=c):
                self.prefix("p", "p\n", "x", embeddings=[at_cosine(c)])
                code, steps, err, _ = self.route("beta")
                self.assertEqual(steps[0]["file"], expected, err)
                self.assertEqual(code, 3 if expected is None else 0)

    def test_route_matches_a_piece_of_the_text_not_only_the_description(self):
        self.prefix("repo-a", "alpha docs\n", "alpha")
        self.prefix("repo-x", "the beta client\n", "something else entirely")
        code, steps, err, out = self.route("Fix the beta upload.\n")
        self.assertEqual(code, 0, err)
        self.assertEqual(steps[0]["file"], "repo-x.bin")

    def test_pieces_cut_at_line_ends_and_split_a_long_line(self):
        text = "a" * 4 + "\n" + "b" * 3 + "\n" + "c" * 11 + "\n\n"
        # A piece of blank lines alone is dropped: there is nothing in it to match.
        self.assertEqual(kv_slots.pieces(text, size=6), ["aaaa\n", "bbb\n", "cccccc", "ccccc\n"])
        self.assertEqual(kv_slots.pieces("", size=6), [])
        self.assertEqual(kv_slots.pieces("one line", size=100), ["one line"])

    def test_route_prompt_is_the_same_bytes_whatever_the_chunk_order(self):
        self.prefix("repo-b", "beta\n", "beta")
        lines = [json.dumps({"source": s, "start": n, "text": t}, ensure_ascii=False) for s, n, t in
                 (("b", 2, "two"), ("a", 9, "nine still nine"), ("b", 1, "one"))]
        outputs = []
        for order in (lines, lines[::-1]):
            code, _, err, out = self.route("beta task", "--chunks", self.file("c.jsonl", "\n".join(order)))
            self.assertEqual(code, 0, err)
            outputs.append(out.read_bytes())
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(outputs[0], "beta\n# file: a, from 9\nnine still nine\n# file: b, from 1\none\n"
                                     "# file: b, from 2\ntwo\nbeta task".encode("utf-8"))

    def test_route_below_the_bar_writes_a_cold_prompt_and_exits_3(self):
        self.prefix("repo-a", "alpha\n", "alpha")
        chunks = self.file("c.jsonl", '{"source": "b", "start": 1, "text": "one"}\n{"source": "a", "start": 1, "text": "x"}')
        code, steps, err, out = self.route("something else", "--chunks", chunks)
        self.assertEqual(code, 3, err)
        self.assertEqual(steps, [{"step": "route", "file": None, "similarity": None, "routable": 1,
                                  "unrouted": [], "stale": []}])
        self.assertEqual(out.read_bytes(), b"# file: a, from 1\nx\n# file: b, from 1\none\nsomething else")
        self.assertEqual([path for path, _ in self.server.posts()], ["/v1/embeddings"])
        # A bar of 0 accepts it: the cosine of (0, 0, 1) and (1, 0, 0) is 0.
        code, steps, err, out = self.route("something else", "--min-similarity", "0")
        self.assertEqual(code, 0, err)
        self.assertEqual(steps[0]["file"], "repo-a.bin")

    def test_route_reports_unrouted_and_stale_prefixes_and_never_picks_them(self):
        self.bin("plain", by_char("beta\n"))  # no .json
        self.prefix("other-model", "beta\n", "beta", model="another")
        self.prefix("edited", "beta\n", "beta", digest_of="beta, before an edit\n")
        self.prefix("short", "beta\n", "beta", embeddings=[[0.0, 1.0]])
        self.prefix("no-text", "beta\n", "beta")
        (self.slots / "no-text.txt").unlink()
        self.prefix("broken", "beta\n", "beta")
        (self.slots / "broken.json").write_text("{not json")
        self.prefix("deep", "beta\n", "beta")
        (self.slots / "deep.json").write_text("[" * 100_000)
        self.prefix("rewarmed", "beta\n", "beta")
        self.bin("rewarmed", by_char("beta, warmed again\n"))  # a plain warm replaced the cache
        self.prefix("shortened", "beta\n", "beta")
        self.bin("shortened", by_char("beta"))  # a shorter cache that still begins the text
        self.prefix("huge", "beta\n", "beta", embeddings=[[0.0, 1e308, 0.0]])
        self.prefix("zero", "beta\n", "beta", embeddings=[[0.0, 0.0, 0.0]])
        self.prefix("tiny", "beta\n", "beta", embeddings=[[1e-200, 0.0, 0.0]])
        self.prefix("ok", "beta\n", "beta")
        code, steps, err, out = self.route("beta task")
        self.assertEqual(code, 0, err)
        self.assertEqual(steps[0]["file"], "ok.bin")
        self.assertEqual(steps[0]["unrouted"], ["plain.bin"])
        self.assertEqual({s["file"]: s["reason"] for s in steps[0]["stale"]}, {
            "broken.bin": "broken.json is not readable metadata",
            "deep.bin": "deep.json is not readable metadata",
            "edited.bin": "edited.txt changed since it was embedded",
            "huge.bin": "huge.json is not readable metadata",
            "no-text.bin": "no-text.txt is missing or unreadable",
            "other-model.bin": "embedded by 'another', the embedding server runs 'fake-embed'",
            "rewarmed.bin": "rewarmed.bin was saved again since it was described",
            "short.bin": "embeddings have 2 values, the task's has 3",
            "shortened.bin": "shortened.bin was saved again since it was described",
            "tiny.bin": "tiny.json is not readable metadata",
            "zero.bin": "zero.json is not readable metadata"})
        self.assertEqual(steps[0]["routable"], 1)

    def test_oversized_metadata_is_stale_and_an_oversized_input_fails(self):
        self.prefix("repo-b", "beta\n", "beta")
        with mock.patch.object(kv_slots, "META_LIMIT", 10):
            code, steps, err, _ = self.route("beta")
        self.assertEqual(code, 3, err)
        self.assertEqual(steps[0]["stale"], [{"file": "repo-b.bin", "reason": "repo-b.json is not readable metadata"}])
        (self.tmp / "prompt.txt").unlink()  # the cold prompt of the call above
        with mock.patch.object(kv_slots, "MAX_TOKENS", 4):  # "beta\n" is five tokens
            code, steps, err, _ = self.route("beta")
        self.assertEqual(code, 3, err)
        self.assertEqual(steps[0]["stale"], [{"file": "repo-b.bin", "reason": "repo-b.json is not readable metadata"}])
        (self.tmp / "prompt.txt").unlink()
        with mock.patch.object(kv_slots, "TEXT_LIMIT", 4):
            code, _, err, out = self.route("beta task")
        self.assertEqual(code, 1)
        self.assertIn("is larger than", err)
        self.assertFalse(out.exists())

    def test_route_refuses_a_prefix_whose_tokens_do_not_begin_the_prompt(self):
        self.prefix("repo-b", "beta\n", "beta")
        self.use(tokenizer=lambda text: [ord(c) + 1 for c in text])  # tokenizes the prompt differently
        code, steps, err, out = self.route("beta task")
        self.assertEqual(code, 1)
        self.assertIn("repo-b.bin does not begin the prompt", err)
        self.assertFalse(out.exists())
        self.assertNotIn("/slots/0?action=restore", [path for path, _ in self.server.posts()])

    def test_a_failed_or_odd_restore_leaves_the_prompt_file_alone(self):
        self.prefix("repo-b", "beta\n", "beta")
        cases = ({"slots_error": (500, "Unable to restore slot")}, {"restored": lambda filename: 3},
                 {"restored": lambda filename: None}, {"restored": lambda filename: 5.0},
                 {"restore_extra": {"id_slot": False}})
        for kwargs in cases:
            with self.subTest(kwargs=list(kwargs)):
                self.use(**kwargs)
                out = self.tmp / "prompt.txt"
                out.write_bytes(b"the previous prompt")
                code, _, err, _ = self.route("beta task")
                self.assertEqual(code, 1)
                self.assertEqual(out.read_bytes(), b"the previous prompt")

    def test_a_tmp_file_next_to_the_output_is_left_alone(self):
        self.prefix("repo-b", "beta\n", "beta")
        keep = self.tmp / "prompt.txt.tmp"
        keep.write_bytes(b"not ours")
        code, _, err, out = self.route("beta task")
        self.assertEqual(code, 0, err)
        self.assertEqual(keep.read_bytes(), b"not ours")
        self.assertEqual([p.name for p in self.tmp.iterdir() if p.name.endswith(".tmp")], ["prompt.txt.tmp"])

    def test_route_checks_the_slot_before_restoring(self):
        self.prefix("repo-b", "beta\n", "beta")
        code, _, err, out = self.route("beta task", slot="4")
        self.assertEqual(code, 1)
        self.assertIn("slot 4 does not exist", err)
        self.assertFalse(out.exists())

    def test_bad_chunks_fail_before_any_request(self):
        self.prefix("repo-b", "beta\n", "beta")
        cases = {"{not json": "1: not JSON", '{"source": "a", "start": 1}': "1: a chunk needs",
                 '{"source": "a", "start": true, "text": "x"}': "1: a chunk needs",
                 '{"source": "", "start": 1, "text": "x"}': "1: a chunk needs",
                 '{"source": "a\\nb", "start": 1, "text": "x"}': "1: a chunk needs",
                 '{"source": "a\\u2028b", "start": 1, "text": "x"}': "1: a chunk needs",
                 '{"source": "a\\tb", "start": 1, "text": "x"}': "1: a chunk needs",
                 '{"source": "a\\u200eb", "start": 1, "text": "x"}': "1: a chunk needs",
                 '{"source": "a", "start": -1, "text": "x"}': "1: a chunk needs",
                 '{"source": "a", "start": 1, "text": "\\ud800"}': "1: the chunk is not valid text",
                 "[" * 100_000: "1: not JSON",
                 '[1, 2]': "1: a chunk needs",
                 '{"source": "a", "start": 1, "text": "x"}\n\n{"source": "a", "start": 1, "text": "y"}':
                     "3: a at 1 appears twice"}
        for content, message in cases.items():
            with self.subTest(content=content[:40]):
                code, _, err, out = self.route("beta", "--chunks", self.file("c.jsonl", content))
                self.assertEqual(code, 1)
                self.assertIn(message, err)
                self.assertFalse(out.exists())
        self.assertEqual(self.server.requests, [])

    def test_a_source_with_spaces_of_any_kind_is_one_line(self):
        self.prefix("repo-b", "beta\n", "beta")
        chunks = self.file("c.jsonl", json.dumps({"source": "release notes .md", "start": 0, "text": "x"}))
        code, _, err, out = self.route("beta task", "--chunks", chunks)
        self.assertEqual(code, 0, err)
        self.assertEqual(out.read_bytes(), "beta\n# file: release notes .md, from 0\nx\nbeta task".encode("utf-8"))

    def test_a_prefix_changed_after_it_was_scored_is_refused(self):
        pick = kv_slots.pick_prefix
        for changed, data in (("txt", b"beta, edited\n"), ("bin", None)):
            with self.subTest(changed=changed):
                self.prefix("repo-b", "beta\n", "beta")

                def pick_then_change(*args):
                    best = pick(*args)
                    if data is None:
                        self.bin("repo-b", by_char("beta"))  # a shorter cache that still begins the prompt
                    else:
                        (self.slots / "repo-b.txt").write_bytes(data)
                    return best
                with mock.patch.object(kv_slots, "pick_prefix", pick_then_change):
                    code, _, err, out = self.route("beta task")
                self.assertEqual(code, 1)
                self.assertIn(f"repo-b.{changed} changed while routing", err)
                self.assertFalse(out.exists())
                self.assertNotIn("/slots/0?action=restore", [path for path, _ in self.server.posts()])

    def test_a_cache_replaced_while_the_server_restores_it_is_reported(self):
        self.prefix("repo-b", "beta\n", "beta")

        def swap_then_restore(filename):
            self.bin("repo-b", by_char("bexa\n"))  # same count, other tokens: a warm in between
            return 5
        self.use(restored=swap_then_restore)
        out = self.tmp / "prompt.txt"
        out.write_bytes(b"the previous prompt")
        code, _, err, _ = self.route("beta task")
        self.assertEqual(code, 1)
        self.assertIn("repo-b.bin changed during the restore", err)
        self.assertEqual(out.read_bytes(), b"the previous prompt")

    def test_route_reads_no_more_tokens_than_the_metadata_names(self):
        self.prefix("repo-b", "beta\n", "beta")
        self.use(restored=lambda filename: 5)  # the fake server would read through the patch too
        limits, read = [], kv_slots.saved_tokens

        def recording(path, limit):
            limits.append(limit)
            return read(path, limit)
        with mock.patch.object(kv_slots, "saved_tokens", recording):
            code, _, err, _ = self.route("beta task " * 50)
        self.assertEqual(code, 0, err)
        self.assertEqual(set(limits), {5})

    def test_a_reply_that_is_not_http_is_an_error_not_a_traceback(self):
        replies = {b"not http at all\r\n": "BadStatusLine",
                   b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n64\r\n{": "IncompleteRead"}
        for raw, kind in replies.items():
            with self.subTest(kind=kind):
                listener = socket.create_server(("127.0.0.1", 0))
                self.addCleanup(listener.close)

                def answer_once():
                    conn, _ = listener.accept()
                    with conn:
                        conn.recv(65536)
                        conn.sendall(raw)
                        # End cleanly: closing with unread data resets the connection on Windows.
                        conn.shutdown(socket.SHUT_WR)
                        while conn.recv(65536):
                            pass
                threading.Thread(target=answer_once, daemon=True).start()
                url = f"http://127.0.0.1:{listener.getsockname()[1]}"
                code, _, err, out = self.route("beta", "--embed-url", url)
                self.assertEqual(code, 1)
                self.assertTrue(err.startswith("kv_slots: "), err)
                self.assertFalse(out.exists())

    def test_a_long_task_is_embedded_by_its_first_piece(self):
        self.prefix("repo-b", "beta\n", "beta")
        task = "beta line\n" * 400  # 4,000 characters
        code, steps, err, out = self.route(task)
        self.assertEqual(code, 0, err)
        embedded = [body["input"] for path, body in self.server.posts() if path == "/v1/embeddings"]
        self.assertEqual(embedded, [kv_slots.pieces(task)[0]])
        self.assertLessEqual(len(embedded[0]), kv_slots.PIECE_CHARS)
        self.assertEqual(out.read_text(encoding="utf-8"), "beta\n" + task)

    def test_an_odd_embedding_reply_is_an_error(self):
        self.prefix("repo-b", "beta\n", "beta")
        cases = ({}, {"model": "m", "data": [{"embedding": []}]}, {"model": "m", "data": [{"embedding": [1, True]}]},
                 {"model": "m", "data": [{"embedding": "1 2"}]}, {"model": "m", "data": [{"embedding": [0, 0, 0]}]},
                 {"model": "m", "data": [{"embedding": [1e308, 0, 0]}]},
                 {"model": "m", "data": [{"embedding": [1e-200, 0, 0]}]},
                 {"model": "m", "data": [{"embedding": [10 ** 400, 0, 0]}]},
                 {"data": [{"embedding": [0, 1, 0]}]}, {"model": "", "data": [{"embedding": [0, 1, 0]}]})
        for reply in cases:
            with self.subTest(reply=str(reply)[:60]):
                self.use(embed_reply=reply)
                code, _, err, out = self.route("beta")
                self.assertEqual(code, 1)
                self.assertIn("/v1/embeddings:", err)
                self.assertFalse(out.exists())

    def test_route_options_are_checked(self):
        task = self.file("task.txt", "beta")
        with mock.patch.dict("os.environ"):
            os.environ.pop("SLOT_DIR", None)
            code, _, err = run("--url", self.server.url, "route", task, "--out", "x")
        self.assertEqual(code, 2)
        self.assertIn("route: give --dir", err)
        code, _, err = run("route", task, "--out", "x", "--dir", str(self.slots), "--min-similarity", "1.5")
        self.assertEqual(code, 2)
        code, _, err = run("route", task, "--out", "x", "--dir", str(self.slots), "--embed-url", "localhost:8082")
        self.assertEqual(code, 2)
        self.assertIn("--embed-url must start with http://", err)
        code, _, err = run("route", task, "--dir", str(self.slots))
        self.assertEqual(code, 2)
        self.assertEqual(self.server.requests, [])


if __name__ == "__main__":
    unittest.main()
