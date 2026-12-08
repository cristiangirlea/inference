"""Keep a llama-server slot's KV cache on disk: warm a prompt prefix, save it, restore it later.

The server must run with --slot-save-path (scripts/serve.sh with SLOT_DIR set), pointing at a folder
of its own: a save replaces a file of the same name there. A restored cache is reused only by a
request on the same slot (id_slot) whose prompt starts with exactly the warmed text, and the prefix
must fit the slot's context; PLAN.md, "KV cache on disk", has the two model-specific traps.

Usage:
  python scripts/kv_slots.py warm NAME PREFIX_FILE   process the file's text in the slot, save as NAME
  python scripts/kv_slots.py restore NAME            load NAME into the slot
  python scripts/kv_slots.py restore --longest PROMPT_FILE [--dir FOLDER]
                                                     load the longest saved prefix PROMPT_FILE starts with
  python scripts/kv_slots.py erase                   empty the slot
Options: --url (default $LLM_URL, else http://127.0.0.1:8081), --slot N (default 0).
--longest reads the token list at the start of each .bin file in the slot folder (--dir, default
$SLOT_DIR, so it runs where that folder is), tokenizes the prompt as /completion does, and restores
the longest file whose tokens all begin the prompt's. Exit 3 when none does. Keep one model's files
per folder: a file from another model with the same tokenizer could match and restore wrongly.
Warm on a server no client is using yet: the save stores whatever the slot holds at that moment.
As a best-effort check, a saved token count that differs from the warmed one is reported as an
error (after the file is written); a same-length prompt from another client is not detected.
Prints one JSON line per step.
Standard library only.
"""
import argparse
import json
import os
import re
import struct
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}")
# llama.cpp's sequence state file: u32 magic 'ggsq', u32 version, u32 count, then that many int32.
STATE_MAGIC, STATE_VERSION = 0x67677371, 3
NO_MATCH = 3
TOO_LONG = "too long"  # a slot file with more tokens than the prompt: it cannot be a prefix


class Failure(Exception):
    pass


def request(url, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    start = time.perf_counter()
    try:
        req = urllib.request.Request(url.rstrip("/") + path, data, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as response:
            out = json.load(response)
    except urllib.error.HTTPError as e:
        try:
            message = json.load(e).get("error", {}).get("message", "")
        except (ValueError, AttributeError):
            message = ""
        if not isinstance(message, str):
            message = ""
        hint = " (scripts/serve.sh: set SLOT_DIR)" if "--slot-save-path" in message else ""
        raise Failure(f"{path}: HTTP {e.code} {message or e.reason}{hint}") from None
    except urllib.error.URLError as e:
        raise Failure(f"no server at {url}: {e.reason}") from None
    except ValueError as e:  # a reply that is not JSON, or a malformed URL
        raise Failure(f"{url}{path}: {e}") from None
    if not isinstance(out, dict):
        raise Failure(f"{path}: unexpected reply {out!r:.80}")
    return out, round(time.perf_counter() - start, 2)


def check_slot(url, slot):
    # llama-server maps an out-of-range id onto slot id % total, so check it before each change.
    total = request(url, "/props")[0].get("total_slots")
    if not isinstance(total, int) or isinstance(total, bool) or total < 1:
        raise Failure(f"/props: no slot count (total_slots {total!r}); is this llama-server?")
    if not 0 <= slot < total:
        raise Failure(f"slot {slot} does not exist: the server has {total} (0 to {total - 1})")


def slot_action(url, slot, action, name=None):
    out, seconds = request(url, f"/slots/{slot}?action={action}", {"filename": f"{name}.bin"} if name else {})
    step = {"step": action, "slot": slot, "seconds": seconds}
    if name:
        step["file"] = f"{name}.bin"
    for key, label in (("n_saved", "tokens"), ("n_restored", "tokens"), ("n_erased", "tokens"),
                       ("n_written", "bytes"), ("n_read", "bytes")):
        if key in out:
            step[label] = out[key]
    return step


def warm(url, slot, text):
    out, seconds = request(url, "/completion", {"prompt": text, "n_predict": 0, "cache_prompt": True,
                                                "id_slot": slot})
    timings = out.get("timings") if isinstance(out.get("timings"), dict) else {}
    return {"step": "warm", "slot": slot, "processed_tokens": timings.get("prompt_n"),
            "slot_tokens": out.get("tokens_cached"), "seconds": seconds}


def valid_name(name):
    # The server also refuses any ".." in the file name, and NAME.bin with NAME ending in "." has one.
    return bool(NAME.fullmatch(name)) and ".." not in name and not name.endswith(".")


def saved_tokens(path, limit):
    """The prompt tokens a text-only slot file was saved with; TOO_LONG past `limit` tokens; None if
    it is not one. Reads only the header, never more than the counts allow."""
    def ints(f, n):
        data = f.read(4 * n)
        return struct.unpack(f"<{n}i", data) if len(data) == 4 * n else None

    with open(path, "rb") as f:
        header = f.read(12)
        if len(header) < 12:
            return None
        magic, version, count = struct.unpack("<III", header)
        # The server refuses a count past the end of the file.
        if magic != STATE_MAGIC or version != STATE_VERSION or not 0 < 4 * count <= os.fstat(f.fileno()).st_size - 12:
            return None
        first = ints(f, 1)
        if first is None:
            return None
        if first[0] != -1:  # a plain token list, as older servers saved
            if count > limit:
                return TOO_LONG
            rest = ints(f, count - 1)
            return None if rest is None else [first[0], *rest]
        # llama-server's record: -1, record version 1, token count, tokens, media count (then media).
        meta = ints(f, 2) if count >= 4 else None
        if meta is None or meta[0] != 1 or not 0 <= meta[1] <= count - 4:
            return None
        if meta[1] > limit:
            return TOO_LONG
        record = ints(f, meta[1] + 1)
        if record is None or record[-1] != 0:
            return None  # cut short, or a prompt with images, which is not a text prefix
        return list(record[:-1])


def tokenize(url, text):
    # /completion adds and parses special tokens; /tokenize must be asked to, or BOS goes missing.
    out = request(url, "/tokenize", {"content": text, "add_special": True, "parse_special": True})[0]
    tokens = out.get("tokens")
    if not isinstance(tokens, list) or not all(isinstance(t, int) and not isinstance(t, bool) for t in tokens):
        raise Failure("/tokenize: unexpected reply")
    return tokens


def longest_prefix(folder, tokens):
    """(name, token count) of the longest saved file whose tokens all begin `tokens`, and the counts."""
    best, candidates, skipped = None, 0, 0
    # iterdir, not glob: glob hides a folder it cannot read, which would look like a clean miss.
    # normcase: on Windows the server opens repo.BIN as repo.bin.
    for path in sorted(p for p in Path(folder).iterdir() if os.path.normcase(p.suffix) == ".bin"):
        name = path.stem
        try:
            saved = saved_tokens(path, len(tokens)) if valid_name(name) and path.is_file() else None
        except OSError:
            saved = None
        if not saved:
            skipped += 1
            continue
        candidates += 1
        if saved is not TOO_LONG and tokens[:len(saved)] == saved and (best is None or len(saved) > best[1]):
            best = (name, len(saved))
    return best, candidates, skipped


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default=os.environ.get("LLM_URL", "http://127.0.0.1:8081"))
    parser.add_argument("--slot", type=int, default=0)
    sub = parser.add_subparsers(dest="command", required=True)
    warm_parser = sub.add_parser("warm")
    warm_parser.add_argument("name")
    warm_parser.add_argument("prefix_file")
    restore_parser = sub.add_parser("restore")
    restore_parser.add_argument("name", nargs="?")
    restore_parser.add_argument("--longest", metavar="PROMPT_FILE")
    restore_parser.add_argument("--dir", default=os.environ.get("SLOT_DIR") or None)
    sub.add_parser("erase")
    args = parser.parse_args(argv)

    if args.slot < 0:
        parser.error("--slot must be 0 or more")
    if not args.url.lower().startswith(("http://", "https://")):
        parser.error("--url must start with http:// or https://")
    name = getattr(args, "name", None)
    if args.command == "restore":
        if (name is None) == (args.longest is None):
            parser.error("restore: give NAME or --longest PROMPT_FILE, not both")
        if args.longest is not None and not args.dir:
            parser.error("restore --longest: give --dir or set SLOT_DIR to the server's slot folder")
    if name is not None and not valid_name(name):
        parser.error("NAME: letters, digits, '.', '_' or '-', starting with a letter or digit, "
                     "no '..' and no '.' at the end, at most 100")
    try:
        if args.command == "warm":
            # Bytes, not read_text(): newline translation would change the text the cache must match.
            text = Path(args.prefix_file).read_bytes().decode("utf-8")
            if not text:
                raise Failure(f"{args.prefix_file} is empty")
            check_slot(args.url, args.slot)
            warmed = warm(args.url, args.slot, text)
            print(json.dumps(warmed), flush=True)
            check_slot(args.url, args.slot)  # the server may have restarted with fewer slots
            saved = slot_action(args.url, args.slot, "save", name)
            print(json.dumps(saved), flush=True)
            if None not in (warmed["slot_tokens"], saved.get("tokens")) and warmed["slot_tokens"] != saved["tokens"]:
                raise Failure(f"the slot changed between warm and save ({warmed['slot_tokens']} tokens warmed, "
                              f"{saved['tokens']} saved): another request used it; warm again with no client")
        elif args.command == "restore" and args.longest is not None:
            if not Path(args.dir).is_dir():
                raise Failure(f"{args.dir} is not a folder")
            text = Path(args.longest).read_bytes().decode("utf-8")
            if not text:
                raise Failure(f"{args.longest} is empty")
            tokens = tokenize(args.url, text)
            best, candidates, skipped = longest_prefix(args.dir, tokens)
            print(json.dumps({"step": "pick", "file": f"{best[0]}.bin" if best else None,
                              "tokens": best[1] if best else 0, "prompt_tokens": len(tokens),
                              "candidates": candidates, "skipped": skipped}), flush=True)
            if not best:
                return NO_MATCH
            check_slot(args.url, args.slot)
            print(json.dumps(slot_action(args.url, args.slot, "restore", best[0])), flush=True)
        else:
            check_slot(args.url, args.slot)
            print(json.dumps(slot_action(args.url, args.slot, args.command, name)), flush=True)
    except (Failure, OSError, UnicodeDecodeError) as e:
        print(f"kv_slots: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
