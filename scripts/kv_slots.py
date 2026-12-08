"""Keep a llama-server slot's KV cache on disk: warm a prompt prefix, save it, restore it later.

The server must run with --slot-save-path (scripts/serve.sh with SLOT_DIR set), pointing at a folder
of its own: a save replaces a file of the same name there. A restored cache is reused only by a
request on the same slot (id_slot) whose prompt starts with exactly the warmed text, and the prefix
must fit the slot's context; PLAN.md, "KV cache on disk", has the two model-specific traps.

Usage:
  python scripts/kv_slots.py warm NAME PREFIX_FILE   process the file's text in the slot, save as NAME
  python scripts/kv_slots.py restore NAME            load NAME into the slot
  python scripts/kv_slots.py erase                   empty the slot
Options: --url (default $LLM_URL, else http://127.0.0.1:8081), --slot N (default 0).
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
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}")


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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default=os.environ.get("LLM_URL", "http://127.0.0.1:8081"))
    parser.add_argument("--slot", type=int, default=0)
    sub = parser.add_subparsers(dest="command", required=True)
    warm_parser = sub.add_parser("warm")
    warm_parser.add_argument("name")
    warm_parser.add_argument("prefix_file")
    sub.add_parser("restore").add_argument("name")
    sub.add_parser("erase")
    args = parser.parse_args(argv)

    if args.slot < 0:
        parser.error("--slot must be 0 or more")
    if not args.url.lower().startswith(("http://", "https://")):
        parser.error("--url must start with http:// or https://")
    name = getattr(args, "name", None)
    # The server also refuses any ".." in the file name, and NAME.bin with NAME ending in "." has one.
    if name is not None and (not NAME.fullmatch(name) or ".." in name or name.endswith(".")):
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
        else:
            check_slot(args.url, args.slot)
            print(json.dumps(slot_action(args.url, args.slot, args.command, name)), flush=True)
    except (Failure, OSError, UnicodeDecodeError) as e:
        print(f"kv_slots: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
