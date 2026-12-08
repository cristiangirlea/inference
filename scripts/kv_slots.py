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
  python scripts/kv_slots.py warm NAME PREFIX_FILE --describe TEXT [--dir FOLDER]
                                                     also keep NAME.txt and NAME.json (embeddings)
  python scripts/kv_slots.py route TASK_FILE --out PROMPT_FILE [--chunks CHUNKS] [--dir FOLDER]
                                                     restore the prefix closest to the task, write the prompt
Options: --url (default $LLM_URL, else http://127.0.0.1:8081), --slot N (default 0).
--longest reads the token list at the start of each .bin file in the slot folder (--dir, default
$SLOT_DIR, so it runs where that folder is), tokenizes the prompt as /completion does, and restores
the longest file whose tokens all begin the prompt's. Exit 3 when none does. Keep one model's files
per folder: a file from another model with the same tokenizer could match and restore wrongly.
route embeds the task (its first piece of about 1,500 characters) on an embedding server
(--embed-url, default $EMBED_URL, else http://127.0.0.1:8082; llama-server --embeddings, or any
OpenAI-style /v1/embeddings; --embed-model, default $EMBED_MODEL, names the model for a server that
needs it), picks the described prefix closest to it (the best cosine over the embeddings warm
--describe kept: the description and the prefix text in pieces of about 1,500 characters; at least
--min-similarity, measured per embedding model), restores it, and writes the prompt to send: the
prefix text exactly as warmed, the chunks (JSON lines: source, start, text) sorted by source and
start, then the task. Exit 3 when no prefix is close enough; the prompt is then written without a
prefix, to send cold. A prefix with no NAME.json, or whose text or embedding model changed, is
reported and never picked; the model is the name the embedding server reports (its file path,
unless it runs with --alias). --doc-prefix and --query-prefix add the text some embedding models
expect before a document and a query. The prefix must end where the next text starts a token (a
newline, with chunks and task not starting with one), or route refuses it.
Warm on a server no client is using yet: the save stores whatever the slot holds at that moment.
As a best-effort check, a saved token count that differs from the warmed one is reported as an
error (after the file is written); a same-length prompt from another client is not detected.
Prints one JSON line per step.
Standard library only.
"""
import argparse
import contextlib
import hashlib
import http.client
import json
import math
import os
import re
import struct
import sys
import tempfile
import unicodedata
import time
import urllib.error
import urllib.request
from pathlib import Path

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}")
# llama.cpp's sequence state file: u32 magic 'ggsq', u32 version, u32 count, then that many int32.
STATE_MAGIC, STATE_VERSION = 0x67677371, 3
NO_MATCH = 3
TOO_LONG = "too long"  # a slot file with more tokens than the prompt: it cannot be a prefix
EMBED_URL = os.environ.get("EMBED_URL", "http://127.0.0.1:8082")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "")
META_LIMIT = 16 << 20  # a NAME.json larger than this is not ours
TEXT_LIMIT = 64 << 20  # a prefix, task or chunks file larger than this is not a prompt
REPLY_LIMIT = 64 << 20
VALUE_LIMIT = 1e6  # embedding values are small; anything near the float limits is not one
PIECE_CHARS = 1500  # about 400 tokens: well inside a small embedding model's context
MAX_TOKENS = 1 << 22  # far past any context; NAME.json claiming more is not ours


class Failure(Exception):
    pass


def request(url, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    start = time.perf_counter()
    try:
        req = urllib.request.Request(url.rstrip("/") + path, data, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as response:
            raw = response.read(REPLY_LIMIT + 1)
        if len(raw) > REPLY_LIMIT:
            raise Failure(f"{path}: reply larger than {REPLY_LIMIT >> 20} MiB")
        out = json.loads(raw)
    except urllib.error.HTTPError as e:
        try:
            message = json.loads(e.read(REPLY_LIMIT)).get("error", {}).get("message", "")
        except (ValueError, AttributeError, RecursionError, http.client.HTTPException):
            message = ""
        if not isinstance(message, str):
            message = ""
        hint = " (scripts/serve.sh: set SLOT_DIR)" if "--slot-save-path" in message else ""
        raise Failure(f"{path}: HTTP {e.code} {message or e.reason}{hint}") from None
    except urllib.error.URLError as e:
        raise Failure(f"no server at {url}: {e.reason}") from None
    except (ValueError, RecursionError, http.client.HTTPException) as e:  # not JSON or not HTTP, or a bad URL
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


def embed(url, text, model=""):
    """(vector, model name) from an OpenAI-style /v1/embeddings endpoint; `model` if it needs one."""
    out = request(url, "/v1/embeddings", {"input": text, **({"model": model} if model else {})})[0]
    data = out.get("data")
    vector = as_vector(data[0].get("embedding") if isinstance(data, list) and data and isinstance(data[0], dict)
                       else None)
    if vector is None:
        raise Failure("/v1/embeddings: unexpected reply (no usable embedding)")
    model = out.get("model")
    if not isinstance(model, str) or not model:
        raise Failure("/v1/embeddings: the reply names no model")
    return vector, model


def as_vector(v):
    """v as floats if it is a usable embedding: numbers of ordinary size, not all zero; else None."""
    if not isinstance(v, list) or not v:
        return None
    out = []
    for x in v:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            return None
        try:
            x = float(x)
        except OverflowError:
            return None
        if not abs(x) <= VALUE_LIMIT:  # also false for nan
            return None
        out.append(x)
    # Tiny values square to zero: such a vector has no usable direction.
    return out if math.fsum(x * x for x in out) > 0 else None


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def token_digest(tokens):
    return hashlib.sha256(struct.pack(f"<{len(tokens)}i", *tokens)).hexdigest()


def read_limited(path, limit=None):
    limit = TEXT_LIMIT if limit is None else limit
    with open(path, "rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit:
        raise Failure(f"{path} is larger than {limit >> 20} MiB")
    return data


def write_exact(path, text):
    """Write text as UTF-8 bytes, so newlines stay as given, through a new temporary file then a rename."""
    data, path = text.encode("utf-8"), Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def read_chunks(path):
    """Chunks from JSON lines {"source", "start", "text"}, sorted by source and start."""
    chunks, seen = [], set()
    # Records end at LF only: a JSON string may hold other line separators.
    for number, line in enumerate(read_limited(path).decode("utf-8").split("\n"), 1):
        if not line.strip():
            continue
        try:
            chunk = json.loads(line)
        except (ValueError, RecursionError):
            raise Failure(f"{path}:{number}: not JSON") from None
        fields = [chunk.get(k) for k in ("source", "start", "text")] if isinstance(chunk, dict) else [None] * 3
        source, start, text = fields
        if not (isinstance(source, str) and source and one_line(source) and isinstance(start, int)
                and not isinstance(start, bool) and start >= 0 and isinstance(text, str) and text):
            raise Failure(f"{path}:{number}: a chunk needs source (one line of text), start (0 or more) and text")
        try:
            (source + text).encode("utf-8")
        except UnicodeEncodeError:
            raise Failure(f"{path}:{number}: the chunk is not valid text") from None
        if (source, start) in seen:
            raise Failure(f"{path}:{number}: {source} at {start} appears twice")
        seen.add((source, start))
        chunks.append((source, start, text))
    return sorted(chunks)


def one_line(text):
    """True if no character of text is a control, format or line or paragraph separator."""
    return not any(unicodedata.category(c) in ("Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp") for c in text)


def pieces(text, size=PIECE_CHARS):
    """The text in pieces of at most `size` characters, cut at line ends where a line allows."""
    out, current = [], ""
    for line in text.splitlines(True):
        while len(line) > size:
            if current:
                out.append(current)
                current = ""
            out.append(line[:size])
            line = line[size:]
        if len(current) + len(line) > size:
            out.append(current)
            current = ""
        current += line
    return [p for p in out + [current] if p.strip()]


def render_chunks(chunks):
    parts = []
    for source, start, text in chunks:
        parts.append(f"# file: {source}, from {start}\n" + (text if text.endswith("\n") else text + "\n"))
    return "".join(parts)


def check_described(path, model, size):
    """(reason it is stale, NAME.json) for a slot file; (None, None) when it has no NAME.json."""
    name, meta_path = path.stem, path.with_suffix(".json")
    if not meta_path.exists():
        return None, None
    try:
        meta = json.loads(read_limited(meta_path, META_LIMIT).decode("utf-8"))
        vectors = [as_vector(v) for v in meta["embeddings"]]
        fields = (meta["model"], meta["text_sha256"], meta["tokens_sha256"])
        if (not vectors or None in vectors or len({len(v) for v in vectors}) != 1
                or not all(isinstance(f, str) and f for f in fields)
                or not isinstance(meta["tokens"], int) or isinstance(meta["tokens"], bool)
                or not 0 < meta["tokens"] <= MAX_TOKENS):
            raise ValueError
    except (Failure, OSError, ValueError, RecursionError, KeyError, TypeError, AttributeError):
        return f"{name}.json is not readable metadata", None
    if meta["model"] != model:
        return f"embedded by {meta['model']!r}, the embedding server runs {model!r}", None
    if len(vectors[0]) != size:
        return f"embeddings have {len(vectors[0])} values, the task's has {size}", None
    if described_tokens(path, meta) is None:
        return f"{name}.bin was saved again since it was described", None
    try:
        text = read_limited(path.with_suffix(".txt"))
    except (Failure, OSError):
        return f"{name}.txt is missing or unreadable", None
    if hashlib.sha256(text).hexdigest() != meta["text_sha256"]:
        return f"{name}.txt changed since it was embedded", None
    meta["embeddings"] = vectors
    return None, meta


def described_tokens(path, meta):
    """The tokens of a slot file if they are still the ones NAME.json describes; else None."""
    try:
        saved = saved_tokens(path, meta["tokens"])
    except OSError:
        return None
    ok = saved and saved is not TOO_LONG and token_digest(saved) == meta["tokens_sha256"]
    return saved if ok else None


def pick_prefix(folder, query, model, minimum):
    """(name, similarity, NAME.json) of the closest described prefix at or above `minimum`, or None;
    and the counts."""
    best, routable, unrouted, stale = None, 0, [], []
    for path in sorted(p for p in Path(folder).iterdir() if os.path.normcase(p.suffix) == ".bin"):
        if not valid_name(path.stem) or not path.is_file():
            continue
        reason, meta = check_described(path, model, len(query))
        if reason:
            stale.append({"file": f"{path.stem}.bin", "reason": reason})
        elif meta is None:
            unrouted.append(f"{path.stem}.bin")
        else:
            routable += 1
            similarity = max(cosine(query, v) for v in meta["embeddings"])
            if similarity >= minimum and (best is None or similarity > best[1]):
                best = (path.stem, similarity, meta)
    return best, routable, unrouted, stale


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default=os.environ.get("LLM_URL", "http://127.0.0.1:8081"))
    parser.add_argument("--slot", type=int, default=0)
    sub = parser.add_subparsers(dest="command", required=True)
    warm_parser = sub.add_parser("warm")
    warm_parser.add_argument("name")
    warm_parser.add_argument("prefix_file")
    warm_parser.add_argument("--describe", metavar="TEXT")
    warm_parser.add_argument("--dir", default=os.environ.get("SLOT_DIR") or None)
    warm_parser.add_argument("--embed-url", default=EMBED_URL)
    warm_parser.add_argument("--embed-model", default=EMBED_MODEL)
    warm_parser.add_argument("--doc-prefix", default="")
    restore_parser = sub.add_parser("restore")
    restore_parser.add_argument("name", nargs="?")
    restore_parser.add_argument("--longest", metavar="PROMPT_FILE")
    restore_parser.add_argument("--dir", default=os.environ.get("SLOT_DIR") or None)
    sub.add_parser("erase")
    route_parser = sub.add_parser("route")
    route_parser.add_argument("task_file")
    route_parser.add_argument("--out", required=True, metavar="PROMPT_FILE")
    route_parser.add_argument("--chunks", metavar="CHUNKS")
    route_parser.add_argument("--dir", default=os.environ.get("SLOT_DIR") or None)
    route_parser.add_argument("--embed-url", default=EMBED_URL)
    route_parser.add_argument("--embed-model", default=EMBED_MODEL)
    route_parser.add_argument("--query-prefix", default="")
    route_parser.add_argument("--min-similarity", type=float, default=0.62)
    args = parser.parse_args(argv)

    if args.slot < 0:
        parser.error("--slot must be 0 or more")
    embeds = args.command == "route" or (args.command == "warm" and args.describe is not None)
    for option in ("url", "embed_url") if embeds else ("url",):
        if not getattr(args, option).lower().startswith(("http://", "https://")):
            parser.error(f"--{option.replace('_', '-')} must start with http:// or https://")
    if args.command == "warm" and args.describe is not None:
        if not args.describe.strip():
            parser.error("--describe: give a description")
        if not args.dir:
            parser.error("warm --describe: give --dir or set SLOT_DIR to the server's slot folder")
    if args.command == "route":
        if not args.dir:
            parser.error("route: give --dir or set SLOT_DIR to the server's slot folder")
        if not -1 <= args.min_similarity <= 1:
            parser.error("--min-similarity must be between -1 and 1")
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
            described = None
            if args.describe is not None:
                if not Path(args.dir).is_dir():
                    raise Failure(f"{args.dir} is not a folder")
                # Before any change: the description, then the text in pieces the task can match.
                described = [embed(args.embed_url, args.doc_prefix + part, args.embed_model)
                             for part in [args.describe, *pieces(text)]]
                if len({m for _, m in described}) != 1 or len({len(v) for v, _ in described}) != 1:
                    raise Failure("the embedding server changed model while embedding; nothing was warmed")
            check_slot(args.url, args.slot)
            warmed = warm(args.url, args.slot, text)
            print(json.dumps(warmed), flush=True)
            check_slot(args.url, args.slot)  # the server may have restarted with fewer slots
            saved = slot_action(args.url, args.slot, "save", name)
            print(json.dumps(saved), flush=True)
            if None not in (warmed["slot_tokens"], saved.get("tokens")) and warmed["slot_tokens"] != saved["tokens"]:
                raise Failure(f"the slot changed between warm and save ({warmed['slot_tokens']} tokens warmed, "
                              f"{saved['tokens']} saved): another request used it; warm again with no client")
            if described:
                # The file in --dir must be this save, or the sidecars would describe another cache.
                folder, tokens = Path(args.dir), tokenize(args.url, text)
                try:
                    on_disk = saved_tokens(folder / f"{name}.bin", len(tokens))
                except OSError:
                    on_disk = None
                if on_disk != tokens:
                    raise Failure(f"{name}.bin in {args.dir} does not hold the text just warmed: "
                                  "is --dir the server's slot folder?")
                write_exact(folder / f"{name}.txt", text)
                vectors, model = [v for v, _ in described], described[0][1]
                meta = {"description": args.describe, "doc_prefix": args.doc_prefix, "model": model,
                        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                        "tokens": len(tokens), "tokens_sha256": token_digest(tokens), "embeddings": vectors}
                write_exact(folder / f"{name}.json", json.dumps(meta))
                print(json.dumps({"step": "describe", "file": f"{name}.json", "model": model,
                                  "dimensions": len(vectors[0]), "embeddings": len(vectors)}), flush=True)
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
        elif args.command == "route":
            return route(args)
        else:
            check_slot(args.url, args.slot)
            print(json.dumps(slot_action(args.url, args.slot, args.command, name)), flush=True)
    except (Failure, OSError, UnicodeError) as e:
        print(f"kv_slots: {e}", file=sys.stderr)
        return 1
    return 0


def route(args):
    if not Path(args.dir).is_dir():
        raise Failure(f"{args.dir} is not a folder")
    task = read_limited(args.task_file).decode("utf-8")
    if not task:
        raise Failure(f"{args.task_file} is empty")
    chunks = render_chunks(read_chunks(args.chunks)) if args.chunks else ""
    # Only the first piece: the whole of a long task may not fit the embedding model's context.
    query, model = embed(args.embed_url, args.query_prefix + (pieces(task) or [task])[0], args.embed_model)
    best, routable, unrouted, stale = pick_prefix(args.dir, query, model, args.min_similarity)
    print(json.dumps({"step": "route", "file": f"{best[0]}.bin" if best else None,
                      "similarity": round(best[1], 4) if best else None, "routable": routable,
                      "unrouted": unrouted, "stale": stale}), flush=True)
    if not best:
        write_exact(args.out, chunks + task)
        return NO_MATCH
    name, meta, folder = best[0], best[2], Path(args.dir)
    prefix_bytes = read_limited(folder / f"{name}.txt")
    if hashlib.sha256(prefix_bytes).hexdigest() != meta["text_sha256"]:
        raise Failure(f"{name}.txt changed while routing; route again")
    prefix = prefix_bytes.decode("utf-8")
    prompt = prefix + chunks + task
    # The cache is reused only if its tokens begin the prompt's: a prefix cut inside a token is not.
    tokens = tokenize(args.url, prompt)
    saved = described_tokens(folder / f"{name}.bin", meta)
    if saved is None:
        raise Failure(f"{name}.bin changed while routing; route again")
    if tokens[:len(saved)] != saved:
        raise Failure(f"{name}.bin does not begin the prompt built from {name}.txt; end the prefix where "
                      "the next text starts a token (a newline), and warm it again")
    check_slot(args.url, args.slot)
    out, seconds = request(args.url, f"/slots/{args.slot}?action=restore", {"filename": f"{name}.bin"})
    got = (out.get("id_slot"), out.get("filename"), out.get("n_restored"))
    # bool and float compare equal to int, so the types are checked too.
    if got != (args.slot, f"{name}.bin", len(saved)) or type(got[0]) is not int or type(got[2]) is not int:
        raise Failure(f"/slots/{args.slot}: the restore reply {got} is not slot {args.slot}, "
                      f"{name}.bin, {len(saved)} tokens; the prompt was not written")
    # The server opens the file by name: if it was replaced meanwhile, the slot holds something else.
    if described_tokens(folder / f"{name}.bin", meta) != saved:
        raise Failure(f"{name}.bin changed during the restore, so slot {args.slot} may hold another cache; "
                      "the prompt was not written: route again")
    print(json.dumps({"step": "restore", "slot": args.slot, "seconds": seconds, "file": f"{name}.bin",
                      "tokens": len(saved), "bytes": out.get("n_read")}), flush=True)
    write_exact(args.out, prompt)
    print(json.dumps({"step": "prompt", "file": args.out, "prefix_tokens": len(saved),
                      "prompt_tokens": len(tokens)}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
