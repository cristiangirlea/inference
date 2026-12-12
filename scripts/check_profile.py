"""Check chat, tool calls and embeddings on explicitly selected OpenAI-compatible endpoints."""

import argparse
import http.client
import ipaddress
import json
import math
import os
import re
import sys
import time
from urllib.parse import urlsplit


MAX_REPLY_BYTES = 1024 * 1024
MAX_TIMEOUT_SECONDS = 3600
CHAT = [{"role": "user", "content": "Reply with the single word READY."}]
TOOL_NAME = "get_fixture_code"
TOOL_ARGUMENTS = {"fixture": "blue"}
TOOL_RESULT = "LANTERN-4962"
TOOL_MESSAGES = [{
    "role": "user",
    "content": "Use get_fixture_code for the blue fixture, then reply with the code it returns.",
}]
TOOLS = [{"type": "function", "function": {
    "name": TOOL_NAME,
    "description": "Look up a code in a fixed, synthetic fixture.",
    "parameters": {
        "type": "object",
        "properties": {"fixture": {"type": "string", "enum": ["blue"]}},
        "required": ["fixture"],
        "additionalProperties": False,
    },
}}]


class ProfileError(Exception):
    """A check failure whose message is safe to print."""


def api_base(value):
    try:
        url = urlsplit(value)
        if (url.scheme not in {"http", "https"} or not url.hostname or url.port == 0
                or url.username is not None or "?" in value or "#" in value
                or any(not 33 <= ord(char) <= 126 for char in value)):
            raise ValueError
    except ValueError:
        raise argparse.ArgumentTypeError("use an HTTP(S) base URL without credentials, query or fragment") from None
    return url


def loopback(hostname):
    if hostname == "localhost":
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


class Endpoint:
    def __init__(self, base, model, key, timeout):
        self.base = base
        self.model = model
        self.headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if key:
            self.headers["Authorization"] = f"Bearer {key}"
        self.timeout = timeout

    def post(self, path, **payload):
        connect = http.client.HTTPSConnection if self.base.scheme == "https" else http.client.HTTPConnection
        conn = connect(self.base.netloc, timeout=self.timeout)
        try:
            body = json.dumps({"model": self.model, **payload}).encode("utf-8")
            conn.request("POST", self.base.path.rstrip("/") + path, body=body, headers=self.headers)
            response = conn.getresponse()
            if not 200 <= response.status < 300:
                # Do not follow redirects or print error bodies from the endpoint.
                raise ProfileError(f"HTTP {response.status}")
            raw = response.read(MAX_REPLY_BYTES + 1)
            if len(raw) > MAX_REPLY_BYTES:
                raise ProfileError("response exceeds the size limit")
            if response.length:
                raise ProfileError("incomplete HTTP response body")
        except TimeoutError:
            raise ProfileError("request timed out") from None
        except (OSError, http.client.HTTPException):
            raise ProfileError("endpoint unavailable or HTTP connection failed") from None
        finally:
            conn.close()

        reply = json_reply(raw, "malformed JSON response")
        if not isinstance(reply, dict):
            raise ProfileError("expected a JSON object in response")
        if not isinstance(reply.get("model"), str) or not reply["model"]:
            raise ProfileError("response is missing model identity")
        if reply["model"] != self.model:
            raise ProfileError("response model does not match the requested model")
        return reply

    def completion(self, messages, **parameters):
        reply = self.post("/chat/completions", messages=messages, temperature=0,
                          max_completion_tokens=128, **parameters)
        choices = reply.get("choices")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            raise ProfileError("expected one chat completion choice")
        message = choices[0].get("message")
        if not isinstance(message, dict) or message.get("role") != "assistant":
            raise ProfileError("expected an assistant message")
        return message


def json_reply(raw, error):
    def reject_constant(value):
        raise ValueError(f"non-JSON number: {value}")

    try:
        return json.loads(raw, parse_constant=reject_constant)
    except (ValueError, RecursionError):
        raise ProfileError(error) from None


def text_reply(message):
    content = message.get("content")
    if not isinstance(content, str) or not content.strip() or message.get("tool_calls") not in (None, []):
        raise ProfileError("expected a non-empty assistant text reply")
    return content


def call_tool(endpoint):
    message = endpoint.completion(TOOL_MESSAGES, tools=TOOLS, tool_choice="auto")
    calls = message.get("tool_calls")
    if calls is None or calls == []:
        raise ProfileError("no tool call returned; check model tool support and server tool parser")
    if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
        raise ProfileError("expected one fixture tool call")
    call = calls[0]
    call_id = call.get("id")
    if call.get("type") != "function" or not isinstance(call_id, str) or not call_id.strip():
        raise ProfileError("fixture tool call is missing a function type or ID")
    fn = call.get("function")
    if not isinstance(fn, dict) or fn.get("name") != TOOL_NAME:
        raise ProfileError("unexpected tool name")
    args = fn.get("arguments")
    if not isinstance(args, str) or json_reply(args, "malformed fixture tool arguments") != TOOL_ARGUMENTS:
        raise ProfileError("unexpected fixture tool arguments")
    # Send the verified call back as conversation history. The only possible result is fixed.
    assistant = {"role": "assistant", "tool_calls": [call]}
    if isinstance(message.get("content"), str):
        assistant["content"] = message["content"]
    return [*TOOL_MESSAGES, assistant, {"role": "tool", "tool_call_id": call_id, "content": TOOL_RESULT}]


def check_tool_result(endpoint, messages):
    content = text_reply(endpoint.completion(messages, tools=TOOLS, tool_choice="none"))
    if not re.search(rf"\b{re.escape(TOOL_RESULT)}\b", content):
        raise ProfileError("assistant did not return the fixture code")


def check_embedding(endpoint, dimensions):
    reply = endpoint.post("/embeddings", input="A paper boat floats in a blue basin.", encoding_format="float")
    data = reply.get("data")
    if not isinstance(data, list) or len(data) != 1 or not isinstance(data[0], dict):
        raise ProfileError("expected one embedding")
    entry = data[0]
    if type(entry.get("index")) is not int or entry["index"] != 0:
        raise ProfileError("expected embedding index 0")
    vector = entry.get("embedding")
    if not isinstance(vector, list):
        raise ProfileError("expected a numeric embedding vector")
    if len(vector) != dimensions:
        raise ProfileError(f"expected {dimensions} embedding dimensions, received {len(vector)}")
    try:
        finite = all(type(value) in (int, float) and math.isfinite(value) for value in vector)
    except OverflowError:
        finite = False
    if not finite:
        raise ProfileError("embedding contains a non-finite or non-numeric value")


def report(step, endpoint, status, *, started=None, **details):
    if started is not None:
        details["elapsed_ms"] = round((time.monotonic() - started) * 1000, 1)
    print(json.dumps({"check": step, "model": endpoint.model, "status": status, **details}), flush=True)


def run_check(step, endpoint, check, **details):
    started = time.monotonic()
    try:
        value = check()
    except ProfileError as error:
        report(step, endpoint, "failed", started=started, error=str(error))
        return False, None
    except KeyboardInterrupt:
        report(step, endpoint, "cancelled", started=started)
        raise
    report(step, endpoint, "passed", started=started, **details)
    return True, value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for role in ("chat", "embedding"):
        parser.add_argument(f"--{role}-url", required=True, type=api_base, help="API base URL including /v1")
        parser.add_argument(f"--{role}-model", required=True, help="Expected model ID in API replies")
    parser.add_argument("--embedding-dimensions", required=True, type=int)
    parser.add_argument("--timeout", type=float, default=30, help="Socket timeout in seconds (default: %(default)s)")
    args = parser.parse_args(argv)
    if not 0 < args.timeout <= MAX_TIMEOUT_SECONDS:
        parser.error(f"--timeout must be greater than 0 and at most {MAX_TIMEOUT_SECONDS} seconds")
    if args.embedding_dimensions <= 0:
        parser.error("--embedding-dimensions must be positive")

    endpoints = []
    for role in ("chat", "embedding"):
        base = getattr(args, f"{role}_url")
        model = getattr(args, f"{role}_model")
        key_var = f"PROFILE_{role.upper()}_API_KEY"
        key = os.environ.get(key_var)
        if not model.strip():
            parser.error(f"--{role}-model must not be empty")
        if key and any(not 33 <= ord(char) <= 126 for char in key):
            parser.error(f"{key_var} must be a single ASCII bearer token")
        if key and base.scheme != "https" and not loopback(base.hostname):
            parser.error(f"{key_var} requires an HTTPS or loopback endpoint")
        endpoints.append(Endpoint(base, model, key, args.timeout))
    chat, embedding = endpoints

    try:
        chat_ok, _ = run_check("chat", chat, lambda: text_reply(chat.completion(CHAT)))
        tool_ok, messages = run_check("tool_call", chat, lambda: call_tool(chat))
        if tool_ok:
            tool_result_ok, _ = run_check("tool_result", chat, lambda: check_tool_result(chat, messages))
        else:
            report("tool_result", chat, "skipped", error="fixture tool call failed")
            tool_result_ok = False
        embedding_ok, _ = run_check("embedding", embedding, lambda: check_embedding(embedding, args.embedding_dimensions),
                                    dimensions=args.embedding_dimensions)
    except KeyboardInterrupt:
        return 130
    return 0 if all((chat_ok, tool_ok, tool_result_ok, embedding_ok)) else 1


if __name__ == "__main__":
    sys.exit(main())
