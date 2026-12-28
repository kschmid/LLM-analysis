"""A deterministic byte-token fixture. No model, network or deployment data needed."""

import asyncio
import json
import math
import re
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx

from llm_analysis.files import digest


def top(count, shift=0):
    return [
        {
            "id": i + 33,
            "logprob": math.log(0.55 - shift if i == 0 else (0.4 + shift) / max(1, count - 1)),
        }
        for i in range(count)
    ]


class SyntheticEndpoint:
    def __init__(self, *, serialized=False, corrupt_after_exit=False, wrong_answers=False):
        self.seen = []
        self.serialized = serialized
        self.corrupt_after_exit = corrupt_after_exit
        self.wrong_answers = wrong_answers
        self.cache = set()
        self.pending = {}
        self.max_batch = 0
        self.cutoff = None
        self.status = None
        self.truncate = 0
        self.temperature = None

    def trace(self, body):
        streams = body["streams"]
        steps = []
        for step in range(max(len(item["continuation"]) for item in streams)):
            batch = []
            for item in streams:
                if step >= len(item["continuation"]):
                    continue
                context = item["prefix"] + item["continuation"][:step]
                drift = (
                    self.corrupt_after_exit
                    and item["slot"] == 2
                    and [s["slot"] for s in streams] == [0, 1, 2, 3]
                    and step == 2
                )
                batch.append(
                    {
                        "slot": item["slot"],
                        "stream": item["stream"],
                        "prefix_sha256": digest(context),
                        "prefix_tokens": len(context),
                        "forced_token": item["continuation"][step],
                        "cache_state": "resident",
                        "top": top(body["top_k"], 0.03 if drift else 0),
                    }
                )
            steps.append(
                {
                    "path": "decode",
                    "batch_id": f"group-{step}",
                    "step": step,
                    "members": batch[:1] if self.serialized else batch,
                }
            )
        return {"steps": steps}

    def respond(self, body, headers):
        self.seen.append(body)
        if self.status:
            return self.status, {"error": {"code": "unknown"}}
        if "streams" in body:
            return 200, self.trace(body)
        raw = body.get("prompt")
        text = bytes(raw).decode(errors="replace") if isinstance(raw, list) else raw or ""
        query = body.get("messages", [{}])[0].get("content", "")
        n = len(raw) if raw is not None else 20
        budget = body.get("max_tokens", body.get("max_completion_tokens"))
        if self.cutoff and n + budget > self.cutoff:
            return 400, {"error": {"code": "context_length_exceeded"}}
        codes = re.findall(r"R\d+ code = (\d{8})", text)
        if self.wrong_answers and codes:
            codes[0] = "wrong"
        value = json.dumps(codes) if codes else "24"
        if isinstance(query, list):
            value = "red"
        if body.get("response_format"):
            value = '{"count":3}'
        answer = {"message": {"content": value}, "finish_reason": "stop"}
        if body.get("tools"):
            answer = {
                "message": {
                    "tool_calls": [
                        {
                            "function": {
                                "name": "check_locker",
                                "arguments": '{"locker":"B7","hall":"north"}',
                            }
                        }
                    ]
                },
                "finish_reason": "tool_calls",
            }
        if body.get("logprobs"):
            k = body.get("top_logprobs", body["logprobs"])
            answer["logprobs"] = {"top_logprobs": [{chr(t["id"]): t["logprob"] for t in top(k)}]}
        token = digest(body)
        cached = 8 if token in self.cache else 0
        self.cache.add(token)
        trace = {"slot": body.get("slot_id"), "reserved_output": budget}
        if "x-llm-analysis-group" in headers:
            group = headers["x-llm-analysis-group"]
            i = int(headers["x-llm-analysis-stream"])
            p = int(headers["x-llm-analysis-size"])
            trace["residency"] = {
                "group": group,
                "stream": i,
                "event_id": f"observed-{group}",
                "slot": i,
                "resident_streams": [i] if self.serialized else list(range(p)),
                "reserved_output": budget,
            }
        data = {
            "usage": {
                "prompt_tokens": n - self.truncate,
                "completion_tokens": budget if "Write a " in text else min(2, budget),
                "prompt_tokens_details": {"cached_tokens": cached},
            },
            "llm_analysis": trace,
            "choices": [answer],
            "system_fingerprint": "fixture-v1",
            "timings": {"prompt_per_second": 300, "predicted_per_second": 12},
        }
        return 200, data

    async def __call__(self, request):
        headers = request.headers
        if "x-llm-analysis-group" in headers and not self.serialized:
            group = headers["x-llm-analysis-group"]
            count = int(headers["x-llm-analysis-size"])
            waiting, event = self.pending.setdefault(group, ([], asyncio.Event()))
            waiting.append(request)
            if len(waiting) == count:
                self.max_batch = max(self.max_batch, count)
                event.set()
            await asyncio.wait_for(event.wait(), timeout=3)
            self.pending.pop(group, None)
        code, data = self.respond(json.loads(request.content), headers)
        return httpx.Response(code, json=data)


@contextmanager
def local_server(model):
    """Separate wire tests. Bind only the ephemeral loopback port."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            body = json.loads(raw)
            code, data = model.respond(body, {k.lower(): v for k, v in self.headers.items()})
            if code == 200 and body.get("stream"):
                first = {"choices": [{"delta": {"content": "rea"}}]}
                second = {
                    "choices": [{"delta": {"content": "dy"}, "finish_reason": "stop"}],
                    "usage": data["usage"],
                }
                reply = (
                    "data: "
                    + json.dumps(first)
                    + "\n\ndata: "
                    + json.dumps(second)
                    + "\n\ndata: [DONE]\n\n"
                ).encode()
                kind = "text/event-stream"
            else:
                reply = json.dumps(data).encode()
                kind = "application/json"
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1"
        finally:
            server.shutdown()
            thread.join()
