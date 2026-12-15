"""Header-recording upstream for the relay cells. usage: hdr_upstream.py <port> <log.jsonl>

Logs every request's method, path, headers and body head to <log.jsonl>, with credential header values replaced by
their length, and answers with a canned body: an Anthropic Messages response for a path ending in /v1/messages,
an OpenAI chat completion otherwise."""
import json
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT, LOG = int(sys.argv[1]), sys.argv[2]
SECRET_HEADERS = frozenset({"authorization", "x-api-key", "api-key", "proxy-authorization", "cookie", "x-goog-api-key"})


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _record_and_answer(self):
        n = int(self.headers.get("content-length") or 0)
        body = self.rfile.read(n).decode("utf-8", "replace") if n else ""
        headers = [[k.lower(), (f"<redacted len={len(v)}>" if k.lower() in SECRET_HEADERS else v)] for k, v in self.headers.items()]
        with open(LOG, "a") as fh:
            fh.write(json.dumps({"at": time.time(), "method": self.command, "path": self.path, "headers": headers, "body": body[:4000]}) + "\n")
        if self.path.startswith("/a2a/"):
            # A2A 0.3 agent: any GET under /a2a/<name>/ is its card, a POST is a JSON-RPC message/send answered with one
            # agent message.
            base = "/".join(self.path.split("/")[:3])
            if self.command == "GET":
                out = {"protocolVersion": "0.3", "name": base.split("/")[-1], "description": "audit header recorder agent",
                       "version": "1.0.0", "url": f"http://127.0.0.1:{PORT}{base}/", "capabilities": {"streaming": False},
                       "defaultInputModes": ["text"], "defaultOutputModes": ["text"], "skills": []}
            else:
                try:
                    rid = json.loads(body).get("id") if body else None
                except ValueError:
                    rid = None
                out = {"jsonrpc": "2.0", "id": rid, "result": {"kind": "message", "role": "agent", "messageId": f"hdr-{uuid.uuid4().hex[:16]}",
                                                              "parts": [{"kind": "text", "text": "OK"}]}}
            data = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        try:
            stream = bool(json.loads(body).get("stream")) if body else False
        except ValueError:
            stream = False
        if stream:
            if self.path.rstrip("/").endswith("/v1/messages"):
                mid = f"msg_hdr_{uuid.uuid4().hex[:20]}"
                events = [
                    ("message_start", {"type": "message_start", "message": {"id": mid, "type": "message", "role": "assistant", "model": "claude-sonnet-4-5", "content": [], "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 12, "output_tokens": 1}}}),
                    ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
                    ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "OK"}}),
                    ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                    ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 2}}),
                    ("message_stop", {"type": "message_stop"}),
                ]
                data = "".join(f"event: {e}\ndata: {json.dumps(d)}\n\n" for e, d in events).encode()
            else:
                cid = f"chatcmpl-hdr-{uuid.uuid4().hex[:20]}"
                chunks = [{"id": cid, "object": "chat.completion.chunk", "created": int(time.time()), "model": "gpt-5.4-nano", "choices": [{"index": 0, "delta": {"role": "assistant", "content": "OK"}, "finish_reason": None}]},
                          {"id": cid, "object": "chat.completion.chunk", "created": int(time.time()), "model": "gpt-5.4-nano", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}]
                data = ("".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n").encode()
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if self.path.rstrip("/").endswith("/v1/messages"):
            out = {"id": f"msg_hdr_{uuid.uuid4().hex[:20]}", "type": "message", "role": "assistant", "model": "claude-sonnet-4-5",
                   "content": [{"type": "text", "text": "OK"}], "stop_reason": "end_turn", "stop_sequence": None,
                   "usage": {"input_tokens": 12, "output_tokens": 2}}
        else:
            out = {"id": f"chatcmpl-hdr-{uuid.uuid4().hex[:20]}", "object": "chat.completion", "created": int(time.time()), "model": "gpt-5.4-nano",
                   "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": 12, "completion_tokens": 2, "total_tokens": 14}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_POST = do_GET = do_PUT = _record_and_answer


ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
