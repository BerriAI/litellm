"""Scripted ScaleDown and Mistral OCR upstream for the rig (no real keys for either are available). It answers
POST /summarization/abstractive and POST /compress/raw/ the way the ScaleDown provider in LiteLLM reads them, and POST
/v1/ocr with a Mistral OCR response. Each answer carries the lowercase form (rq + 12 letters) of the RQ + 12 uppercase
code in the request (for an OCR document sent as a base64 data URI, the code in the decoded text), and compress also returns the prompt marker, as a real compressed prompt keeps the prompt's words.
Every request's path and JSON body are appended to <dir>/upstream.jsonl. Auth headers are not recorded.
usage: fake_upstream.py <port> <dir>"""
import base64, json, re, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT, DIR = int(sys.argv[1]), sys.argv[2]
CODE, PROMPT = re.compile(r"RQ[A-Z]{12}"), re.compile(r"pm[0-9a-f]{32}")


def answer(text):
    m = CODE.search(text)
    return m.group(0).lower() if m else "rqnocodefoundxx"


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("content-length") or 0)).decode("utf-8", "replace")
        with open(f"{DIR}/upstream.jsonl", "a") as f:
            f.write(json.dumps({"path": self.path, "body": body}) + "\n")
        req = json.loads(body or "{}")
        if self.path.rstrip("/") == "/summarization/abstractive":
            text = str(req.get("text", ""))
            out = {"summary": f"The note asks for code {answer(text)}.", "input_tokens": len(text.split())}
        elif self.path.rstrip("/") == "/compress/raw":
            prompt = f"{req.get('context', '')} {req.get('prompt', '')}"
            m = PROMPT.search(prompt)
            out = {"results": {"compressed_prompt": f"ref {m.group(0) if m else ''} code {answer(prompt)}",
                               "original_prompt_tokens": len(prompt.split()), "compressed_prompt_tokens": 4},
                   "successful": True}
        elif self.path.split("?")[0] == "/v1/ocr":
            doc = json.dumps(req.get("document"))
            url = (req.get("document") or {}).get("document_url") or (req.get("document") or {}).get("image_url") or ""
            url = url.get("url", "") if isinstance(url, dict) else url
            text = doc
            if isinstance(url, str) and url.startswith("data:") and "," in url:
                try:
                    text += " " + base64.b64decode(url.split(",", 1)[1]).decode("utf-8", "replace")
                except ValueError:
                    pass
            if "FAIL400" in text:
                data = json.dumps({"object": "error", "message": f"Document could not be read: {answer(text)}", "type": "invalid_request_error", "code": "1400"}).encode()
                self.send_response(400)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            out = {"pages": [{"index": 0, "markdown": f"# Note\n\nCode {answer(text)}", "images": [],
                              "dimensions": {"dpi": 200, "height": 2200, "width": 1700}}],
                   "model": "mistral-ocr-2505-completion", "document_annotation": None,
                   "usage_info": {"pages_processed": 1, "doc_size_bytes": len(doc)}}
        else:
            self.send_response(404)
            self.end_headers()
            return
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
