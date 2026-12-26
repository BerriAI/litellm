import json
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from time import monotonic

LOGGER = logging.getLogger(__name__)
STARTED_AT = monotonic()


class MockProvider(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        pass

    def do_POST(self) -> None:
        started_at = monotonic()
        self.rfile.read(int(self.headers["Content-Length"]))

        match self.path:
            case "/primary/v1/chat/completions":
                route = "primary"
                status = 429
                payload = {"error": {"message": "Mock rate limit", "type": "rate_limit_error"}}
            case "/fallback/v1/chat/completions":
                route = "fallback"
                status = 200
                payload = {
                    "id": "mock-completion",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "mock-fallback",
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"},
                    ],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }
            case _:
                self.send_error(404)
                return

        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if status == 429:
            self.send_header("Retry-After", "1")
        self.end_headers()
        self.wfile.write(body)
        finished_at = monotonic()
        LOGGER.info(
            "%s status=%s start_ms=%.1f end_ms=%.1f",
            route,
            status,
            (started_at - STARTED_AT) * 1000,
            (finished_at - STARTED_AT) * 1000,
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    with ThreadingHTTPServer(("127.0.0.1", 8765), MockProvider) as server:
        LOGGER.info("Mock provider listening on http://127.0.0.1:8765")
        server.serve_forever()
