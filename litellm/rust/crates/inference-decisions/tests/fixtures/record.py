"""Records in `python_calls.json` what Python sends to a Decisions provider and answers the caller with.

Run from the repository root, after `uv sync --frozen --extra proxy --no-install-package litellm-admin-mcp`:

    uv run --frozen python litellm/rust/crates/inference-decisions/tests/fixtures/record.py

Every entry gives the public `route`, its `kwargs`, where `{base}` stands for the stand-in provider's address, and the
`reply` that provider gives. The script makes the call on Python and writes the `sent` request and the `response` beside
them. To add a case, add an entry with those three fields and run the script. `git diff` then shows every case Python now
answers differently, and an unchanged case keeps its text.

The recorded headers leave out the ones an HTTP client adds, the version in `x-nace-client` is masked, and nulls are left
out of the response.
"""

import asyncio
import json
import os
from collections.abc import Awaitable, Callable, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Final

os.environ["LITELLM_RUST"] = "0"
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

import litellm
from litellm.types.decisions import DecisionsResponse, OpenAIDecisionResponse

FIXTURE: Final = Path(__file__).resolve().parent / "python_calls.json"
CLIENT_HEADERS: Final = frozenset({"host", "accept", "accept-encoding", "content-length", "connection", "user-agent"})
ROUTES: Final[Mapping[str, Callable[..., Awaitable[DecisionsResponse | OpenAIDecisionResponse]]]] = {
    "adecisions": litellm.adecisions,
    "asystemone": litellm.asystemone,
}


def without_nulls(value: object) -> object:
    match value:
        case dict():
            return {name: without_nulls(field) for name, field in value.items() if field is not None}
        case list():
            return [without_nulls(item) for item in value]
        case _:
            return value


def recorded_header(name: str, value: str) -> str:
    return "litellm/<version>" if name == "x-nace-client" and value.startswith("litellm/") else value


async def recorded(call: Mapping[str, object]) -> Mapping[str, object]:
    sent: Final[list[Mapping[str, object]]] = []  # mutable-ok: the server thread appends the one request it gets
    reply: Final = json.dumps(call["reply"]).encode()

    class Provider(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body: Final = self.rfile.read(int(self.headers["content-length"]))
            names: Final = ((name.lower(), value) for name, value in self.headers.items())
            headers: Final = {name: recorded_header(name, value) for name, value in names if name not in CLIENT_HEADERS}
            sent.append({"body": json.loads(body), "headers": headers, "path": self.path})
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(reply)))
            self.end_headers()
            _ = self.wfile.write(reply)

        def log_message(self, format: str, *args: object) -> None:
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Provider) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        kwargs: Final = json.loads(
            json.dumps(call["kwargs"]).replace("{base}", f"http://127.0.0.1:{server.server_port}")
        )
        response: Final = await ROUTES[str(call["route"])](**kwargs)
        server.shutdown()
    [request] = sent
    answered: Final = {**call, "sent": request, "response": without_nulls(response.model_dump(mode="json"))}
    return call if answered == call else answered


async def main() -> None:
    calls: Final = json.loads(FIXTURE.read_text(encoding="utf-8"))
    answers: Final = {name: await recorded(call) for name, call in calls.items()}
    _ = FIXTURE.write_text(json.dumps(answers, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
