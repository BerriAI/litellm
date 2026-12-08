"""An in-memory S3 that answers the object PUT, GET and DELETE calls the S3 storage backend makes."""

from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Final

import httpx

from litellm.llms.base_llm.files import s3_storage_backend

FAKE_S3_ENDPOINT: Final = "http://s3.test"


@contextmanager
def fake_s3(monkeypatch) -> Iterator[dict[str, bytes]]:
    """Yields the stored objects keyed by ``<bucket>/<key>``. Every request must carry a SigV4 signature."""
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-access-key-id")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-" + "secret")
    objects: Final[dict[str, bytes]] = {}

    def respond(request: httpx.Request) -> httpx.Response:
        if not request.headers.get("Authorization", "").startswith("AWS4-HMAC-SHA256"):
            return httpx.Response(403)
        path: Final = request.url.path.lstrip("/")
        if request.method == "PUT":
            objects[path] = request.content
            return httpx.Response(200)
        if request.method == "DELETE":
            objects.pop(path, None)
            return httpx.Response(204)
        return httpx.Response(200, content=objects[path]) if path in objects else httpx.Response(404)

    handler: Final = SimpleNamespace(client=httpx.AsyncClient(transport=httpx.MockTransport(respond)))
    monkeypatch.setattr(s3_storage_backend, "get_async_httpx_client", lambda **_: handler)
    yield objects
