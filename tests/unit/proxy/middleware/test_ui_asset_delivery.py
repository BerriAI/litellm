import gzip
from pathlib import Path

import pytest
from starlette.applications import Starlette
from starlette.staticfiles import StaticFiles
from starlette.testclient import TestClient

from litellm.proxy.middleware.ui_asset_delivery import IMMUTABLE_CACHE_CONTROL, UIAssetDeliveryMiddleware

SCRIPT = b"console.log('litellm dashboard chunk');\n" * 200


def _client(directory: Path, *, immutable: bool) -> TestClient:
    (directory / "chunk.js").write_bytes(SCRIPT)
    (directory / "logo.png").write_bytes(bytes(range(256)) * 8)
    app = Starlette()
    app.mount("/assets", UIAssetDeliveryMiddleware(StaticFiles(directory=directory), immutable=immutable))
    return TestClient(app)


def test_script_is_gzipped_for_a_client_that_accepts_gzip(tmp_path: Path) -> None:
    client = _client(tmp_path, immutable=True)
    with client.stream("GET", "/assets/chunk.js", headers={"accept-encoding": "gzip"}) as response:
        wire = b"".join(response.iter_raw())
    assert response.headers["content-encoding"] == "gzip"
    assert response.headers["content-length"] == str(len(wire))
    assert "accept-encoding" in response.headers["vary"].lower()
    assert len(wire) < len(SCRIPT) // 10
    assert gzip.decompress(wire) == SCRIPT


def test_script_is_sent_as_is_to_a_client_that_refuses_gzip(tmp_path: Path) -> None:
    response = _client(tmp_path, immutable=True).get("/assets/chunk.js", headers={"accept-encoding": "identity"})
    assert "content-encoding" not in response.headers
    assert response.content == SCRIPT


def test_binary_asset_is_not_recompressed(tmp_path: Path) -> None:
    response = _client(tmp_path, immutable=True).get("/assets/logo.png", headers={"accept-encoding": "gzip"})
    assert "content-encoding" not in response.headers
    assert response.content == bytes(range(256)) * 8


def test_range_request_gets_uncompressed_bytes(tmp_path: Path) -> None:
    response = _client(tmp_path, immutable=True).get(
        "/assets/chunk.js", headers={"accept-encoding": "gzip", "range": "bytes=0-9"}
    )
    assert response.status_code == 206
    assert "content-encoding" not in response.headers
    assert response.content == SCRIPT[:10]


def test_gzipped_etag_differs_from_identity_etag_and_revalidates(tmp_path: Path) -> None:
    client = _client(tmp_path, immutable=False)
    identity = client.get("/assets/chunk.js", headers={"accept-encoding": "identity"})
    compressed = client.get("/assets/chunk.js", headers={"accept-encoding": "gzip"})
    assert compressed.headers["etag"] != identity.headers["etag"]
    revalidated = client.get(
        "/assets/chunk.js", headers={"accept-encoding": "gzip", "if-none-match": compressed.headers["etag"]}
    )
    assert revalidated.status_code == 304
    assert revalidated.headers["etag"] == compressed.headers["etag"]


@pytest.mark.parametrize("accept_encoding", ["gzip", "identity"])
def test_hashed_assets_are_cached_forever(tmp_path: Path, accept_encoding: str) -> None:
    response = _client(tmp_path, immutable=True).get("/assets/chunk.js", headers={"accept-encoding": accept_encoding})
    assert response.headers["cache-control"] == IMMUTABLE_CACHE_CONTROL


@pytest.mark.parametrize("accept_encoding", ["gzip", "identity"])
def test_html_mount_sets_no_long_lived_cache(tmp_path: Path, accept_encoding: str) -> None:
    response = _client(tmp_path, immutable=False).get("/assets/chunk.js", headers={"accept-encoding": accept_encoding})
    assert "cache-control" not in response.headers


def test_missing_asset_is_not_cached(tmp_path: Path) -> None:
    response = _client(tmp_path, immutable=True).get("/assets/missing.js", headers={"accept-encoding": "gzip"})
    assert response.status_code == 404
    assert "cache-control" not in response.headers
