import tempfile
from datetime import timedelta
from hashlib import sha256
from io import BufferedReader, FileIO
from itertools import repeat
from os import utime
from pathlib import Path
from typing import Final

import jwt
import pytest
from anyio import AsyncFile
from anyio import Path as AsyncPath
from fastapi import FastAPI
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from pydantic import SecretStr
from starlette.staticfiles import StaticFiles
from starlette.types import Message, Receive, Scope, Send

from litellm._version import version
from litellm.proxy import ui_static
from litellm.proxy.control_plane.app import LicenseRequired, create_app
from litellm.proxy.control_plane.audit.pipeline import Batch, Delivered, DeliveryResult
from litellm.proxy.control_plane.auth.dependencies import get_token_verifier
from litellm.proxy.control_plane.auth.jwt import PyJwkClientLookup, SessionTokenCodec, build_token_verifier
from litellm.proxy.control_plane.auth.login import LOCKOUT_FAILURES, LoginService, LoginThrottle
from litellm.proxy.control_plane.auth.rbac import VIEWER_ROLE, build_principal
from litellm.proxy.control_plane.auth.router import get_login_service
from litellm.proxy.control_plane.container import InvalidRolePolicy, build_container
from litellm.proxy.control_plane.settings import ControlPlaneSettings
from litellm.proxy.middleware.per_request_root_path_middleware import PerRequestRootPathMiddleware
from litellm.proxy.ui_static import mount_admin_ui
from tests.unit.proxy.middleware.test_malformed_host_header_middleware import needs_an_unparseable_bracketed_host

MASTER_KEY: Final = "01234567890123456789012345678901"


class Licensed:
    def is_premium(self) -> bool:
        return True


class Unlicensed:
    def is_premium(self) -> bool:
        return False


class BrokenCloseSink:
    name: Final = "broken"

    async def deliver(self, batch: Batch) -> DeliveryResult:
        return Delivered(len(batch))

    async def close(self) -> None:
        raise RuntimeError("sink refused to close")


class ShutdownCounter(SpanProcessor):  # mutable-ok: counts provider shutdowns for assertions
    def __init__(self) -> None:
        self.shutdowns = 0

    def shutdown(self) -> None:
        self.shutdowns += 1


def _settings(**overrides: object) -> ControlPlaneSettings:
    return ControlPlaneSettings.model_validate(
        {"LITELLM_MASTER_KEY": MASTER_KEY, "UI_USERNAME": "admin", "UI_PASSWORD": "pw", **overrides}
    )


def _client(settings: ControlPlaneSettings | None = None) -> TestClient:
    return TestClient(create_app(build_container(settings or _settings()), Licensed()))


@pytest.fixture
def control_plane_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("LITELLM_UI_PATH", str(tmp_path))
    (tmp_path / "litellm-control-plane-ui.txt").write_text("control_plane_api\n", encoding="utf-8")
    (tmp_path / "index.html").touch()
    (tmp_path / "_next").mkdir()
    return tmp_path


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def proxy_reads(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    reads: Final[list[int]] = []  # mutable-ok: measure bytes read through the injected opener

    class ObservedReader(BufferedReader):
        def read(self, size: int = -1, /) -> bytes:
            data: Final = super().read(size)
            reads.append(len(data))
            return data

    async def open_observed(path: str, mode: str) -> AsyncFile[bytes]:
        assert mode == "rb"
        return AsyncFile(ObservedReader(FileIO(path, mode)))

    monkeypatch.setattr(ui_static, "open_file", open_observed)
    return reads


def test_app_refuses_to_build_without_a_valid_license() -> None:
    with pytest.raises(LicenseRequired):
        create_app(build_container(_settings()), Unlicensed())


def test_health_routes_need_no_credentials() -> None:
    client: Final = _client()
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/readyz").json() == {"status": "ok"}


@needs_an_unparseable_bracketed_host
@pytest.mark.parametrize("host", ("[1:2]", "[ffff:1]"))
@pytest.mark.parametrize("route", ("/healthz", "/api/v1/dataplanes"))
def test_control_plane_answers_400_for_a_host_header_starlette_cannot_parse(host: str, route: str) -> None:
    response: Final = _client().get(route, headers={"host": host})

    assert (response.status_code, response.headers["content-type"]) == (400, "application/problem+json")
    assert (response.json()["status"], response.json()["detail"]) == (400, "Invalid host header")


@pytest.mark.parametrize("path", ("/healthz", "/readyz"))
def test_control_plane_beneath_ui_root_preserves_health_redirect(
    control_plane_export: Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    monkeypatch.setenv("SERVER_ROOT_PATH", "/ui")
    client: Final = _client()
    stripped: Final = client.get(f"{path}/", follow_redirects=False)
    kept: Final = client.get(f"/ui{path}/", follow_redirects=False)
    assert stripped.status_code == kept.status_code == 307
    assert kept.headers["location"] == "http://testserver/ui" + path
    assert client.get(f"/ui{path}/").json() == {"status": "ok"}


@pytest.mark.parametrize("path", ("/.well-known/litellm-ui-config", "/litellm/.well-known/litellm-ui-config"))
def test_ui_discovery_advertises_the_configured_control_plane_api(path: str, control_plane_export: Path) -> None:
    response: Final = _client(_settings(api_prefix="/control/v1")).get(path, headers={"Origin": "https://other.test"})
    assert response.status_code == 200, response.text
    body: Final = response.json()
    assert body["mode"] == "control_plane_api"
    assert body["control_plane_api_prefix"] == "/control/v1"
    assert body["litellm_version"] == (None if version == "unknown" else version)
    assert body["is_control_plane"] is False
    assert body["workers"] == []
    assert body["proxy_base_url"] is None
    assert "access-control-allow-origin" not in response.headers


@pytest.mark.parametrize("volume_exists", (False, True))
def test_control_plane_only_populates_ui_volume_from_marked_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, volume_exists: bool
) -> None:
    packaged: Final = tmp_path / "packaged"
    volume: Final = tmp_path / "volume"
    packaged.mkdir()
    (packaged / "index.html").write_text("<html>Packaged dashboard</html>", encoding="utf-8")
    (packaged / "_next").mkdir()
    if volume_exists:
        volume.mkdir()
    monkeypatch.setattr(ui_static, "_PACKAGED_UI_PATH", str(packaged))
    monkeypatch.setenv("LITELLM_UI_PATH", str(volume))

    unmarked: Final = _client()
    discovery: Final = "/.well-known/litellm-ui-config"
    assert unmarked.get("/ui/").status_code == unmarked.get(discovery).status_code == 404
    assert volume.exists() == volume_exists
    assert not list(volume.glob("*"))

    (packaged / "litellm-control-plane-ui.txt").touch()
    marked: Final = _client()
    assert marked.get(discovery).json()["mode"] == "control_plane_api"
    assert marked.get("/ui/").text == "<html>Packaged dashboard</html>"


@pytest.mark.parametrize("root", ("", "/control"))
def test_control_plane_does_not_serve_unmarked_exports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, root: str
) -> None:
    monkeypatch.setenv("LITELLM_UI_PATH", str(tmp_path))
    monkeypatch.setenv("SERVER_ROOT_PATH", root)
    (tmp_path / "index.html").write_text("<html>Legacy home</html>", encoding="utf-8")
    (tmp_path / "login.html").write_text("<html>Legacy login</html>", encoding="utf-8")
    (tmp_path / "_next").mkdir()
    (tmp_path / "_next" / "dashboard.js").touch()
    client: Final = _client()
    for prefix in {"", root}:
        for path in (
            "/ui/",
            "/ui/login/",
            "/_next/dashboard.js",
            "/.well-known/litellm-ui-config",
            "/litellm/.well-known/litellm-ui-config",
        ):
            assert client.get(prefix + path).status_code == 404
    proxy: Final = FastAPI()
    mount_admin_ui(proxy)
    assert TestClient(proxy).get("/ui/login/").text == "<html>Legacy login</html>"


@pytest.mark.parametrize(("route", "status"), (("dataplanes", 401), ("openapi.json", 200)))
def test_control_plane_does_not_rebase_api_without_ui(
    control_plane_export: Path, monkeypatch: pytest.MonkeyPatch, route: str, status: int
) -> None:
    (control_plane_export / "litellm-control-plane-ui.txt").unlink()
    monkeypatch.setenv("SERVER_ROOT_PATH", "/x")
    client: Final = _client()
    assert client.get(f"/api/v1/{route}").status_code == status
    assert client.get(f"/x/api/v1/{route}").status_code == 404


def test_control_plane_serves_the_dashboard_export(control_plane_export: Path) -> None:
    tmp_path: Final = control_plane_export
    (tmp_path / "index.html").write_text("<html>Dashboard home</html>", encoding="utf-8")
    (tmp_path / "login.html").write_text("<html>Dashboard login</html>", encoding="utf-8")
    assets: Final = tmp_path / "_next"
    (assets / "dashboard.js").write_text("export {};", encoding="utf-8")
    client: Final = _client()
    assert client.get("/ui/").text == "<html>Dashboard home</html>"
    login: Final = client.get("/ui/login/")
    assert login.text == "<html>Dashboard login</html>"
    assert login.headers["X-Frame-Options"] == "DENY"
    assert login.headers["Content-Security-Policy"] == "frame-ancestors 'none'"
    assert client.get("/_next/dashboard.js").text == "export {};"
    assert client.get("/litellm-asset-prefix/_next/dashboard.js").text == "export {};"


@pytest.mark.parametrize("root", ("", "/gateway"))
def test_disabled_control_plane_ui_keeps_discovery_and_api_login(
    control_plane_export: Path, monkeypatch: pytest.MonkeyPatch, root: str
) -> None:
    monkeypatch.setenv("DISABLE_ADMIN_UI", "true")
    monkeypatch.setenv("SERVER_ROOT_PATH", root)
    (control_plane_export / "_next" / "dashboard.js").touch()
    client: Final = _client()
    for prefix in {"", root}:
        for path in ("/ui/", "/ui/login/", "/_next/dashboard.js", "/litellm-asset-prefix/_next/dashboard.js"):
            assert client.get(prefix + path).status_code == 404
        for path in ("/.well-known/litellm-ui-config", "/litellm/.well-known/litellm-ui-config"):
            discovery = client.get(prefix + path)
            assert (discovery.status_code, discovery.json()["admin_ui_disabled"]) == (200, True)
        assert (
            client.post(f"{prefix}/api/v1/auth/login", json={"username": "admin", "password": "pw"}).status_code == 200
        )


@pytest.mark.parametrize("request_prefix", ("", "/gateway"))
def test_control_plane_ui_uses_server_root_path(
    control_plane_export: Path, monkeypatch: pytest.MonkeyPatch, request_prefix: str
) -> None:
    tmp_path: Final = control_plane_export
    monkeypatch.setenv("SERVER_ROOT_PATH", "/gateway")
    (tmp_path / "index.html").write_text(
        '<script src="/litellm-asset-prefix/_next/dashboard.js"></script>', encoding="utf-8"
    )
    assets: Final = tmp_path / "_next"
    script: Final = 'fetch("/litellm/.well-known/litellm-ui-config");'
    (assets / "dashboard.js").write_text(script, encoding="utf-8")
    (assets / "dashboard.mjs").write_text(script, encoding="utf-8")
    (assets / "dashboard.js.map").write_text('{"file":"/litellm-asset-prefix/_next/dashboard.js"}', encoding="utf-8")
    client: Final = _client()
    html: Final = client.get(f"{request_prefix}/ui/")
    assert html.status_code == 200
    assert html.text == '<script src="/gateway/_next/dashboard.js"></script>'
    rewritten: Final = 'fetch("/gateway/.well-known/litellm-ui-config");'
    assert client.get(f"{request_prefix}/_next/dashboard.js").text == rewritten
    assert client.get(f"{request_prefix}/_next/dashboard.mjs").text == rewritten
    assert client.get(f"{request_prefix}/_next/dashboard.js.map").json() == {"file": "/gateway/_next/dashboard.js"}
    discovery: Final = client.get(f"{request_prefix}/.well-known/litellm-ui-config")
    assert discovery.status_code == 200
    assert discovery.json()["server_root_path"] == "/gateway"
    assert discovery.json()["control_plane_api_prefix"] == "/api/v1"
    assert client.get(f"{request_prefix}/litellm/.well-known/litellm-ui-config").json() == discovery.json()
    docs: Final = client.get("/api/v1/docs")
    assert 'data-openapi-url="/api/v1/openapi.json"' in docs.text


@pytest.mark.parametrize("proxy_first", (False, True))
def test_proxy_and_control_plane_serve_their_own_roots_from_a_shared_export(
    control_plane_export: Path, monkeypatch: pytest.MonkeyPatch, proxy_first: bool
) -> None:
    tmp_path: Final = control_plane_export
    html: Final = '<script src="/litellm-asset-prefix/_next/dashboard.js"></script>'
    script: Final = 'fetch("/litellm/.well-known/litellm-ui-config");'
    (tmp_path / "index.html").write_text(html, encoding="utf-8")
    assets: Final = tmp_path / "_next"
    (assets / "dashboard.js").write_text(script, encoding="utf-8")
    (tmp_path / "login.html").write_text(html, encoding="utf-8")
    before: Final = {
        file: (file.read_bytes(), file.stat().st_ino, file.stat().st_mtime_ns)
        for file in tmp_path.rglob("*")
        if file.is_file()
    }

    monkeypatch.setenv("SERVER_ROOT_PATH", "/control")
    proxy: Final = FastAPI(root_path="/proxy")
    if proxy_first:
        mount_admin_ui(proxy)
    control_client: Final = _client()
    if not proxy_first:
        mount_admin_ui(proxy)
    proxy_client: Final = TestClient(proxy)
    assert proxy_client.get("/proxy/ui/").text == '<script src="/proxy/_next/dashboard.js"></script>'
    assert proxy_client.get("/proxy/_next/dashboard.js").text == 'fetch("/proxy/.well-known/litellm-ui-config");'

    assert control_client.get("/control/ui/").text == '<script src="/control/_next/dashboard.js"></script>'
    assert control_client.get("/control/_next/dashboard.js").text == 'fetch("/control/.well-known/litellm-ui-config");'
    assert (tmp_path / "index.html").read_text(encoding="utf-8") == html
    assert (assets / "dashboard.js").read_text(encoding="utf-8") == script
    assert proxy_client.get("/proxy/ui/login/").text == '<script src="/proxy/_next/dashboard.js"></script>'
    assert control_client.get("/control/ui/login/").text == '<script src="/control/_next/dashboard.js"></script>'
    assert {
        file: (file.read_bytes(), file.stat().st_ino, file.stat().st_mtime_ns)
        for file in tmp_path.rglob("*")
        if file.is_file()
    } == before


@pytest.mark.parametrize("startup_root", ("", "/api"))
def test_proxy_ui_static_representation_uses_only_the_startup_root(
    control_plane_export: Path, startup_root: str
) -> None:
    html: Final = '<script src="/litellm-asset-prefix/_next/dashboard.js"></script>'
    script: Final = 'fetch("/litellm/.well-known/litellm-ui-config");'
    files: Final = control_plane_export / "_next"
    (control_plane_export / "index.html").write_text(html)
    (files / "dashboard.js").write_text(script)
    app: Final = FastAPI(root_path=startup_root)
    mount_admin_ui(app)
    app.add_middleware(PerRequestRootPathMiddleware, root_paths=("/tenant-a", "/tenant-b"))
    client: Final = TestClient(app)
    expected_html: Final = html.replace("/litellm-asset-prefix", startup_root) if startup_root else html
    expected_script: Final = (
        script.replace("/litellm/.well-known", f"{startup_root}/.well-known") if startup_root else script
    )
    first: Final = client.get("/tenant-a/_next/dashboard.js")
    for prefix in ("/tenant-a", "/tenant-b"):
        assert client.get(f"{prefix}/ui/").text == expected_html
        response = client.get(f"{prefix}/_next/dashboard.js")
        assert response.text == expected_script
        assert response.headers["etag"] == first.headers["etag"]
        assert (
            client.get(f"{prefix}/_next/dashboard.js", headers={"If-None-Match": first.headers["etag"]}).status_code
            == 304
        )
    assert (control_plane_export / "index.html").read_text() == html
    assert (files / "dashboard.js").read_text() == script
    if not startup_root:
        baseline: Final = FastAPI()
        baseline.mount("/_next", StaticFiles(directory=files))
        assert first.headers["etag"] == TestClient(baseline).get("/_next/dashboard.js").headers["etag"]


def test_proxy_ui_revalidates_across_independently_prepared_exports(control_plane_export: Path) -> None:
    asset: Final = control_plane_export / "_next" / "dashboard.js"
    asset.write_text('fetch("/litellm/.well-known/litellm-ui-config");')
    utime(asset, (1_700_000_000, 1_700_000_000))
    first: Final = FastAPI(root_path="/api")
    second: Final = FastAPI(root_path="/api")
    mount_admin_ui(first)
    mount_admin_ui(second)

    url: Final = "/api/_next/dashboard.js"
    response: Final = TestClient(first).get(url)
    assert response.text == 'fetch("/api/.well-known/litellm-ui-config");'
    assert response.headers["last-modified"] == "Tue, 14 Nov 2023 22:13:20 GMT"
    conditional: Final = TestClient(second).get(url, headers={"If-None-Match": response.headers["etag"]})
    assert (conditional.status_code, conditional.headers["etag"], conditional.content) == (
        304,
        response.headers["etag"],
        b"",
    )
    utime(asset, (1_700_000_001, 1_700_000_001))
    third: Final = FastAPI(root_path="/api")
    mount_admin_ui(third)
    assert TestClient(third).get(url).headers["etag"] == response.headers["etag"]


@pytest.mark.parametrize("restart", (False, True))
@pytest.mark.parametrize("validator", ("etag", "last-modified"))
def test_proxy_ui_revalidates_after_atomic_same_metadata_replacement(
    control_plane_export: Path, restart: bool, validator: str
) -> None:
    asset: Final = control_plane_export / "_next" / "root-change-check.js"
    asset.write_text('const probe = "/litellm-asset-prefix/one";')
    utime(asset, (1_700_000_000, 1_700_000_000))
    first: Final = FastAPI(root_path="/api")
    mount_admin_ui(first)
    url: Final = "/api/_next/root-change-check.js"
    original: Final = TestClient(first).get(url)
    assert original.text == 'const probe = "/api/one";'

    incoming: Final = asset.with_suffix(".incoming")
    incoming.write_text('const probe = "/litellm-asset-prefix/two";')
    utime(incoming, (1_700_000_000, 1_700_000_000))
    incoming.replace(asset)

    second: Final = FastAPI(root_path="/api")
    if restart:
        mount_admin_ui(second)
    header: Final = "If-None-Match" if validator == "etag" else "If-Modified-Since"
    response: Final = TestClient(second if restart else first).get(url, headers={header: original.headers[validator]})
    assert (response.status_code, response.text) == (200, 'const probe = "/api/two";')
    assert response.headers["etag"] != original.headers["etag"]


@pytest.mark.parametrize("asset_name", ("large.woff2", "plain.js"))
def test_proxy_ui_uses_native_ranges_and_validators_for_unchanged_assets(
    control_plane_export: Path, proxy_reads: list[int], asset_name: str
) -> None:
    assets: Final = control_plane_export / "_next"
    (assets / asset_name).write_bytes(b"plain text")
    app: Final = FastAPI(root_path="/api")
    mount_admin_ui(app)
    native: Final = FastAPI()
    native.mount("/_next", StaticFiles(directory=assets))
    headers: Final = {"Range": "bytes=0-0"}
    expected: Final = TestClient(native).get(f"/_next/{asset_name}", headers=headers)
    response: Final = TestClient(app).get(f"/api/_next/{asset_name}", headers=headers)
    assert (response.status_code, response.headers, response.content) == (
        expected.status_code,
        expected.headers,
        expected.content,
    )
    assert proxy_reads == ([] if asset_name.endswith(".woff2") else [len(b"plain text")])


@pytest.mark.parametrize("marked", (False, True))
def test_proxy_flat_export_keeps_the_native_json_not_found(control_plane_export: Path, marked: bool) -> None:
    if not marked:
        (control_plane_export / "litellm-control-plane-ui.txt").unlink()
    (control_plane_export / "404.html").write_text("<h1>Not found</h1>")
    (control_plane_export / "login.html").write_text("<h1>Login</h1>")
    app: Final = FastAPI(root_path="/api")
    mount_admin_ui(app)
    client: Final = TestClient(app)
    response: Final = client.get("/ui/missing/")
    assert (response.status_code, response.headers["content-type"], response.content) == (
        404,
        "application/json",
        b'{"detail":"Not Found"}',
    )
    assert client.get("/api/ui/login/").text == "<h1>Login</h1>"
    raw: Final = client.get("/api/ui/login.html")
    assert (raw.status_code, raw.json()) == (404, {"detail": "Not Found"})


def test_proxy_read_only_flat_export_matches_native_static_files(control_plane_export: Path) -> None:
    (control_plane_export / "litellm-control-plane-ui.txt").unlink()
    page: Final = b'<script src="/litellm-asset-prefix/_next/dashboard.js"></script>'
    (control_plane_export / "keys.html").write_bytes(page)
    (control_plane_export / "404.html").write_bytes(b"<h1>Missing</h1>")
    baseline_app: Final = FastAPI(root_path="/gateway")
    baseline_app.mount("/ui", StaticFiles(directory=control_plane_export, html=True))
    baseline: Final = TestClient(baseline_app)
    app: Final = FastAPI(root_path="/gateway")
    control_plane_export.chmod(0o555)
    try:
        mount_admin_ui(app)
        client: Final = TestClient(app)
        for path, status, content in (
            ("/ui/keys.html", 200, page),
            ("/ui/keys/", 404, b"<h1>Missing</h1>"),
            ("/ui/missing/", 404, b"<h1>Missing</h1>"),
        ):
            expected: Final = baseline.get("/gateway" + path)
            response: Final = client.get("/gateway" + path)
            assert (response.status_code, response.content, response.headers) == (status, content, expected.headers)
    finally:
        control_plane_export.chmod(0o755)


@pytest.mark.parametrize(
    ("name", "content", "expected"),
    (
        ("probe.xml", b"<url>/litellm-asset-prefix/_next/a</url>", b"<url>/api/_next/a</url>"),
        ("custom", b"/litellm/.well-known/litellm-ui-config", b"/api/.well-known/litellm-ui-config"),
        ("custom.bin", b"\xff/litellm-asset-prefix/a", b"\xff/litellm-asset-prefix/a"),
        ("custom.png", b"/litellm-asset-prefix/a", b"/litellm-asset-prefix/a"),
    ),
)
def test_rooted_proxy_rewrites_utf8_except_binary_assets(
    control_plane_export: Path, name: str, content: bytes, expected: bytes
) -> None:
    asset: Final = control_plane_export / "_next" / name
    asset.write_bytes(content)
    app: Final = FastAPI(root_path="/api")
    mount_admin_ui(app)
    response: Final = TestClient(app).get(f"/api/_next/{name}")
    assert (response.status_code, response.content, asset.read_bytes()) == (200, expected, content)


@pytest.mark.parametrize("size", (40 * 1024 * 1024, 129 * 1024 * 1024))
def test_rooted_proxy_reuses_large_rewritten_range(
    control_plane_export: Path, proxy_reads: list[int], size: int
) -> None:
    asset: Final = control_plane_export / "_next" / "large.js"
    prefix: Final = b"/litellm-asset-prefix"
    boundary: Final = 256 * 1024
    padding: Final = b"a" * (boundary - 4)
    last: Final = b'\r\nconst url = "/litellm/.well-known/litellm-ui-config";'
    middle: Final = b"a" * (size - len(padding) - len(prefix) - len(last))
    asset.write_bytes(padding + prefix + middle + last)
    expected: Final = padding + b"/api" + middle + b'\nconst url = "/api/.well-known/litellm-ui-config";'
    app: Final = FastAPI(root_path="/api")
    mount_admin_ui(app)
    client: Final = TestClient(app)
    url: Final = "/api/_next/large.js"
    first: Final = client.get(url, headers={"Range": f"bytes={len(padding)}-{len(padding) + 3}"})
    assert (first.status_code, first.content, first.headers["etag"]) == (
        206,
        b"/api",
        f'"{sha256(expected).hexdigest()}"',
    )

    read_before_range: Final = len(proxy_reads)
    ranged: Final = client.get(url, headers={"Range": "bytes=-1", "If-Range": first.headers["etag"]})
    assert (ranged.status_code, ranged.content, ranged.headers["content-range"]) == (
        206,
        b";",
        f"bytes {len(expected) - 1}-{len(expected) - 1}/{len(expected)}",
    )
    range_reads: Final = proxy_reads[read_before_range:]
    if size == 40 * 1024 * 1024:
        assert proxy_reads[:read_before_range] == [size]
        assert range_reads == []
    else:
        assert 0 < sum(range_reads) <= 2 * boundary


def test_large_rewritten_range_keeps_file_open_when_replaced(
    control_plane_export: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ui_static, "_MAX_PROXY_REWRITTEN_BYTES", 4096)
    asset: Final = control_plane_export / "_next" / "large.js"
    old: Final = b"/litellm-asset-prefix/" + b"a" * 8192
    asset.write_bytes(old)
    incoming: Final = asset.with_suffix(".incoming")
    incoming.write_bytes(old[:-1] + b"b")
    app: Final = FastAPI(root_path="/api")
    mount_admin_ui(app)

    async def replace_on_headers(scope: Scope, receive: Receive, send: Send) -> None:
        async def replace_then_send(message: Message) -> None:
            if message["type"] == "http.response.start":
                incoming.replace(asset)
            await send(message)

        await app(scope, receive, replace_then_send)

    response: Final = TestClient(replace_on_headers).get("/api/_next/large.js", headers={"Range": "bytes=-1"})
    expected_etag: Final = sha256(old.replace(b"/litellm-asset-prefix", b"/api")).hexdigest()
    assert (response.status_code, response.content, response.headers["etag"]) == (206, b"a", f'"{expected_etag}"')
    latest: Final = TestClient(app).get("/api/_next/large.js", headers={"Range": "bytes=-1"})
    assert (latest.status_code, latest.content) == (206, b"b")
    assert latest.headers["etag"] != response.headers["etag"]


@pytest.mark.parametrize(("prefix", "suffix"), [(b"/litellm-asset-prefix/", b"a"), (b"", b"b")])
def test_large_proxy_range_is_indexed_at_mount(
    control_plane_export: Path, monkeypatch: pytest.MonkeyPatch, prefix: bytes, suffix: bytes
) -> None:
    monkeypatch.setattr(ui_static, "_MAX_PROXY_REWRITTEN_BYTES", 4096)
    (control_plane_export / "_next" / "large.js").write_bytes(prefix + b"x" * 8192 + suffix)
    app: Final = FastAPI(root_path="/api")
    mount_admin_ui(app)

    def unexpected_index(*args: object) -> None:
        pytest.fail("The first range should not scan a file present at mount time")

    monkeypatch.setattr(ui_static, "_index_rewritten_proxy_asset", unexpected_index)
    response: Final = TestClient(app).get("/api/_next/large.js", headers={"Range": "bytes=-1"})
    assert (response.status_code, response.content) == (206, suffix)


def test_control_plane_revalidates_same_metadata_replacement(
    control_plane_export: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SERVER_ROOT_PATH", "/control")
    asset: Final = control_plane_export / "_next" / "dashboard.js"
    asset.write_text('const probe = "/litellm-asset-prefix/one";')
    utime(asset, (1_700_000_000, 1_700_000_000))
    client: Final = _client()
    url: Final = "/control/_next/dashboard.js"
    original: Final = client.get(url)
    assert original.text == 'const probe = "/control/one";'
    assert client.get(url, headers={"If-None-Match": original.headers["etag"]}).status_code == 304

    incoming: Final = asset.with_suffix(".incoming")
    incoming.write_text('const probe = "/litellm-asset-prefix/two";')
    utime(incoming, (1_700_000_000, 1_700_000_000))
    incoming.replace(asset)

    response: Final = client.get(url, headers={"If-None-Match": original.headers["etag"]})
    assert (response.status_code, response.text) == (200, 'const probe = "/control/two";')
    assert response.headers["etag"] != original.headers["etag"]
    old_date: Final = original.headers["last-modified"]
    for headers in ({"If-Modified-Since": old_date}, {"Range": "bytes=0-0", "If-Range": old_date}):
        dated: Final = client.get(url, headers=headers)
        assert (dated.status_code, dated.content) == (200, response.content)


def test_control_plane_discovery_uses_the_asgi_request_root_path(
    control_plane_export: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SERVER_ROOT_PATH", raising=False)
    app: Final = create_app(build_container(_settings()), Licensed())
    response: Final = TestClient(app, root_path="/mounted").get("/mounted/.well-known/litellm-ui-config")
    assert response.status_code == 200
    assert response.json()["server_root_path"] == "/mounted"


def test_control_plane_ui_uses_its_asgi_mount_prefix(
    control_plane_export: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp_path: Final = control_plane_export
    monkeypatch.delenv("SERVER_ROOT_PATH", raising=False)
    asset_path: Final = "/litellm-asset-prefix/_next/dashboard.js"
    discovery_path: Final = "/litellm/.well-known/litellm-ui-config"
    html: Final = f'<script src="{asset_path}"></script>'
    script: Final = f'fetch("{discovery_path}");'
    (tmp_path / "index.html").write_text(html, encoding="utf-8")
    assets: Final = tmp_path / "_next"
    (assets / "dashboard.js").write_text(script, encoding="utf-8")
    (assets / "legacy.js").write_bytes(b"// legacy code page \xa0")
    app: Final = create_app(build_container(_settings()), Licensed())
    parent: Final = FastAPI()
    parent.mount("/mounted", app)
    client: Final = TestClient(parent)
    unmounted: Final = TestClient(app)

    original: Final = unmounted.get("/ui/")
    response: Final = client.get("/mounted/ui/", headers={"If-None-Match": original.headers["etag"]})
    assert response.status_code == 200, response.text
    assert response.text == '<script src="/mounted/_next/dashboard.js"></script>'
    assert client.get(asset_path).status_code == 404
    assert client.get("/mounted/_next/dashboard.js").text == 'fetch("/mounted/.well-known/litellm-ui-config");'
    assert client.get("/mounted/_next/legacy.js").content == b"// legacy code page \xa0"
    assert client.get("/mounted/.well-known/litellm-ui-config").json()["server_root_path"] == "/mounted"
    assert original.text == html
    assert unmounted.get(asset_path).text == script


def test_mounted_ui_revalidates_rewritten_assets(control_plane_export: Path) -> None:
    tmp_path: Final = control_plane_export
    (tmp_path / "index.html").write_text("<html>Dashboard</html>", encoding="utf-8")
    assets: Final = tmp_path / "_next"
    script: Final = assets / "dashboard.js"
    script.write_text('const prefix = "/litellm-asset-prefix";', encoding="utf-8")
    timestamp: Final = 1_700_000_000
    utime(script, (timestamp, timestamp))
    app: Final = create_app(build_container(_settings()), Licensed())
    parent: Final = FastAPI()
    parent.mount("/first", app)
    parent.mount("/second", app)
    client: Final = TestClient(parent)
    path: Final = "/first/_next/dashboard.js"

    response: Final = client.get(path)
    assert response.status_code == 200
    assert response.text == 'const prefix = "/first";'
    assert "etag" in response.headers
    etag: Final = response.headers["etag"]
    last_modified: Final = response.headers["last-modified"]
    head: Final = client.head(path)
    assert head.content == b""
    assert head.headers["etag"] == etag
    assert head.headers["content-length"] == str(len(response.content))

    other: Final = client.get(
        "/second/_next/dashboard.js",
        headers={"If-None-Match": etag, "If-Modified-Since": last_modified},
    )
    assert other.status_code == 200
    assert other.text == 'const prefix = "/second";'
    assert other.headers["etag"] != etag

    revalidated: Final = client.get(path, headers={"If-None-Match": etag})
    assert revalidated.status_code == 304
    assert revalidated.content == b""
    assert revalidated.headers["etag"] == etag
    assert client.head(path, headers={"If-Modified-Since": last_modified}).status_code == 200

    script.write_text('const PREFIX = "/litellm-asset-prefix";', encoding="utf-8")
    utime(script, (timestamp + 1, timestamp + 1))
    updated: Final = client.get(path, headers={"If-None-Match": etag, "If-Modified-Since": last_modified})
    assert updated.status_code == 200
    assert updated.text == 'const PREFIX = "/first";'
    assert updated.headers["etag"] != etag


def test_control_plane_reuses_rewritten_bytes_until_the_asset_changes(
    control_plane_export: Path,
) -> None:
    script: Final = control_plane_export / "_next" / "dashboard.js"
    script.write_text('const prefix = "/litellm-asset-prefix";')
    reads: Final[list[str]] = []  # mutable-ok: record real reads on the injected I/O boundary

    async def read_bytes(path: AsyncPath) -> bytes:
        reads.append(str(path))
        return await path.read_bytes()

    app: Final = FastAPI(root_path="/control")
    app.mount("/_next", ui_static._MountedUIFiles("/_next", str(script.parent), read_bytes=read_bytes))  # pyright: ignore[reportPrivateUsage]  # Exercise the production mount with an observed reader.
    client: Final = TestClient(app)
    url: Final = "/control/_next/dashboard.js"
    first: Final = client.get(url)
    assert first.text == 'const prefix = "/control";'
    cached: Final = client.get(url, headers={"Range": "bytes=16-23", "If-Range": first.headers["etag"]})
    assert (cached.status_code, cached.content, reads) == (206, b"/control", [str(script)])
    script.write_text('const updatedPrefix = "/litellm-asset-prefix";')
    assert client.get(url).text == 'const updatedPrefix = "/control";'
    assert reads == [str(script), str(script)]


def test_control_plane_rebases_an_export_already_rewritten_by_a_legacy_proxy(
    control_plane_export: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp_path: Final = control_plane_export
    monkeypatch.setenv("SERVER_ROOT_PATH", "/control")
    html: Final = '<script src="/gateway/_next/dashboard.js"></script>'
    script: Final = 'fetch("/gateway/.well-known/litellm-ui-config");'
    (tmp_path / "index.html").write_text(html, encoding="utf-8")
    assets: Final = tmp_path / "_next"
    (assets / "dashboard.js").write_text(script, encoding="utf-8")
    client: Final = _client()
    assert client.get("/control/ui/").text == '<script src="/control/_next/dashboard.js"></script>'
    assert client.get("/control/_next/dashboard.js").text == 'fetch("/control/.well-known/litellm-ui-config");'
    assert (tmp_path / "index.html").read_text(encoding="utf-8") == html
    assert (assets / "dashboard.js").read_text(encoding="utf-8") == script


@pytest.mark.parametrize("root", ("", "/control"))
@pytest.mark.parametrize("range_header", ("bytes=0-15", "bytes=999999-"))
def test_mounted_ui_ignores_range_for_not_found_page(
    control_plane_export: Path, monkeypatch: pytest.MonkeyPatch, root: str, range_header: str
) -> None:
    monkeypatch.setenv("SERVER_ROOT_PATH", root)
    (control_plane_export / ".litellm_ui_ready").touch()
    (control_plane_export / "404.html").write_text(
        '<script src="/litellm-asset-prefix/_next/dashboard.js"></script>', encoding="utf-8"
    )
    client: Final = _client()
    response: Final = client.get(f"{root}/ui/missing/", headers={"Range": range_header})
    assert response.status_code == 404, response.text
    assert response.text == f'<script src="{root or "/litellm-asset-prefix"}/_next/dashboard.js"></script>'
    assert "content-range" not in response.headers


@pytest.mark.parametrize("root", ("", "/gateway"))
@pytest.mark.parametrize(("range_header", "status"), (("bytes=0-15", 206), ("bytes=999999-", 416)))
def test_proxy_ui_preserves_ranges_for_not_found_page(
    control_plane_export: Path, root: str, range_header: str, status: int
) -> None:
    (control_plane_export / ".litellm_ui_ready").touch()
    fallback: Final = '<script src="/litellm-asset-prefix/_next/dashboard.js"></script>'
    (control_plane_export / "404.html").write_text(fallback, encoding="utf-8")
    app: Final = FastAPI(root_path=root)
    mount_admin_ui(app)
    response: Final = TestClient(app).get(f"{root}/ui/missing/", headers={"Range": range_header})
    expected: Final = fallback.replace("/litellm-asset-prefix", root) if root else fallback
    assert response.status_code == status, response.text
    if status == 206:
        assert response.headers["content-range"] == f"bytes 0-15/{len(expected)}"
        assert response.text == expected[:16]
    else:
        assert response.headers["content-range"] == f"bytes */{len(expected)}"


def test_mounted_ui_ranges_slice_the_rewritten_asset(
    control_plane_export: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp_path: Final = control_plane_export
    monkeypatch.setenv("SERVER_ROOT_PATH", "/control")
    (tmp_path / "index.html").write_text("Dashboard", encoding="utf-8")
    assets: Final = tmp_path / "_next"
    (assets / "dashboard.js").write_text('const prefix = "/litellm-asset-prefix";', encoding="utf-8")
    client: Final = _client()
    path: Final = "/control/_next/dashboard.js"
    full: Final = client.get(path)
    monkeypatch.setattr(tempfile, "tempdir", str(assets / "nonexistent"))
    partial: Final = client.get(path, headers={"Range": "bytes=16-23", "If-Range": full.headers["etag"]})
    assert partial.status_code == 206, partial.text
    assert partial.content == b"/control"
    assert partial.headers["content-range"] == f"bytes 16-23/{len(full.content)}"
    assert partial.headers["etag"] == full.headers["etag"]
    unsatisfiable: Final = client.get(path, headers={"Range": "bytes=100-"})
    assert unsatisfiable.status_code == 416
    assert unsatisfiable.headers["content-range"] == f"bytes */{len(full.content)}"
    assert client.get(path, headers={"Range": "bytes=invalid"}).status_code == 400
    full_after_mismatch: Final = client.get(path, headers={"Range": "bytes=16-23", "If-Range": '"different"'})
    assert (full_after_mismatch.status_code, full_after_mismatch.content) == (200, full.content)
    head: Final = client.head(path, headers={"Range": "bytes=16-23"})
    assert (head.status_code, head.headers["content-length"], head.content) == (206, "8", b"")
    multi: Final = client.get(path, headers={"Range": "bytes=0-4,16-23"})
    assert multi.status_code == 206
    boundary: Final = multi.headers["content-type"].split("boundary=")[1]
    assert (
        multi.content
        == (
            f"--{boundary}\r\nContent-Type: {full.headers['content-type']}\r\n"
            f"Content-Range: bytes 0-4/{len(full.content)}\r\n\r\n"
            f"const\r\n--{boundary}\r\nContent-Type: {full.headers['content-type']}\r\n"
            f"Content-Range: bytes 16-23/{len(full.content)}\r\n\r\n"
            f"/control\r\n--{boundary}--"
        ).encode()
    )


def test_control_plane_root_matching_api_prefix_preserves_existing_api_routes(
    control_plane_export: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SERVER_ROOT_PATH", "/api/v1")
    client: Final = _client()
    assert client.get("/api/v1/openapi.json").status_code == 200
    assert client.get("/api/v1/dataplanes").status_code == 401
    assert client.get("/api/v1/.well-known/litellm-ui-config").json()["server_root_path"] == "/api/v1"
    assert client.get("/.well-known/litellm-ui-config").json()["server_root_path"] == "/api/v1"


@pytest.mark.parametrize(
    ("root", "api_prefix", "marked"),
    (
        ("/edge", "/edge/scalar", False),
        ("/edge", "/edge/swagger", False),
        ("/edge", "/edge/ui", True),
        ("", "/ui", True),
    ),
)
def test_existing_api_routes_take_precedence_over_ui_and_reference_assets(
    control_plane_export: Path, monkeypatch: pytest.MonkeyPatch, root: str, api_prefix: str, marked: bool
) -> None:
    monkeypatch.setenv("SERVER_ROOT_PATH", root)
    if not marked:
        (control_plane_export / "litellm-control-plane-ui.txt").unlink()
    client: Final = _client(_settings(api_prefix=api_prefix))
    for suffix, status in (
        ("/openapi.json", 200),
        ("/docs", 200),
        ("/swagger", 200),
        ("/auth/me", 401),
        ("/dataplanes", 401),
    ):
        response: Final = client.get(f"{api_prefix}{suffix}")
        assert response.status_code == status, response.text
        assert "x-frame-options" not in response.headers
        assert "content-security-policy" not in response.headers
    if marked:
        assert client.get(f"{root}/ui/").headers["x-frame-options"] == "DENY"


@pytest.mark.parametrize(("root", "api_prefix"), (("/scalar", "/reference.js"), ("/swagger", "/swagger-ui-bundle.js")))
@pytest.mark.parametrize(("method", "status"), (("GET", 200), ("HEAD", 200), ("TRACE", 405)))
@pytest.mark.parametrize("slash", ("", "/"))
def test_existing_reference_mount_wins_over_bare_api_prefix(
    monkeypatch: pytest.MonkeyPatch, root: str, api_prefix: str, method: str, status: int, slash: str
) -> None:
    baseline: Final = _client(_settings(api_prefix=api_prefix))
    monkeypatch.setenv("SERVER_ROOT_PATH", root)
    mounted: Final = _client(_settings(api_prefix=api_prefix))
    expected: Final = baseline.request(method, root + api_prefix + slash, follow_redirects=False)
    response: Final = mounted.request(method, root + api_prefix + slash, follow_redirects=False)
    assert expected.status_code == status
    assert response.status_code == status, response.text
    assert response.content == expected.content
    assert response.headers.get("allow") == expected.headers.get("allow")
    assert response.headers.get("content-type") == expected.headers.get("content-type")


@pytest.mark.parametrize("root", ("/scalar", "/swagger", "/scalar/tools", "/swagger/tools"))
def test_control_plane_ui_behind_existing_reference_mount(
    control_plane_export: Path, monkeypatch: pytest.MonkeyPatch, root: str
) -> None:
    (control_plane_export / "_next" / "dashboard.js").write_text("export {};")
    monkeypatch.setenv("SERVER_ROOT_PATH", root)
    client: Final = _client()

    response: Final = client.get(root + "/ui/")
    assert response.status_code == 200, response.text
    assert client.get(root + "/_next/dashboard.js").status_code == 200
    for alias in ("/.well-known/litellm-ui-config", "/litellm/.well-known/litellm-ui-config"):
        discovery = client.get(root + alias)
        assert discovery.status_code == 200, discovery.text
        assert discovery.json()["server_root_path"] == root
        slash = client.get(root + alias + "/", follow_redirects=False)
        assert (slash.status_code, slash.headers.get("location")) == (404, None)


@pytest.mark.parametrize("root", ("", "/ui", "/scalar", "/swagger", "/api/v1", "/x"))
def test_control_plane_ui_preserves_wrong_method_routing(
    control_plane_export: Path, monkeypatch: pytest.MonkeyPatch, root: str
) -> None:
    monkeypatch.setenv("SERVER_ROOT_PATH", root)
    mounted: Final = _client()
    (control_plane_export / "litellm-control-plane-ui.txt").unlink()
    baseline: Final = _client()
    for path in (
        "/ui",
        "/ui/login",
        "/_next",
        "/_next/dashboard.js",
        "/litellm-asset-prefix/_next",
        "/litellm-asset-prefix/_next/dashboard.js",
        "/.well-known/litellm-ui-config",
        "/litellm/.well-known/litellm-ui-config",
    ):
        for prefix in {"", root}:
            for slash in ("", "/"):
                for method in ("POST", "TRACE"):
                    url = prefix + path + slash
                    expected = baseline.request(method, url, follow_redirects=False)
                    response = mounted.request(method, url, follow_redirects=False)
                    assert (response.status_code, response.headers, response.content) == (
                        expected.status_code,
                        expected.headers,
                        expected.content,
                    ), (method, url)


@pytest.mark.parametrize("root", ("/scalar", "/swagger", "/scalar/tools", "/swagger/tools"))
def test_control_plane_preserves_non_ui_requests_under_reference_roots(
    control_plane_export: Path, monkeypatch: pytest.MonkeyPatch, root: str
) -> None:
    monkeypatch.setenv("SERVER_ROOT_PATH", root)
    marked: Final = _client()
    (control_plane_export / "litellm-control-plane-ui.txt").unlink()
    baseline: Final = _client()
    for path in (
        "/api/v1/docs",
        "/api/v1/openapi.json",
        "/api/v1/swagger",
        "/api/v1/dataplanes",
        "/healthz",
        "/readyz",
        "/scalar/reference.js",
        "/swagger/swagger-ui-bundle.js",
    ):
        for method in ("GET", "HEAD", "POST", "TRACE"):
            for slash in ("", "/"):
                url = root + path + slash
                expected = baseline.request(method, url, follow_redirects=False)
                response = marked.request(method, url, follow_redirects=False)
                assert (response.status_code, response.headers, response.content) == (
                    expected.status_code,
                    expected.headers,
                    expected.content,
                ), (method, url)


@pytest.mark.parametrize("alias", ("/.well-known/litellm-ui-config", "/litellm/.well-known/litellm-ui-config"))
@pytest.mark.parametrize("slash", ("", "/"))
def test_control_plane_discovery_head_keeps_native_headers_under_ui_root(
    control_plane_export: Path, monkeypatch: pytest.MonkeyPatch, alias: str, slash: str
) -> None:
    monkeypatch.setenv("SERVER_ROOT_PATH", "/ui")
    (control_plane_export / "404.html").write_text("<h1>Static not found</h1>")
    marker: Final = control_plane_export / "litellm-control-plane-ui.txt"
    marker.unlink()
    baseline: Final = _client()
    marker.write_text("control_plane_api\n")
    client: Final = _client()
    path: Final = f"/ui{alias}{slash}"
    expected: Final = baseline.head(path, follow_redirects=False)
    response: Final = client.head(path, follow_redirects=False)
    assert (response.status_code, response.content, response.headers) == (404, b"", expected.headers)


@pytest.mark.parametrize("alias", ("/.well-known/litellm-ui-config", "/litellm/.well-known/litellm-ui-config"))
@pytest.mark.parametrize("incoming_root", ("", "/gateway"))
def test_control_plane_discovery_slash_does_not_redirect(
    control_plane_export: Path, monkeypatch: pytest.MonkeyPatch, alias: str, incoming_root: str
) -> None:
    monkeypatch.setenv("SERVER_ROOT_PATH", "/gateway")
    client: Final = _client()
    assert client.get(incoming_root + alias).json()["server_root_path"] == "/gateway"
    response: Final = client.get(incoming_root + alias + "/", follow_redirects=False)
    assert response.status_code == 404, response.text
    assert "location" not in response.headers


def test_control_plane_existing_routes_keep_their_headers() -> None:
    client: Final = _client()
    for path in ("/readyz", "/api/v1/swagger", "/api/v1/openapi.json", "/api/v1/dataplanes"):
        response: Final = client.get(path)
        assert response.status_code in (200, 401), response.text
        assert "x-frame-options" not in response.headers
        assert "content-security-policy" not in response.headers
        assert "x-content-type-options" not in response.headers


@pytest.mark.parametrize(
    ("root", "prefix"),
    (("", "/ui"), ("", "/_next"), ("/gateway", "/gateway/scalar"), ("/gateway", "/gateway/swagger")),
)
def test_existing_api_slash_redirect_wins_over_static_routes(
    control_plane_export: Path, monkeypatch: pytest.MonkeyPatch, root: str, prefix: str
) -> None:
    monkeypatch.setenv("SERVER_ROOT_PATH", root)
    client: Final = _client(_settings(api_prefix=prefix))
    response: Final = client.get(f"{prefix}/dataplanes/?limit=2", follow_redirects=False)
    assert response.status_code == 307, response.text
    assert response.headers["location"] == f"http://testserver{prefix}/dataplanes?limit=2"
    assert "x-frame-options" not in response.headers


@pytest.mark.parametrize("root", ("", "/gateway"))
@pytest.mark.parametrize("prefix", ("/ui", "/ui/v1"))
def test_unknown_api_paths_under_ui_keep_problem_json(
    control_plane_export: Path, monkeypatch: pytest.MonkeyPatch, root: str, prefix: str
) -> None:
    monkeypatch.setenv("SERVER_ROOT_PATH", root)
    (control_plane_export / "404.html").write_text("custom UI not found")
    (control_plane_export / "keys.html").write_text("keys page")
    (control_plane_export / "logo.svg").write_text("<svg/>")
    (control_plane_export / prefix.removeprefix("/ui").lstrip("/") / "empty").mkdir(parents=True)
    marked: Final = _client(_settings(api_prefix=prefix))
    (control_plane_export / "litellm-control-plane-ui.txt").unlink()
    native: Final = _client(_settings(api_prefix=prefix))

    for incoming_root in {"", root}:
        for method in ("GET", "HEAD", "POST"):
            for suffix in ("/unknown", "/unknown/", "/empty", "/empty/"):
                path: Final = f"{incoming_root}{prefix}{suffix}"
                expected: Final = native.request(method, path, follow_redirects=False)
                response: Final = marked.request(method, path, follow_redirects=False)
                assert expected.status_code == response.status_code == 404
                assert response.headers == expected.headers
                assert response.content == expected.content
        assert marked.get(f"{incoming_root}/ui/keys/", follow_redirects=False).text == "keys page"
        assert marked.get(f"{incoming_root}/ui/keys", follow_redirects=False).status_code == 307
        assert marked.get(f"{incoming_root}/ui/logo.svg").text == "<svg/>"
        if prefix != "/ui":
            outside: Final = marked.get(f"{incoming_root}/ui/unknown")
            assert outside.status_code == 404
            assert outside.text == "custom UI not found"


@pytest.mark.parametrize("suffix", ("dataplanes", "docs", "swagger"))
def test_existing_api_method_mismatch_keeps_allow_under_ui(control_plane_export: Path, suffix: str) -> None:
    response: Final = _client(_settings(api_prefix="/ui")).request("TRACE", f"/ui/{suffix}")
    assert response.status_code == 405, response.text
    assert set(response.headers["allow"].split(", ")) == ({"GET"} if suffix == "dataplanes" else {"GET", "HEAD"})
    assert "x-frame-options" not in response.headers


@pytest.mark.parametrize("prefix", ("/ui", "/_next", "/litellm-asset-prefix/_next"))
def test_control_plane_rebases_login_under_ui_namespace(
    control_plane_export: Path, monkeypatch: pytest.MonkeyPatch, prefix: str
) -> None:
    monkeypatch.setenv("SERVER_ROOT_PATH", "/gateway")
    client: Final = _client(_settings(api_prefix=prefix))
    response: Final = client.post(f"/gateway{prefix}/auth/login", json={"username": "admin", "password": "pw"})
    assert response.status_code == 200, response.text


@pytest.mark.parametrize(
    ("root_path", "api_prefix"),
    (("", "/api/v1"), ("/gateway", "/fleet/v1"), ("", "/scalar"), ("", "/swagger")),
)
def test_control_plane_viewers_use_local_assets_and_their_own_schema(root_path: str, api_prefix: str) -> None:
    app: Final = create_app(build_container(_settings(api_prefix=api_prefix)), Licensed())
    client: Final = TestClient(app, root_path=root_path)
    api_url: Final = f"{root_path}{api_prefix}"
    schema_url: Final = f"{api_url}/openapi.json"
    scalar_bundle: Final = f"{root_path}/scalar/scalar-1.81.0.js"
    swagger_bundle: Final = f"{root_path}/swagger/swagger-ui-bundle.js"

    scalar: Final = client.get(f"{api_url}/docs")
    assert scalar.status_code == 200
    assert f'src="{scalar_bundle}"' in scalar.text
    assert f'src="{root_path}/scalar/reference.js"' in scalar.text
    assert f'data-openapi-url="{schema_url}"' in scalar.text
    assert f'data-server-url="{root_path or "/"}"' in scalar.text
    assert client.get(scalar_bundle).status_code == 200
    assert client.get(f"{root_path}/scalar/reference.js").status_code == 200

    swagger: Final = client.get(f"{api_url}/swagger")
    assert swagger.status_code == 200
    assert f'src="{swagger_bundle}"' in swagger.text
    assert f"url: '{schema_url}'" in swagger.text
    assert "/lazy/warm/" not in swagger.text
    assert client.get(swagger_bundle).status_code == 200
    assert client.get(f"{root_path}/docs/oauth2-redirect").status_code == 200

    schema: Final = client.get(schema_url)
    assert schema.status_code == 200
    operation: Final = schema.json()["paths"][f"{api_prefix}/auth/me"]["get"]
    assert operation["security"] == [{"ControlPlaneBearer": []}]
    assert client.get(f"{api_url}/auth/me").status_code == 401
    assert client.get(f"{root_path}/redoc").status_code == 404


def test_unknown_path_returns_an_rfc9457_not_found_body() -> None:
    response: Final = _client().get("/api/v1/not-a-route")
    assert response.status_code == 404
    assert response.headers["content-type"] == "application/problem+json"
    assert response.json() == {
        "type": "urn:litellm:error:not-found",
        "title": "Not Found",
        "status": 404,
        "detail": "Not Found",
    }


def test_wrong_method_returns_an_rfc9457_error_and_preserves_allow() -> None:
    response: Final = _client().post("/api/v1/auth/me")
    assert response.status_code == 405
    assert response.headers["content-type"] == "application/problem+json"
    assert "GET" in response.headers["allow"]
    assert response.json() == {
        "type": "urn:litellm:error:method-not-allowed",
        "title": "Method Not Allowed",
        "status": 405,
        "detail": "Method Not Allowed",
    }


def test_jwks_lookup_errors_make_auth_me_return_401_instead_of_500(caplog: pytest.LogCaptureFixture) -> None:
    settings: Final = _settings(oidc_issuer="https://idp.example.test", oidc_audience="control-plane")
    container: Final = build_container(settings)

    class FailingJwksClient:
        def get_signing_key_from_jwt(self, _token: str) -> str:
            raise OSError("JWKS server is unavailable\nforged-auth-log-entry")

    lookup: Final = PyJwkClientLookup(
        None,
        "https://idp.example.test",
        fetch=lambda _url: {"jwks_uri": "https://idp.example.test/keys"},
        client_factory=lambda _url: FailingJwksClient(),
    )
    verifier: Final = build_token_verifier(settings, container.policy, keys=lookup)
    app: Final = create_app(container, Licensed())
    app.dependency_overrides[get_token_verifier] = lambda: verifier
    token: Final = jwt.encode({"iss": "https://idp.example.test", "sub": "alice"}, "secret", algorithm="HS256")
    with caplog.at_level("DEBUG", logger="LiteLLM Proxy"):
        response: Final = TestClient(app, raise_server_exceptions=False).get("/api/v1/auth/me", headers=_bearer(token))
    assert response.status_code == 401
    assert response.json()["type"] == "urn:litellm:error:unauthorized"
    assert "forged-auth-log-entry" not in caplog.text


def test_missing_bearer_is_401_error_json_with_a_challenge() -> None:
    response: Final = _client().get("/api/v1/auth/me")
    assert response.status_code == 401
    assert response.headers["content-type"] == "application/problem+json"
    assert response.headers["www-authenticate"].startswith("Bearer ")
    assert response.json()["type"] == "urn:litellm:error:unauthorized"


def test_garbage_bearer_is_401() -> None:
    response: Final = _client().get("/api/v1/auth/me", headers=_bearer("nope"))
    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid bearer credentials."


def test_missing_and_non_bearer_credentials_are_audited_as_authentication_failures() -> None:
    client: Final = _client()
    assert client.get("/api/v1/auth/me").status_code == 401
    assert client.get("/api/v1/auth/me", headers={"Authorization": "Basic dTpw"}).status_code == 401
    records: Final = client.get("/api/v1/audit/ocsf", headers=_bearer(MASTER_KEY)).json()["items"]
    assert [(record["class_uid"], record["actor"]["user"]["uid"], record["status_detail"]) for record in records] == [
        (3002, "anonymous", "missing bearer"),
        (3002, "anonymous", "missing bearer"),
    ]


def test_master_key_is_a_fleet_wide_cp_admin() -> None:
    body: Final = _client().get("/api/v1/auth/me", headers=_bearer(MASTER_KEY)).json()
    assert body["roles"] == ["admin"]
    assert body["dataplanes"] is None
    assert body["token_kind"] == "master_key"
    assert "dataplanes:write" in body["scopes"]


def test_login_mints_a_session_that_me_accepts() -> None:
    client: Final = _client()
    login: Final = client.post("/api/v1/auth/login", json={"username": "admin", "password": "pw"})
    assert login.status_code == 200, login.text
    assert (login.headers["cache-control"], login.headers["pragma"]) == ("no-store", "no-cache")
    token: Final = login.json()
    assert token["token_type"] == "bearer" and token["expires_in"] == _settings().session_ttl_seconds
    me: Final = client.get("/api/v1/auth/me", headers=_bearer(token["access_token"])).json()
    assert (me["subject"], me["roles"], me["token_kind"]) == ("admin", ["admin"], "session")


def test_login_throttle_is_client_scoped_and_includes_retry_after() -> None:
    settings: Final = _settings()
    container: Final = build_container(settings)
    clock: Final = iter(repeat(1000.0))
    password: Final = settings.ui_password
    assert password is not None
    login_service: Final = LoginService(
        sessions=SessionTokenCodec(
            MASTER_KEY,
            settings.session_issuer,
            timedelta(seconds=settings.session_ttl_seconds),
            container.policy,
        ),
        policy=container.policy,
        ttl_seconds=settings.session_ttl_seconds,
        admin_username=settings.ui_username,
        admin_password=password.get_secret_value(),
        throttle=LoginThrottle(lambda: next(clock)),
    )
    app: Final = create_app(container, Licensed())
    app.dependency_overrides[get_login_service] = lambda: login_service
    with (
        TestClient(app, client=("198.51.100.1", 50000)) as client_a,
        TestClient(app, client=("198.51.100.2", 50000)) as client_b,
    ):
        failures: Final = tuple(
            client_a.post("/api/v1/auth/login", json={"username": "admin", "password": "wrong"})
            for _ in range(LOCKOUT_FAILURES)
        )
        assert tuple(response.status_code for response in failures) == (401,) * LOCKOUT_FAILURES
        locked: Final = client_a.post("/api/v1/auth/login", json={"username": "admin", "password": "pw"})
        success: Final = client_b.post("/api/v1/auth/login", json={"username": "admin", "password": "pw"})

    assert locked.status_code == 429
    assert locked.headers["retry-after"] == "300"
    assert success.status_code == 200, success.text


@pytest.mark.parametrize("body", [{"username": "admin", "password": "wrong"}, {"username": "root", "password": "pw"}])
def test_wrong_credentials_are_401(body: dict[str, str]) -> None:
    response: Final = _client().post("/api/v1/auth/login", json=body)
    assert response.status_code == 401
    assert response.json()["type"] == "urn:litellm:error:unauthorized"


@pytest.mark.parametrize(
    "body",
    [
        {"username": "ádmin", "password": "pw"},
        {"username": "admin", "password": "päss"},
    ],
)
def test_non_ascii_login_credentials_are_401(body: dict[str, str]) -> None:
    response: Final = _client().post("/api/v1/auth/login", json=body)
    assert response.status_code == 401
    assert response.json()["type"] == "urn:litellm:error:unauthorized"


def test_non_ascii_bearer_is_401() -> None:
    response: Final = _client().get("/api/v1/auth/me", headers={"Authorization": b"Bearer caf\xe9"})
    assert response.status_code == 401


def test_login_is_disabled_when_no_admin_user_is_configured() -> None:
    settings: Final = ControlPlaneSettings.model_validate({"LITELLM_MASTER_KEY": MASTER_KEY})
    response: Final = _client(settings).post("/api/v1/auth/login", json={"username": "", "password": ""})
    assert response.status_code == 422
    assert _client(settings).post("/api/v1/auth/login", json={"username": "a", "password": "b"}).status_code == 401


def test_invalid_login_body_is_422_error_json() -> None:
    response: Final = _client().post("/api/v1/auth/login", json={"username": "admin"})
    assert response.status_code == 422
    assert response.json()["type"] == "urn:litellm:error:invalid-request-body"


def test_oversized_control_plane_request_is_rejected_before_json_parsing() -> None:
    response: Final = _client().post(
        "/api/v1/auth/login",
        content=b'{"username":"admin","password":"' + b"x" * (1100 * 1024) + b'"}',
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 413
    assert response.headers["content-type"] == "application/problem+json"
    assert response.json()["type"] == "urn:litellm:error:request-too-large"


def test_session_scopes_are_reported_and_clamped_to_the_role() -> None:
    settings: Final = _settings()
    container: Final = build_container(settings)
    codec: Final = SessionTokenCodec(MASTER_KEY, settings.session_issuer, timedelta(hours=1), container.policy)
    viewer: Final = build_principal(
        container.policy, "v", None, frozenset({VIEWER_ROLE}), None, frozenset({"eu"}), "session"
    )
    body: Final = _client(settings).get("/api/v1/auth/me", headers=_bearer(codec.mint(viewer))).json()
    assert body["dataplanes"] == ["eu"]
    assert "proxy:write" not in body["scopes"] and "usage:read" in body["scopes"]


def test_master_key_setting_is_a_secret() -> None:
    assert isinstance(_settings().master_key, SecretStr)
    assert MASTER_KEY not in repr(_settings())


def test_custom_roles_from_settings_are_honoured_on_me() -> None:
    settings: Final = _settings(roles={"finops": {"scopes": ["usage:read"], "inherits": ["usage_viewer"]}})
    container: Final = build_container(settings)
    codec: Final = SessionTokenCodec(MASTER_KEY, settings.session_issuer, timedelta(hours=1), container.policy)
    finops: Final = build_principal(container.policy, "f", None, frozenset({"finops"}), None, frozenset(), "session")
    client: Final = TestClient(create_app(container, Licensed()))
    body: Final = client.get("/api/v1/auth/me", headers=_bearer(codec.mint(finops))).json()
    assert (body["roles"], body["scopes"]) == (["finops"], ["usage:read"])


def test_a_role_granting_an_unknown_scope_fails_startup() -> None:
    with pytest.raises(InvalidRolePolicy, match="unknown scope 'nope'"):
        build_container(_settings(roles={"x": {"scopes": ["nope"]}}))


def test_a_role_inheriting_an_unknown_role_fails_startup() -> None:
    with pytest.raises(InvalidRolePolicy, match="inherits unknown role 'ghost'"):
        build_container(_settings(roles={"x": {"inherits": ["ghost"]}}))


def test_tracing_shuts_down_even_when_an_audit_sink_fails_to_close() -> None:
    counter: Final = ShutdownCounter()
    provider: Final = TracerProvider()
    provider.add_span_processor(counter)
    container: Final = build_container(_settings(), tracer_provider=provider, audit_sinks=(BrokenCloseSink(),))
    with TestClient(create_app(container, Licensed())):
        pass
    assert counter.shutdowns == 1
