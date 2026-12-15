"""Pin tests for proxy_server.py misc routes (PR3).

Routes covered:
- GET /
- GET /routes
- GET /adaptive_router/state
- GET /get_logo_url
- GET /get_image
- GET /get_favicon
"""

from __future__ import annotations

from pathlib import Path
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest

from litellm.proxy import proxy_server

from .conftest import normalize


# ---------------------------------------------------------------------------
# GET /
# ---------------------------------------------------------------------------


def test_home_returns_200_with_body(client, auth_as):
    """GET / serves either the home string or the Swagger UI fallback —
    both return 200 with a non-empty body. This pins the contract: root
    always answers and never errors."""
    with auth_as():
        response = client.get("/")
    shape = {
        "status": response.status_code,
        "has_body": len(response.content) > 0,
        "has_content_type": bool(response.headers.get("content-type")),
    }
    assert shape == {"status": 200, "has_body": True, "has_content_type": True}


def test_home_invalid_method_405(client):
    """GET / handler is GET-only; DELETE returns 405 (error path)."""
    response = client.delete("/")
    assert response.status_code == 405
    assert len(response.content) > 0 and response.headers.get("content-type")


# ---------------------------------------------------------------------------
# GET /routes
# ---------------------------------------------------------------------------


def test_get_routes_returns_routes_list(client, auth_as):
    with auth_as():
        response = client.get("/routes")
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body, dict)
    assert "routes" in body
    assert isinstance(body["routes"], list)
    assert len(body["routes"]) > 0
    sample = body["routes"][0]
    shape = {
        "has_path": "path" in sample,
        "has_methods": "methods" in sample,
        "has_endpoint": "endpoint" in sample,
    }
    assert shape == {
        "has_path": True,
        "has_methods": True,
        "has_endpoint": True,
    }


def test_get_routes_invalid_method_405(client):
    """POST against the GET-only /routes endpoint is rejected (error path)."""
    response = client.post("/routes")
    assert response.status_code == 405
    body = response.json() if response.headers.get("content-type", "").startswith(
        "application/json"
    ) else {}
    assert isinstance(body, dict)


# ---------------------------------------------------------------------------
# GET /adaptive_router/state
# ---------------------------------------------------------------------------


def test_adaptive_router_state_returns_snapshots(client, auth_as, monkeypatch):
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    fake_router = MagicMock()
    snap = {"router_name": "ar-1", "queue_depth": 0, "posteriors": []}
    bandit = MagicMock()
    bandit.get_state_snapshot = AsyncMock(return_value=snap)
    from litellm.types.router import TaggedPreRoutingStrategy

    fake_router.registry.return_value.plugins.return_value = {
        "ar-1": [TaggedPreRoutingStrategy(tags=(), strategy=bandit)]
    }
    monkeypatch.setattr(ps, "llm_router", fake_router)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.get("/adaptive_router/state")
    assert response.status_code == 200
    assert normalize(response.json()) == {
        "routers": [
            {"router_name": "ar-1", "queue_depth": 0, "posteriors": []},
        ]
    }


def test_adaptive_router_state_not_admin_forbidden(client, auth_as):
    from litellm.proxy._types import LitellmUserRoles

    with auth_as(LitellmUserRoles.INTERNAL_USER):
        response = client.get("/adaptive_router/state")
    assert response.status_code == 403
    assert "error" in response.json().get("detail", {})


def test_adaptive_router_state_not_configured_404(client, auth_as, monkeypatch):
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    fake_router = MagicMock()
    fake_router.registry.return_value.plugins.return_value = {}
    monkeypatch.setattr(ps, "llm_router", fake_router)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.get("/adaptive_router/state")
    assert response.status_code == 404
    assert "adaptive_router" in response.json().get("detail", {}).get("error", "")


# ---------------------------------------------------------------------------
# GET /get_logo_url
# ---------------------------------------------------------------------------


def test_get_logo_url_returns_http_url_when_set(client, monkeypatch):
    monkeypatch.setenv("UI_LOGO_PATH", "https://example.invalid/logo.png")
    response = client.get("/get_logo_url")
    assert response.status_code == 200
    assert normalize(response.json()) == {"logo_url": "https://example.invalid/logo.png"}


def test_get_logo_url_blank_when_local_path(client, monkeypatch):
    """Local filesystem paths must NOT be disclosed via this endpoint."""
    monkeypatch.setenv("UI_LOGO_PATH", "/var/lib/litellm/internal-secret-logo.png")
    response = client.get("/get_logo_url")
    assert response.status_code == 200
    assert normalize(response.json()) == {"logo_url": ""}


def test_get_logo_url_blank_when_unset(client, monkeypatch):
    monkeypatch.delenv("UI_LOGO_PATH", raising=False)
    response = client.get("/get_logo_url")
    assert response.status_code == 200
    assert normalize(response.json()) == {"logo_url": ""}


def test_get_logo_url_invalid_scheme_blank(client, monkeypatch):
    """file:// and other non-HTTP schemes are not disclosed (error/edge path)."""
    monkeypatch.setenv("UI_LOGO_PATH", "file:///etc/passwd")
    response = client.get("/get_logo_url")
    assert response.status_code == 200
    assert normalize(response.json()) == {"logo_url": ""}


# ---------------------------------------------------------------------------
# GET /get_image
# ---------------------------------------------------------------------------


def test_get_image_returns_default_logo(client, monkeypatch):
    monkeypatch.delenv("UI_LOGO_PATH", raising=False)
    response = client.get("/get_image")
    assert response.status_code == 200
    media_type = response.headers.get("content-type", "").split(";")[0]
    shape = {
        "status": response.status_code,
        "media_type_image": media_type.startswith("image/"),
        "has_body": len(response.content) > 0,
    }
    assert shape == {"status": 200, "media_type_image": True, "has_body": True}


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PNG_IHDR_COLOUR_TYPE_OFFSET = 25
PNG_COLOUR_TYPE_RGBA = 6


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"theme": "dark"},
        {"variant": "monogram"},
        {"theme": "dark", "variant": "monogram"},
    ],
)
def test_get_image_bundled_logos_have_an_alpha_channel(client, monkeypatch, params):
    monkeypatch.delenv("UI_LOGO_PATH", raising=False)
    monkeypatch.delenv("UI_LOGO_PATH_DARK", raising=False)
    response = client.get("/get_image", params=params)
    body = response.content
    shape = {
        "status": response.status_code,
        "media_type": response.headers.get("content-type", "").split(";")[0],
        "is_png": body[:8] == PNG_SIGNATURE,
        "colour_type": body[PNG_IHDR_COLOUR_TYPE_OFFSET],
    }
    assert shape == {
        "status": 200,
        "media_type": "image/png",
        "is_png": True,
        "colour_type": PNG_COLOUR_TYPE_RGBA,
    }


@pytest.mark.parametrize(
    ("params", "bundled_file"),
    [
        ({}, "logo.png"),
        ({"theme": "light"}, "logo.png"),
        ({"theme": "dark"}, "logo_dark.png"),
        ({"variant": "monogram"}, "logo_monogram.png"),
        ({"theme": "dark", "variant": "monogram"}, "logo_monogram_dark.png"),
    ],
)
def test_get_image_serves_the_bundled_logo_for_each_theme_and_variant(client, monkeypatch, params, bundled_file):
    monkeypatch.delenv("UI_LOGO_PATH", raising=False)
    monkeypatch.delenv("UI_LOGO_PATH_DARK", raising=False)
    from litellm.proxy import proxy_server

    expected = (Path(proxy_server.__file__).parent / bundled_file).read_bytes()
    response = client.get("/get_image", params=params)
    assert (response.status_code, response.content) == (200, expected)


def test_get_image_monogram_variant_keeps_serving_a_custom_ui_logo(client, monkeypatch, tmp_path):
    custom_logo = tmp_path / "custom.png"
    custom_logo.write_bytes(PNG_SIGNATURE + b"custom-logo-marker")
    monkeypatch.setenv("UI_LOGO_PATH", str(custom_logo))
    response = client.get("/get_image", params={"theme": "dark", "variant": "monogram"})
    shape = {"status": response.status_code, "body": response.content}
    assert shape == {"status": 200, "body": PNG_SIGNATURE + b"custom-logo-marker"}


def test_get_image_dark_theme_keeps_serving_a_custom_ui_logo(client, monkeypatch, tmp_path):
    """With no UI_LOGO_PATH_DARK set, dark mode falls back to the admin's own light logo
    rather than replacing their branding with LiteLLM's."""
    custom_logo = tmp_path / "custom.png"
    custom_logo.write_bytes(PNG_SIGNATURE + b"custom-logo-marker")
    monkeypatch.setenv("UI_LOGO_PATH", str(custom_logo))
    response = client.get("/get_image", params={"theme": "dark"})
    shape = {"status": response.status_code, "body": response.content}
    assert shape == {"status": 200, "body": PNG_SIGNATURE + b"custom-logo-marker"}


def test_get_image_dark_theme_prefers_the_dark_custom_logo(client, monkeypatch, tmp_path):
    """UI_LOGO_PATH_DARK outranks UI_LOGO_PATH when the dark logo is requested."""
    light_logo = tmp_path / "light.png"
    light_logo.write_bytes(PNG_SIGNATURE + b"light-marker")
    dark_logo = tmp_path / "dark.png"
    dark_logo.write_bytes(PNG_SIGNATURE + b"dark-marker")
    monkeypatch.setenv("UI_LOGO_PATH", str(light_logo))
    monkeypatch.setenv("UI_LOGO_PATH_DARK", str(dark_logo))

    response = client.get("/get_image", params={"theme": "dark"})

    shape = {"status": response.status_code, "body": response.content}
    assert shape == {"status": 200, "body": PNG_SIGNATURE + b"dark-marker"}


def test_get_image_unusable_dark_logo_falls_back_to_the_light_custom_logo(client, monkeypatch, tmp_path):
    """A broken UI_LOGO_PATH_DARK must not drop the admin all the way to LiteLLM's own
    logo while their light logo is still perfectly serviceable."""
    light_logo = tmp_path / "light.png"
    light_logo.write_bytes(PNG_SIGNATURE + b"light-marker")
    monkeypatch.setenv("UI_LOGO_PATH", str(light_logo))
    monkeypatch.setenv("UI_LOGO_PATH_DARK", str(tmp_path / "missing.png"))

    response = client.get("/get_image", params={"theme": "dark"})

    shape = {"status": response.status_code, "body": response.content}
    assert shape == {"status": 200, "body": PNG_SIGNATURE + b"light-marker"}


def test_get_image_light_theme_ignores_the_dark_custom_logo(client, monkeypatch, tmp_path):
    """The dark logo must never leak into a light-mode request."""
    light_logo = tmp_path / "light.png"
    light_logo.write_bytes(PNG_SIGNATURE + b"light-marker")
    dark_logo = tmp_path / "dark.png"
    dark_logo.write_bytes(PNG_SIGNATURE + b"dark-marker")
    monkeypatch.setenv("UI_LOGO_PATH", str(light_logo))
    monkeypatch.setenv("UI_LOGO_PATH_DARK", str(dark_logo))

    response = client.get("/get_image")

    shape = {"status": response.status_code, "body": response.content}
    assert shape == {"status": 200, "body": PNG_SIGNATURE + b"light-marker"}


def test_get_image_dark_logo_alone_still_serves_the_bundled_light_logo_in_light_mode(client, monkeypatch):
    """Setting only UI_LOGO_PATH_DARK leaves light mode on the bundled default."""
    monkeypatch.delenv("UI_LOGO_PATH", raising=False)
    monkeypatch.setenv("UI_LOGO_PATH_DARK", "https://cdn.example.invalid/logo-dark.png")

    response = client.get("/get_image")

    shape = {
        "status": response.status_code,
        "media_type": response.headers.get("content-type", "").split(";")[0],
    }
    assert shape == {"status": 200, "media_type": "image/png"}


def test_get_image_redirects_remote_url(client, monkeypatch):
    """Remote logo URLs are served via redirect — the proxy never fetches them server-side."""
    monkeypatch.setenv("UI_LOGO_PATH", "https://example.invalid/logo.png")
    response = client.get("/get_image", follow_redirects=False)
    assert response.status_code in (302, 303, 307, 308)
    assert response.headers.get("location") == "https://example.invalid/logo.png"


def test_get_image_invalid_local_path_falls_back(client, monkeypatch):
    """Non-existent UI_LOGO_PATH (error path) falls back to default logo, still 200."""
    monkeypatch.setenv("UI_LOGO_PATH", "/nonexistent/path/to/logo.png")
    response = client.get("/get_image")
    assert response.status_code == 200
    shape = {
        "status": response.status_code,
        "media_type_image": response.headers.get("content-type", "").startswith(
            "image/"
        ),
        "has_body": len(response.content) > 0,
    }
    assert shape == {"status": 200, "media_type_image": True, "has_body": True}


# ---------------------------------------------------------------------------
# GET /get_favicon
# ---------------------------------------------------------------------------


@pytest.fixture
def runtime_favicon(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> bytes:
    ui_directory: Final = tmp_path / "runtime-ui"
    content: Final = b"fixture favicon"
    ui_directory.mkdir()
    (ui_directory / "favicon.ico").write_bytes(content)
    monkeypatch.setattr(proxy_server, "ui_path", str(ui_directory))
    monkeypatch.delenv("LITELLM_FAVICON_URL", raising=False)
    return content


def test_get_favicon_returns_file(client, runtime_favicon: bytes):
    response = client.get("/get_favicon")
    assert response.status_code == 200
    shape = {
        "status": response.status_code,
        "has_body": len(response.content) > 0,
        "content_type_set": bool(response.headers.get("content-type")),
    }
    assert shape == {"status": 200, "has_body": True, "content_type_set": True}
    assert response.content == runtime_favicon


def test_get_favicon_invalid_custom_path_falls_back(
    client, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, runtime_favicon: bytes
):
    monkeypatch.setenv("LITELLM_FAVICON_URL", str(tmp_path / "missing.ico"))
    response = client.get("/get_favicon")
    assert response.status_code == 200
    assert len(response.content) > 0
    assert response.content == runtime_favicon
