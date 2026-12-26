import pytest

from litellm.proxy.agent_sessions.errors import SessionRefusal
from litellm.proxy.services.paths import ServicePath, request_allowed, service_path
from litellm.types.proxy.services import ServiceRule


@pytest.mark.parametrize(
    "path",
    [
        "/v1/../admin",
        "/v1/./charges",
        "/..",
        "/v1/%2e%2e/admin",
        "/v1/.%2E/admin",
        "/v1/%2e/charges",
        "/v1%2Fadmin",
        "/v1%2fadmin",
        "/v1%5cadmin",
        "/v1\\admin",
        "/v1%252fadmin",
        "/v1%25%32%66admin",
        "/v1//admin",
        "//evil.example.com/v1",
        "/v1;admin=1/charges",
        "/v1%3Badmin",
        "/v1/%00",
        "/v1/a%0d%0ab",
        "/v1/%zz",
        "/v1/%",
        "/v1/%ff",
        "/v1/ü",
        "/v1/a b",
        "%2Fv1/charges",
        "v1",
        "@evil.example.com/v1",
        ".evil.example.com/v1",
    ],
)
def test_an_unclear_path_is_refused(path: str) -> None:
    refused = service_path(f"/apis/stripe{path}".encode(), "", "stripe")

    assert isinstance(refused, SessionRefusal) and refused.code == "invalid_path"


@pytest.mark.parametrize(
    "raw_path", ["/apis/strip%65/v1", "/apis/%2e%2e/stripe/v1", "/other/stripe/v1", "/apis/acme/v1"]
)
def test_a_path_that_spells_the_service_another_way_is_refused(raw_path: str) -> None:
    assert isinstance(service_path(raw_path.encode(), "", "stripe"), SessionRefusal)


@pytest.mark.parametrize(
    ("sent", "raw", "plain"),
    [
        ("", "/", "/"),
        ("/", "/", "/"),
        ("/v1/charges/", "/v1/charges/", "/v1/charges/"),
        ("/v1/caf%C3%A9%20x", "/v1/caf%C3%A9%20x", "/v1/café x"),
        ("/repos/a.b/...", "/repos/a.b/...", "/repos/a.b/..."),
        ("/v1/a:b@c,d=e+f", "/v1/a:b@c,d=e+f", "/v1/a:b@c,d=e+f"),
    ],
)
def test_a_clear_path_is_kept_byte_for_byte(sent: str, raw: str, plain: str) -> None:
    assert service_path(f"/apis/stripe{sent}".encode(), "", "stripe") == ServicePath(raw, plain)


def test_a_proxy_mounted_under_a_root_path_drops_it() -> None:
    assert service_path(b"/gateway/apis/stripe/v1", "/gateway/", "stripe") == ServicePath("/v1", "/v1")


@pytest.mark.parametrize(
    ("pattern", "path", "covered"),
    [
        ("/v1/*", "/v1/charges", True),
        ("/v1/*", "/v1/charges/ch_1/refunds", True),
        ("/v1/*", "/v1/", True),
        ("/v1/*", "/v1", False),
        ("/v1/*", "/v10/charges", False),
        ("/v1/*", "/x/v1/charges", False),
        ("/v1/refunds", "/v1/refunds", True),
        ("/v1/refunds", "/v1/refunds/", False),
        ("/v1/refunds", "/v1/refunds/re_1", False),
        ("/repos/*/issues", "/repos/one/issues", True),
        ("/repos/*/issues", "/repos/one/two/issues", False),
        ("/repos/*/issues", "/repos//issues", False),
        ("/v1/a.c", "/v1/abc", False),
        ("/*", "/", True),
        ("/v1/admin", "/v1/%61dmin", True),
    ],
)
def test_a_rule_covers_only_its_own_paths(pattern: str, path: str, covered: bool) -> None:
    sent = service_path(f"/apis/x{path}".encode(), "", "x")
    if isinstance(sent, SessionRefusal):
        assert not covered
        return
    assert request_allowed((ServiceRule(methods=("GET",), paths=(pattern,)),), "GET", sent) is covered


@pytest.mark.parametrize("method", ["POST", "HEAD", "TRACE", "get", "CONNECT"])
def test_a_rule_covers_only_its_own_methods(method: str) -> None:
    assert not request_allowed((ServiceRule(methods=("GET",), paths=("/*",)),), method, ServicePath("/", "/"))
