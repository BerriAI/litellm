import asyncio
from contextlib import asynccontextmanager
import re
import os
import stat
import sys
import time
from urllib.parse import parse_qs, quote, urlsplit

from aiohttp import web
from aiohttp.test_utils import TestServer
import httpx2
from mcp import Client, ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client
from mcp.shared.exceptions import MCPError
import pytest

from conftest import SignInGateway, connected, data
from litellm_admin_mcp.catalog import BY_NAME, OPERATIONS
from litellm_admin_mcp.config import Config
from litellm_admin_mcp.gateway import HELPERS, Gateway
from litellm_admin_mcp.results import RESPONSE_SCHEMA
from litellm_admin_mcp.signin import BrowserSignIn, CredentialStore


GATEWAY = "https://gateway.example.com"


class Browser:
    """Stands in for the person at the keyboard: approves (or declines) whatever sign-in page opens."""

    def __init__(self, gateway, *, opens=True, error=None):
        self.gateway, self.opens, self.error = gateway, opens, error
        self.loop = asyncio.get_running_loop()
        self.urls = []
        self.pages = []

    def open(self, url):
        self.urls.append(url)
        if self.opens:
            asyncio.run_coroutine_threadsafe(self.visit(url), self.loop)
        return self.opens

    async def visit(self, url):
        async with httpx2.AsyncClient() as browser:
            page = await browser.get(self.gateway.approve(url, self.error))
        self.pages.append(page.text)
        return page


@asynccontextmanager
async def signed_in_session(gateway, store, browser, message_handler=None, handler=None, config=Config(GATEWAY),
                            **options):
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler or gateway.handle)) as client:
        sign_in = BrowserSignIn(config.base_url, client, store, **{"open_browser": browser.open, "timeout": 5, **options})
        async with connected(Gateway(config, client), message_handler, sign_in=sign_in) as session:
            yield session


def text(result):
    assert result.is_error
    return result.content[0].text


def authorizations(gateway):
    return [r.headers["Authorization"] for r in gateway.writes]


async def after_sign_in(session, name, arguments):
    assert f"{name} has not run yet; call it again." in text(await session.call_tool(name, arguments))
    return await session.call_tool(name, arguments)


def listed_before_sign_in(result):
    listed = {tool.name: tool for tool in result.tools}
    assert "sign_in" in listed and "describe_admin_tool" in listed
    for tool in (tool for name, tool in listed.items() if name in BY_NAME):
        groups = tool.input_schema["properties"]
        assert tool.input_schema == {"type": "object", "additionalProperties": False, "properties": groups}
        assert groups.keys() == {"body", "query", "path", "response"} and groups["response"] == RESPONSE_SCHEMA
        assert all(list(groups[group]) == ["description"] and "describe_admin_tool" in groups[group]["description"]
                   for group in ("body", "query", "path"))
        assert tool.description.endswith("Call describe_admin_tool for the complete argument schema before use.")
    return listed


def listed_after_sign_in(result):
    listed = {tool.name for tool in result.tools}
    assert "create_key" in listed and "sign_in" not in listed


async def test_first_tool_call_signs_in_through_the_browser_and_later_runs_reuse_it(tmp_path):
    gateway, store = SignInGateway(), CredentialStore(tmp_path / "config" / "sign-ins")
    browser = Browser(gateway)
    async with signed_in_session(gateway, store, browser) as session:
        created = data(await after_sign_in(session, "create_key", {"body": {"key_alias": "first"}}))
    assert created["key_alias"] == "first"
    assert len(browser.urls) == 1 and browser.pages == ["Signed in to LiteLLM. You can close this window and return to your agent."]
    assert stat.S_IMODE(store.path(GATEWAY).stat().st_mode) == 0o600
    assert stat.S_IMODE(store.directory.stat().st_mode) == 0o700
    later = Browser(gateway, opens=False)
    async with signed_in_session(gateway, store, later) as session:
        data(await session.call_tool("create_key", {"body": {"key_alias": "later"}}))
    assert later.urls == []
    assert authorizations(gateway) == ["Bearer " + "signed-in-admin-1"] * 2
    assert len(gateway.clients) == 1


@pytest.mark.parametrize("options, enabled", [
    ({}, [item.name for item in OPERATIONS]),
    ({"read_only": True}, [item.name for item in OPERATIONS if item.read_only]),
    ({"allowed_tools": frozenset({"create_key", "list_keys"})},
     [item.name for item in OPERATIONS if item.name in {"create_key", "list_keys"}]),
])
async def test_before_sign_in_the_enabled_catalog_tools_are_listed_without_a_browser_or_a_gateway_request(
        tmp_path, options, enabled):
    gateway, store = SignInGateway(), CredentialStore(tmp_path / "sign-ins")
    browser = Browser(gateway)
    async with signed_in_session(gateway, store, browser, config=Config(GATEWAY, **options)) as session:
        listed = listed_before_sign_in(await session.list_tools())
    assert list(listed) == ["sign_in", *enabled, *HELPERS]
    assert ("create_key" in listed) == (not options.get("read_only"))
    assert browser.urls == [] and gateway.requests == [] and not store.path(GATEWAY).exists()


async def test_tools_listed_before_sign_in_carry_the_signed_in_names_descriptions_and_annotations(tmp_path):
    gateway, store = SignInGateway(), CredentialStore(tmp_path / "sign-ins")
    discovery = Config(GATEWAY, schema_mode="discovery")
    async with signed_in_session(gateway, store, Browser(gateway), config=discovery) as session:
        before = listed_before_sign_in(await session.list_tools())
        assert not (await session.call_tool("sign_in", {})).is_error
        after = {tool.name: tool for tool in (await session.list_tools()).tools}
    assert "sign_in" not in after and after.keys() - HELPERS.keys() and after.keys() <= before.keys()
    for name, tool in after.items():
        assert (tool.description, tool.annotations) == (before[name].description, before[name].annotations)
        assert tool.input_schema["properties"].items() <= before[name].input_schema["properties"].items()


async def test_client_that_never_lists_tools_again_creates_a_key_on_the_call_after_the_one_that_signed_in(tmp_path):
    gateway, store = SignInGateway(), CredentialStore(tmp_path / "sign-ins")
    browser = Browser(gateway)
    async with signed_in_session(gateway, store, browser) as session:
        listed = {tool.name for tool in (await session.list_tools()).tools}
        first = await session.call_tool("create_key", {"body": {"key_alias": "codex"}})
        assert gateway.writes == [] and len(browser.urls) == 1 and store.path(GATEWAY).exists()
        assert text(first) == "Signed in to LiteLLM as signed-in-admin-1. create_key has not run yet; call it again."
        created = data(await session.call_tool("create_key", {"body": {"key_alias": "codex"}}))
    assert "create_key" in listed and created["key_alias"] == "codex" and len(browser.urls) == 1
    assert authorizations(gateway) == ["Bearer " + "signed-in-admin-1"]


def test_saving_a_sign_in_makes_an_existing_store_directory_owner_only(tmp_path):
    store = CredentialStore(tmp_path / "sign-ins")
    store.directory.mkdir()
    store.directory.chmod(0o755)
    store.save(GATEWAY, {"access_token": "signed-in-admin-1"})
    assert stat.S_IMODE(store.directory.stat().st_mode) == 0o700


async def test_expiring_sign_in_is_renewed_and_an_unrenewable_one_signs_in_again(tmp_path):
    gateway, store = SignInGateway(), CredentialStore(tmp_path / "sign-ins")
    async with signed_in_session(gateway, store, Browser(gateway)) as session:
        data(await after_sign_in(session, "create_key", {"body": {"key_alias": "first"}}))
    nearly_expired = Browser(gateway, opens=False)
    for alias in ("renewed", "kept"):
        async with signed_in_session(gateway, store, nearly_expired, now=lambda: time.time() + 3600 - 60) as session:
            data(await session.call_tool("create_key", {"body": {"key_alias": alias}}))
    assert nearly_expired.urls == []
    assert authorizations(gateway)[1:] == ["Bearer " + "signed-in-admin-2"] * 2
    assert set(gateway.refresh_tokens) == {"refresh-2"}
    gateway.refresh_tokens.clear()
    expired = Browser(gateway)
    async with signed_in_session(gateway, store, expired, now=lambda: time.time() + 2 * 3600) as session:
        data(await after_sign_in(session, "create_key", {"body": {"key_alias": "again"}}))
    assert len(expired.urls) == 1
    assert authorizations(gateway)[-1] == "Bearer " + "signed-in-admin-3"


async def test_failed_renewal_keeps_using_the_sign_in_until_it_expires(tmp_path):
    gateway, store = SignInGateway(), CredentialStore(tmp_path / "sign-ins")
    async with signed_in_session(gateway, store, Browser(gateway)) as session:
        data(await after_sign_in(session, "create_key", {"body": {"key_alias": "first"}}))
    gateway.refresh_tokens.clear()
    browser = Browser(gateway, opens=False)
    async with signed_in_session(gateway, store, browser, now=lambda: time.time() + 3600 - 60) as session:
        data(await session.call_tool("create_key", {"body": {"key_alias": "still-valid"}}))
    assert browser.urls == []
    assert authorizations(gateway) == ["Bearer " + "signed-in-admin-1"] * 2


async def test_expired_sign_in_the_gateway_cannot_renew_right_now_is_kept_and_no_new_sign_in_starts(tmp_path):
    gateway, store = SignInGateway(), CredentialStore(tmp_path / "sign-ins")
    async with signed_in_session(gateway, store, Browser(gateway)) as session:
        data(await after_sign_in(session, "list_keys", {}))

    def token_endpoint_down(request):
        if request.url.path == "/token":
            return httpx2.Response(503, json={})
        return gateway.handle(request)

    browser = Browser(gateway)
    async with signed_in_session(gateway, store, browser, handler=token_endpoint_down,
                                 now=lambda: time.time() + 2 * 3600) as session:
        with pytest.raises(MCPError, match="has expired and could not be renewed"):
            await session.list_tools()
        assert "could not be renewed: The gateway's token request failed with HTTP 503" in text(
            await session.call_tool("list_keys", {}))
        assert "could not be renewed" in text(await session.call_tool("sign_in", {}))
    assert browser.urls == [] and len(gateway.clients) == 1
    assert store.load(GATEWAY)["refresh_token"] == "refresh-1" and gateway.revocations == []


async def test_abandoned_sign_in_times_out_and_the_next_request_starts_a_new_one(tmp_path):
    gateway, store = SignInGateway(), CredentialStore(tmp_path / "sign-ins")
    abandoned = []
    browser = Browser(gateway)
    async with signed_in_session(gateway, store, browser, timeout=.2,
                                 open_browser=lambda url: abandoned.append(url) or True) as session:
        assert "not completed in the browser in time" in text(await session.call_tool("list_keys", {}))
        callback = parse_qs(urlsplit(abandoned[0]).query)["redirect_uri"][0]
        async with httpx2.AsyncClient() as late:
            with pytest.raises(httpx2.ConnectError):
                await late.get(callback, params={"code": "late"})
        assert "not completed in the browser in time" in text(await session.call_tool("list_keys", {}))
    assert len(abandoned) == 2 and len(gateway.clients) == 2
    assert not store.path(GATEWAY).exists()


def sign_in_link(message):
    return re.search(r"https?://[^/\s]+/authorize\?[^\s,]+", message).group()


async def test_without_a_browser_admin_calls_show_the_link_until_the_signed_in_tools_are_announced(tmp_path):
    gateway, store = SignInGateway(), CredentialStore(tmp_path / "sign-ins")
    browser = Browser(gateway, opens=False)
    announced = asyncio.Event()

    async def notices(message):
        if isinstance(message, types.ToolListChangedNotification):
            announced.set()

    async with signed_in_session(gateway, store, browser, notices) as session:
        listed_before_sign_in(await session.list_tools())
        assert gateway.clients == {}
        signing_in = await session.call_tool("sign_in", {})
        assert not signing_in.is_error
        link = sign_in_link(signing_in.content[0].text)
        assert browser.urls == [link]
        waiting = text(await session.call_tool("list_keys", {}))
        assert waiting.startswith(f"Sign in to LiteLLM by opening {link} in a browser, then call "
                                  "list_keys again. If that browser runs on another computer")
        await browser.visit(link)
        async with asyncio.timeout(5):
            await announced.wait()
        listed_after_sign_in(await session.list_tools())
        data(await session.call_tool("create_key", {"body": {"key_alias": "after"}}))
        signed_in = await session.call_tool("sign_in", {})
        assert not signed_in.is_error and "Signed in to LiteLLM as signed-in-admin-1" in signed_in.content[0].text
    assert browser.urls == [link]
    assert authorizations(gateway) == ["Bearer " + "signed-in-admin-1"]


async def test_sign_in_tool_waits_for_approval_and_loads_the_admin_tools_before_answering_or_links_a_slow_one(tmp_path):
    gateway, store = SignInGateway(), CredentialStore(tmp_path / "sign-ins")
    opened = []
    browser = Browser(gateway)
    async with signed_in_session(gateway, store, browser, link_after=.2,
                                 open_browser=lambda url: opened.append(url) or True) as session:
        listed_before_sign_in(await session.list_tools())
        assert gateway.clients == {}
        slow = await session.call_tool("sign_in", {})
        assert not slow.is_error and sign_in_link(slow.content[0].text) == opened[0]
        waiting = asyncio.create_task(session.call_tool("sign_in", {}))
        await asyncio.sleep(.05)
        await browser.visit(opened[0])
        assert "Signed in to LiteLLM as signed-in-admin-1" in (await waiting).content[0].text
        assert "/openapi.json" in [request.url.path for request in gateway.requests]
    assert len(opened) == 1


async def test_admin_tool_call_returns_the_sign_in_link_instead_of_waiting_for_the_whole_sign_in(tmp_path):
    gateway, store = SignInGateway(), CredentialStore(tmp_path / "sign-ins")
    opened = []
    async with signed_in_session(gateway, store, Browser(gateway), link_after=.2, timeout=30,
                                 open_browser=lambda url: opened.append(url) or time.sleep(1.5) or True) as session:
        async with asyncio.timeout(1):
            waiting = text(await session.call_tool("list_keys", {}))
    assert sign_in_link(waiting) == opened[0]
    assert ", then call list_keys again. If that browser runs on another" in waiting


@pytest.mark.parametrize("tool, arguments, answer", [
    ("sign_in", {}, "Signed in to LiteLLM as signed-in-admin-1. The gateway's admin tools are now listed."),
    ("create_key", {"body": {"key_alias": "slow"}},
     "Signed in to LiteLLM as signed-in-admin-1. create_key has not run yet; call it again."),
])
async def test_sign_in_answers_in_time_while_a_slow_gateway_is_still_loading_the_admin_tools(tmp_path, tool, arguments,
                                                                                               answer):
    gateway, store = SignInGateway(), CredentialStore(tmp_path / "sign-ins")

    async def slow_schema(request):
        if request.url.path == "/openapi.json":
            await asyncio.sleep(2)
        return gateway.handle(request)

    async with signed_in_session(gateway, store, Browser(gateway), handler=slow_schema, answer_within=.5) as session:
        listed_before_sign_in(await session.list_tools())
        async with asyncio.timeout(1.5):
            signed_in = await session.call_tool(tool, arguments)
        assert signed_in.content[0].text == answer and signed_in.is_error == (tool != "sign_in")
        listed_after_sign_in(await session.list_tools())
    assert [request.url.path for request in gateway.requests].count("/openapi.json") == 1
    assert gateway.writes == []


async def test_sign_in_finishes_from_the_address_a_browser_on_another_computer_could_not_open(tmp_path):
    gateway, store = SignInGateway(), CredentialStore(tmp_path / "sign-ins")
    browser = Browser(gateway, opens=False)
    async with signed_in_session(gateway, store, browser) as session:
        early = text(await session.call_tool("sign_in", {"callback_url": "http://127.0.0.1:9/callback?code=x&state=y"}))
        assert "No LiteLLM sign-in is waiting" in early and browser.urls == []
        waiting = (await session.call_tool("sign_in", {})).content[0].text
        assert "call sign_in with it as callback_url" in waiting
        landed = gateway.approve(sign_in_link(waiting))
        forged = landed.replace("state=", "state=forged")
        assert "does not belong to the pending LiteLLM sign-in" in text(
            await session.call_tool("sign_in", {"callback_url": forged}))
        signed_in = await session.call_tool("sign_in", {"callback_url": landed})
        assert not signed_in.is_error and "Signed in to LiteLLM as signed-in-admin-1" in signed_in.content[0].text
        data(await session.call_tool("create_key", {"body": {"key_alias": "remote"}}))
    assert len(browser.urls) == 1
    assert authorizations(gateway) == ["Bearer " + "signed-in-admin-1"]


async def test_sign_in_finds_a_sign_in_saved_by_another_session_and_lists_the_admin_tools(tmp_path):
    gateway, store = SignInGateway(), CredentialStore(tmp_path / "sign-ins")
    browser = Browser(gateway, opens=False)
    announced = asyncio.Event()

    async def notices(message):
        if isinstance(message, types.ToolListChangedNotification):
            announced.set()

    async with signed_in_session(gateway, store, browser, notices) as session:
        listed_before_sign_in(await session.list_tools())
        async with signed_in_session(gateway, store, Browser(gateway)) as other:
            assert not (await other.call_tool("sign_in", {})).is_error
        signed_in = await session.call_tool("sign_in", {})
        assert "Signed in to LiteLLM as signed-in-admin-1" in signed_in.content[0].text
        async with asyncio.timeout(5):
            await announced.wait()
        listed_after_sign_in(await session.list_tools())
    assert browser.urls == []


async def test_request_repeated_right_after_approving_waits_for_the_sign_in_to_finish(tmp_path):
    gateway, store = SignInGateway(), CredentialStore(tmp_path / "sign-ins")
    browser, exchanging = Browser(gateway, opens=False), asyncio.Event()

    async def slow_token_endpoint(request):
        if request.url.path == "/token":
            await exchanging.wait()
        return gateway.handle(request)

    async with signed_in_session(gateway, store, browser, handler=slow_token_endpoint) as session:
        assert (await session.call_tool("list_keys", {})).is_error
        await browser.visit(browser.urls[0])
        repeated = asyncio.create_task(session.call_tool("create_key", {"body": {"key_alias": "repeated"}}))
        finished, _ = await asyncio.wait({repeated}, timeout=.3)
        assert not finished
        exchanging.set()
        assert "create_key has not run yet; call it again." in text(await repeated)
        data(await session.call_tool("create_key", {"body": {"key_alias": "repeated"}}))
    assert authorizations(gateway) == ["Bearer " + "signed-in-admin-1"]


async def test_declined_sign_in_saves_nothing_and_the_next_request_asks_again(tmp_path):
    gateway, store = SignInGateway(), CredentialStore(tmp_path / "sign-ins")
    browser = Browser(gateway, error="access_denied")
    async with signed_in_session(gateway, store, browser) as session:
        assert "not approved (access_denied)" in text(await session.call_tool("create_key", {"body": {"key_alias": "no"}}))
        assert not store.path(GATEWAY).exists()
        browser.error = None
        data(await after_sign_in(session, "create_key", {"body": {"key_alias": "yes"}}))
    assert len(browser.urls) == 2
    assert authorizations(gateway) == ["Bearer " + "signed-in-admin-1"]


async def test_loopback_listener_accepts_only_the_pending_sign_ins_response(tmp_path):
    gateway, store = SignInGateway(), CredentialStore(tmp_path / "sign-ins")
    browser = Browser(gateway, opens=False)
    async with signed_in_session(gateway, store, browser) as session:
        assert (await session.call_tool("list_keys", {})).is_error
        callback = parse_qs(urlsplit(browser.urls[0]).query)["redirect_uri"][0]
        async with httpx2.AsyncClient() as attacker:
            assert (await attacker.get(callback, params={"code": "stolen", "state": "forged"})).status_code == 400
            assert (await attacker.get(callback, params={"code": "stolen"})).status_code == 400
            assert (await attacker.post(callback, params={"code": "stolen"})).status_code == 404
        assert (await browser.visit(browser.urls[0])).status_code == 200
        assert "Signed in to LiteLLM as signed-in-admin-1" in (await session.call_tool("sign_in", {})).content[0].text
        data(await session.call_tool("create_key", {"body": {"key_alias": "mine"}}))
        async with httpx2.AsyncClient() as attacker:
            with pytest.raises(httpx2.ConnectError):
                await attacker.get(callback, params={"code": "late"})
    assert authorizations(gateway) == ["Bearer " + "signed-in-admin-1"]


@pytest.mark.parametrize("contract, refusal", [
    ({"authorization_endpoint": "https://attacker.example/authorize"}, "names https://attacker.example:443 instead of"),
    ({"token_endpoint": "https://attacker.example/token"}, "names https://attacker.example:443 instead of"),
    ({"revocation_endpoint": "https://attacker.example/revoke"}, "names https://attacker.example:443 instead of"),
    ({"registration_endpoint": "http://gateway.example.com/register"}, "names http://gateway.example.com:80 instead of"),
    ({"resource": "https://gateway.example.com:8443"}, "names https://gateway.example.com:8443 instead of"),
    ({"issuer": "https://attacker.example"}, "names https://attacker.example:443 instead of"),
    ({"revocation_endpoint": None}, "discovery document is unsupported"),
    ({"contract_version": 2}, "discovery document is unsupported"),
    ({"code_challenge_methods_supported": ["plain"]}, "discovery document is unsupported"),
])
async def test_unsupported_or_foreign_sign_in_discovery_is_refused_before_anything_is_sent(tmp_path, contract, refusal):
    gateway, store = SignInGateway(), CredentialStore(tmp_path / "sign-ins")
    gateway.contract = contract
    browser = Browser(gateway)
    async with signed_in_session(gateway, store, browser) as session:
        assert refusal in text(await session.call_tool("list_keys", {}))
    assert browser.urls == [] and gateway.clients == {}
    assert [r.url.path for r in gateway.requests] == ["/.well-known/litellm-cli-auth"]


@pytest.mark.parametrize("contract, advice", [
    ({"registration_endpoint": "http://gateway.example.com/register"},
     "Set PROXY_BASE_URL on the gateway to https://gateway.example.com."),
    ({"issuer": "https://gateway.internal.example"},
     "Set PROXY_BASE_URL on the gateway to https://gateway.example.com, or set LITELLM_BASE_URL to "
     "https://gateway.internal.example:443 if that is this gateway's own address."),
])
async def test_discovery_naming_another_address_says_which_setting_fixes_it(tmp_path, contract, advice):
    gateway = SignInGateway()
    gateway.contract = contract
    async with signed_in_session(gateway, CredentialStore(tmp_path / "sign-ins"), Browser(gateway)) as session:
        assert text(await session.call_tool("list_keys", {})).endswith(advice)


async def test_gateway_without_browser_sign_in_says_to_upgrade_or_set_a_key(tmp_path):
    async def handle(request):
        return httpx2.Response(404, json={"detail": "Not Found"})
    store = CredentialStore(tmp_path / "sign-ins")
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handle)) as client:
        sign_in = BrowserSignIn(GATEWAY, client, store, open_browser=lambda url: pytest.fail("browser opened"))
        async with connected(Gateway(Config(GATEWAY), client), sign_in=sign_in) as session:
            assert "set LITELLM_API_KEY" in text(await session.call_tool("list_keys", {}))


async def test_rejected_access_token_is_renewed_and_the_read_repeated_without_signing_anyone_out(tmp_path):
    gateway, store = SignInGateway(), CredentialStore(tmp_path / "sign-ins")
    async with signed_in_session(gateway, store, Browser(gateway)) as session:
        data(await after_sign_in(session, "list_keys", {}))
    gateway.rejected.add("signed-in-admin-1")
    browser = Browser(gateway, opens=False)
    async with signed_in_session(gateway, store, browser) as session:
        data(await session.call_tool("list_keys", {}))
        listed_after_sign_in(await session.list_tools())
    assert browser.urls == [] and gateway.revocations == []
    assert store.load(GATEWAY)["access_token"] == "signed-in-admin-2"


async def test_write_rejected_after_it_ran_is_not_repeated_and_the_next_one_uses_the_renewed_sign_in(tmp_path):
    gateway, store = SignInGateway(), CredentialStore(tmp_path / "sign-ins")

    def rejected_after_writing(request):
        response = gateway.handle(request)
        if request.url.path == "/key/generate":
            gateway.rejected.add("signed-in-admin-1")
        return response

    async with signed_in_session(gateway, store, Browser(gateway), handler=rejected_after_writing) as session:
        refused = text(await after_sign_in(session, "create_key", {"body": {"key_alias": "once"}}))
        assert "sign-in was renewed; check gateway state before repeating" in refused
        assert len(gateway.writes) == 1
        data(await session.call_tool("create_key", {"body": {"key_alias": "next"}}))
    assert authorizations(gateway) == ["Bearer " + "signed-in-admin-1", "Bearer " + "signed-in-admin-2"]
    assert gateway.revocations == []


def refusing_renewals(gateway, status, body, handler=None):
    def handle(request):
        if request.url.path == "/token" and parse_qs(request.content.decode()).get("grant_type") == ["refresh_token"]:
            return httpx2.Response(status, json=body)
        return (handler or gateway.handle)(request)
    return handle


@pytest.mark.parametrize("status, body", [(400, {"error": "invalid_target"}), (400, {"error": "invalid_request"}),
                                          (404, {"detail": "Not Found"})])
async def test_expired_sign_in_the_gateway_will_never_renew_is_replaced_by_a_new_sign_in(tmp_path, status, body):
    gateway, store = SignInGateway(), CredentialStore(tmp_path / "sign-ins")
    async with signed_in_session(gateway, store, Browser(gateway)) as session:
        data(await after_sign_in(session, "list_keys", {}))
    browser = Browser(gateway)
    async with signed_in_session(gateway, store, browser, handler=refusing_renewals(gateway, status, body),
                                 now=lambda: time.time() + 2 * 3600) as session:
        listed_before_sign_in(await session.list_tools())
        assert "Signed in to LiteLLM" in (await session.call_tool("sign_in", {})).content[0].text
        data(await session.call_tool("list_keys", {}))
    assert len(browser.urls) == 1 and store.load(GATEWAY)["access_token"] == "signed-in-admin-2"


async def test_write_rejected_after_it_ran_keeps_the_check_gateway_state_hint_when_renewal_fails(tmp_path):
    gateway, store = SignInGateway(), CredentialStore(tmp_path / "sign-ins")

    def rejected_after_writing(request):
        response = gateway.handle(request)
        if request.url.path == "/key/generate":
            gateway.rejected.add("signed-in-admin-1")
        return response

    handler = refusing_renewals(gateway, 503, {}, rejected_after_writing)
    async with signed_in_session(gateway, store, Browser(gateway), handler=handler) as session:
        refused = text(await after_sign_in(session, "create_key", {"body": {"key_alias": "once"}}))
    assert "token request failed with HTTP 503" in refused and "Check gateway state before repeating" in refused
    assert len(gateway.writes) == 1 and store.load(GATEWAY)["access_token"] == "signed-in-admin-1"


@pytest.mark.parametrize("status, body", [(503, {}), (429, {"error": "slow_down"}), (408, {})])
async def test_gateway_outage_while_renewing_a_rejected_sign_in_keeps_it(tmp_path, status, body):
    gateway, store = SignInGateway(), CredentialStore(tmp_path / "sign-ins")
    async with signed_in_session(gateway, store, Browser(gateway)) as session:
        data(await after_sign_in(session, "list_keys", {}))
    gateway.rejected.add("signed-in-admin-1")

    def token_endpoint_down(request):
        if request.url.path == "/token":
            return httpx2.Response(status, json=body)
        return gateway.handle(request)

    async with signed_in_session(gateway, store, Browser(gateway, opens=False), handler=token_endpoint_down) as session:
        assert f"token request failed with HTTP {status}" in text(await session.call_tool("list_keys", {}))
    assert store.load(GATEWAY)["access_token"] == "signed-in-admin-1" and gateway.revocations == []


async def test_rejected_sign_in_that_cannot_be_renewed_is_revoked_and_the_tools_are_listed_as_before_sign_in(tmp_path):
    gateway, store = SignInGateway(), CredentialStore(tmp_path / "sign-ins")
    async with signed_in_session(gateway, store, Browser(gateway)) as session:
        data(await after_sign_in(session, "list_keys", {}))
    gateway.rejected.add("signed-in-admin-1")
    gateway.refresh_tokens.clear()
    announced = asyncio.Event()

    async def notices(message):
        if isinstance(message, types.ToolListChangedNotification):
            announced.set()

    browser = Browser(gateway)
    async with signed_in_session(gateway, store, browser, notices) as session:
        assert "sign-in was removed; call sign_in to sign in again" in text(await session.call_tool("list_keys", {}))
        async with asyncio.timeout(5):
            await announced.wait()
        listed_before_sign_in(await session.list_tools())
        assert browser.urls == [] and [r["token"] for r in gateway.revocations] == ["refresh-1"]
        assert "Signed in to LiteLLM as signed-in-admin-2" in (await session.call_tool("sign_in", {})).content[0].text
    assert len(browser.urls) == 1


async def test_sign_in_as_a_non_admin_is_kept_and_the_gateway_applies_that_users_own_permissions(tmp_path):
    gateway, store = SignInGateway(), CredentialStore(tmp_path / "sign-ins")
    gateway.non_admin_sign_ins = 1
    browser = Browser(gateway)
    async with signed_in_session(gateway, store, browser) as session:
        refused = text(await after_sign_in(session, "create_key", {"body": {"key_alias": "member"}}))
        assert refused.startswith("Gateway returned HTTP 403.") and "sign-in was removed" not in refused
        signed_in = await session.call_tool("sign_in", {})
        assert not signed_in.is_error and signed_in.content[0].text.startswith("Signed in to LiteLLM. ")
        assert "read_admin_result" not in {tool.name for tool in (await session.list_tools()).tools}
    assert store.load(GATEWAY)["access_token"] == "signed-in-admin-1" and gateway.revocations == []
    assert len(browser.urls) == 1 and gateway.writes == []


async def test_sign_in_of_a_blocked_user_is_revoked_and_removed_so_another_account_can_sign_in(tmp_path):
    gateway, store = SignInGateway(), CredentialStore(tmp_path / "sign-ins")
    async with signed_in_session(gateway, store, Browser(gateway)) as session:
        data(await after_sign_in(session, "list_keys", {}))
    gateway.blocked.add("signed-in-admin-1")
    browser = Browser(gateway)
    async with signed_in_session(gateway, store, browser) as session:
        refused = text(await session.call_tool("create_key", {"body": {"key_alias": "blocked"}}))
        assert refused.startswith("Only current LiteLLM proxy admins") and "sign-in was removed" in refused
        assert not store.path(GATEWAY).exists() and [r["token"] for r in gateway.revocations] == ["refresh-1"]
        data(await after_sign_in(session, "create_key", {"body": {"key_alias": "admin"}}))
    assert len(browser.urls) == 1
    assert authorizations(gateway) == ["Bearer " + "signed-in-admin-2"]


async def test_every_spelling_of_the_gateway_origin_shares_one_sign_in(tmp_path):
    gateway, store = SignInGateway(), CredentialStore(tmp_path / "sign-ins")
    async with signed_in_session(gateway, store, Browser(gateway)) as session:
        data(await after_sign_in(session, "list_keys", {}))
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(gateway.handle)) as client:
        sign_in = BrowserSignIn("https://Gateway.Example.com:443", client, store,
                                open_browser=lambda url: pytest.fail("browser opened"))
        assert await sign_in.saved() == "signed-in-admin-1"


async def test_sign_ins_for_different_gateways_are_kept_apart(tmp_path):
    store = CredentialStore(tmp_path / "sign-ins")
    first, second = SignInGateway(), SignInGateway()
    async with signed_in_session(first, store, Browser(first)) as session:
        data(await after_sign_in(session, "list_keys", {}))
    other = "https://other-gateway.example.com"
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(second.handle)) as client:
        browser = Browser(second)
        sign_in = BrowserSignIn(other, client, store, open_browser=browser.open)
        async with connected(Gateway(Config(other), client), sign_in=sign_in) as session:
            data(await after_sign_in(session, "create_key", {"body": {"key_alias": "other"}}))
    assert len(browser.urls) == 1
    later = Browser(first, opens=False)
    async with signed_in_session(first, store, later) as session:
        data(await session.call_tool("create_key", {"body": {"key_alias": "first-again"}}))
    assert later.urls == []
    assert authorizations(first) == ["Bearer " + "signed-in-admin-1"]


@asynccontextmanager
async def served(gateway):
    async def handler(request):
        incoming = httpx2.Request(request.method, str(request.url), headers=dict(request.headers), content=await request.read())
        result = gateway.handle(incoming)
        return web.Response(status=result.status_code, body=result.content, headers={
            k: v for k, v in result.headers.items() if k.lower() in {"content-type", "location"}})

    app = web.Application()
    app.router.add_route("*", "/{path:.*}", handler)
    async with TestServer(app) as server:
        yield str(server.make_url("/")).rstrip("/")


def launcher(tmp_path, body):
    browser = tmp_path / "browser"
    browser.write_text(f"#!{sys.executable}\nimport sys, urllib.request\n" + body)
    browser.chmod(0o755)
    return browser


def stdio(url, tmp_path, browser):
    return StdioServerParameters(command=sys.executable, args=["-m", "litellm_admin_mcp"], env={
        "LITELLM_BASE_URL": url, "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "BROWSER": str(browser), "LITELLM_ADMIN_TOOLS": "list_keys,create_key"})


def saved(tmp_path, url):
    return tmp_path / "config" / "litellm-admin-mcp" / "sign-ins" / f"{quote(url, safe='')}.json"


async def test_packaged_stdio_process_without_a_key_signs_in_through_the_system_browser(tmp_path):
    gateway = SignInGateway()
    browser = launcher(tmp_path, "print('browser output on stdout')\nprint('browser output on stderr', file=sys.stderr)\n"
                                 "urllib.request.urlopen(sys.argv[1]).read()\n")
    async with served(gateway) as url:
        stream_errors = []

        async def notices(message):
            if isinstance(message, Exception):
                stream_errors.append(message)

        async with stdio_client(stdio(url, tmp_path, browser)) as (read, write):
            async with ClientSession(read, write, message_handler=notices) as session:
                initialized = await session.initialize()
                assert initialized.capabilities.tools.list_changed
                created = data(await after_sign_in(session, "create_key", {"body": {"key_alias": "stdio"}}))
                assert created["key_alias"] == "stdio"
                listed_after_sign_in(await session.list_tools())
    assert stream_errors == []
    assert authorizations(gateway) == ["Bearer " + "signed-in-admin-1"]
    assert stat.S_IMODE(saved(tmp_path, url).stat().st_mode) == 0o600
    assert "signed-in-admin-1" in saved(tmp_path, url).read_text()


async def test_current_protocol_client_gets_the_admin_tools_once_a_slow_browser_sign_in_finishes(tmp_path):
    gateway = SignInGateway()
    opened = tmp_path / "opened"
    browser = launcher(tmp_path, f"open({str(opened)!r}, 'w').write(sys.argv[1])\n")
    async with served(gateway) as url:
        async with Client(stdio(url, tmp_path, browser)) as client:
            assert client.protocol_version == "2026-07-28"
            async with client.listen(tools_list_changed=True) as changes:
                listed_before_sign_in(await client.list_tools())
                signing_in = asyncio.create_task(client.call_tool("sign_in", {}))
                async with asyncio.timeout(10):
                    while not opened.exists():
                        await asyncio.sleep(.05)
                await asyncio.sleep(.5)
                async with httpx2.AsyncClient() as person:
                    assert (await person.get(gateway.approve(opened.read_text()))).status_code == 200
                async with asyncio.timeout(10):
                    await anext(aiter(changes))
                assert "Signed in to LiteLLM as signed-in-admin-1" in (await signing_in).content[0].text
            listed_after_sign_in(await client.list_tools())
            data(await client.call_tool("create_key", {"body": {"key_alias": "slow"}}))
    assert authorizations(gateway) == ["Bearer " + "signed-in-admin-1"]


async def logout(url, tmp_path):
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "litellm_admin_mcp", "logout", stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        env={**os.environ, "LITELLM_BASE_URL": url, "XDG_CONFIG_HOME": str(tmp_path / "config")})
    out, err = await process.communicate()
    return process.returncode, (out + err).decode()


@pytest.mark.parametrize("revocation_status, exit_code, said, kept", [
    (200, 0, "The gateway revoked the sign-in's refresh token", False),
    (503, 1, "could not sign out: The gateway could not record the sign-out right now. Nothing was removed", True),
    (500, 0, "did not confirm revoking its refresh token (HTTP 500)", False),
])
async def test_logout_revokes_the_refresh_token_removes_the_sign_in_and_says_how_long_its_access_token_lasts(
        tmp_path, revocation_status, exit_code, said, kept):
    gateway = SignInGateway()
    async with served(gateway) as url:
        browser = Browser(gateway)
        async with httpx2.AsyncClient() as client:
            store = CredentialStore(tmp_path / "config" / "litellm-admin-mcp" / "sign-ins")
            sign_in = BrowserSignIn(url, client, store, open_browser=browser.open)
            assert await sign_in.settled(await sign_in.begin()) == "signed-in-admin-1"
        gateway.revocation_status = revocation_status
        returncode, output = await logout(url, tmp_path)
        assert (returncode, said in output) == (exit_code, True), output
        assert ("access token it last issued stays valid at the gateway until" in output) == (not kept), output
        assert saved(tmp_path, url).exists() == kept
        assert ("refresh-1" in gateway.refresh_tokens) == (revocation_status != 200)
        assert [r["client_id"] for r in gateway.revocations] == ["client-1"]
        if not kept:
            assert "No saved LiteLLM sign-in" in (await logout(url, tmp_path))[1]
