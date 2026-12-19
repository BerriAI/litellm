import asyncio
import json
import selectors
import threading
from collections.abc import Callable, Coroutine, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import httpx
import pytest

import litellm
from litellm.integrations.custom_secret_manager import CustomSecretManager
from litellm.proxy.common_utils.codex_catalog_source import (
    CODEX_CATALOG_RESPONSE_DEADLINE_SECONDS,
    CODEX_OPENAI_CATALOG_URL,
    CODEX_RELEASE_FILE_URL,
    CODEX_RELEASE_MIN_WAIT_SECONDS,
    CodexCatalogSource,
    CodexStock,
    bundled_codex_stock,
    codex_catalog_openai_keys,
)
from litellm.proxy.common_utils.codex_model_catalog import CodexStockModel, bundled_codex_models
from litellm.types.proxy.model_listing import ModelInfoResponse
from litellm.types.secret_managers.main import KeyManagementSettings, KeyManagementSystem
from litellm.types.utils import CredentialItem

_TTL: Final = 3600.0


def _entry(slug: str, **fields: object) -> Mapping[str, object]:
    return {**bundled_codex_models()["gpt-5.5"].model_dump(mode="json", exclude_unset=True), "slug": slug, **fields}


def _catalog(*entries: Mapping[str, object]) -> bytes:
    return json.dumps({"models": entries}).encode()


def _release_files(slug: str, prompt: str) -> Mapping[str, bytes]:
    return {"models.json": _catalog(_entry(slug)), "prompt.md": prompt.encode()}


@dataclass
class _GitHub:
    """Serves each tagged release's files, 404 for any other tag, and records every URL asked for."""

    releases: Mapping[str, Mapping[str, bytes]]
    fail: Callable[[httpx.Request], httpx.Response] | None = None
    requested: list[str] = field(default_factory=list)

    async def handle(self, request: httpx.Request) -> httpx.Response:
        self.requested.append(str(request.url))
        if self.fail is not None:
            return self.fail(request)
        files: Final = {
            CODEX_RELEASE_FILE_URL.format(version=version, file=name): body
            for version, release in self.releases.items()
            for name, body in release.items()  # comprehension-ok: flattens release -> file in one lookup table
        }
        body: Final = files.get(str(request.url))
        return httpx.Response(404, text="404: Not Found") if body is None else httpx.Response(200, content=body)


@dataclass
class _OpenAI:
    """Serves each key its own catalog and 401 to any other key, recording every (client_version, key) asked."""

    catalogs: dict[str, bytes]
    fail: Callable[[httpx.Request], httpx.Response] | None = None
    asked: list[tuple[str, str]] = field(default_factory=list)

    async def handle(self, request: httpx.Request) -> httpx.Response:
        key: Final = request.headers.get("authorization", "").removeprefix("Bearer ")
        self.asked.append((request.url.params.get("client_version", ""), key))
        if self.fail is not None:
            return self.fail(request)
        body: Final = self.catalogs.get(key)
        return (
            httpx.Response(401, json={"detail": "Unauthorized"}) if body is None else httpx.Response(200, content=body)
        )


def _both(github: _GitHub, openai: _OpenAI) -> httpx.MockTransport:
    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.host == httpx.URL(CODEX_OPENAI_CATALOG_URL).host:
            return await openai.handle(request)
        return await github.handle(request)

    return httpx.MockTransport(handle)


@dataclass
class _Clock:
    now: float = 0.0

    def __call__(self) -> float:
        return self.now


def _source(
    github: _GitHub,
    clock: _Clock | None = None,
    *,
    openai: _OpenAI | None = None,
    failure_ttl: float = _TTL,
    openai_refresh: float = _TTL,
    max_versions: int = 8,
    max_openai_catalogs: int = 8,
    fetches_per_minute: int = 100,
    deadline: float = 30.0,
) -> CodexCatalogSource:
    client: Final = httpx.AsyncClient(transport=_both(github, openai or _OpenAI({})))
    return CodexCatalogSource(
        lambda: client,
        offline=lambda: False,
        openai_disabled=lambda: False,
        clock=clock or _Clock(),
        deadline=deadline,
        failure_ttl=failure_ttl,
        openai_refresh=openai_refresh,
        max_versions=max_versions,
        max_openai_catalogs=max_openai_catalogs,
        fetches_per_minute=fetches_per_minute,
    )


async def test_release_catalog_and_prompt_are_served_for_the_asking_codex_version() -> None:
    github: Final = _GitHub({"0.170.0": _release_files("gpt-from-0.170.0", "prompt of 0.170.0")})

    stock: Final = await _source(github).stock("0.170.0")

    assert (list(stock.models), stock.instructions) == (["gpt-from-0.170.0"], "prompt of 0.170.0")
    assert stock.models["gpt-from-0.170.0"].display_name == bundled_codex_models()["gpt-5.5"].display_name


async def test_each_codex_version_gets_its_own_release_and_a_missing_tag_does_not_spill_over() -> None:
    github: Final = _GitHub(
        {
            "0.166.0": _release_files("gpt-from-0.166.0", "prompt of 0.166.0"),
            "0.171.0-alpha.2": _release_files("gpt-from-alpha", "prompt of alpha"),
        }
    )
    source: Final = _source(github)

    served: Final = {version: await source.stock(version) for version in ("0.166.0", "0.171.0-alpha.2", "0.0.0")}

    assert {version: (list(stock.models), stock.instructions) for version, stock in served.items()} == {
        "0.166.0": (["gpt-from-0.166.0"], "prompt of 0.166.0"),
        "0.171.0-alpha.2": (["gpt-from-alpha"], "prompt of alpha"),
        "0.0.0": (list(bundled_codex_models()), bundled_codex_stock().instructions),
    }


def _unreachable(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("egress blocked", request=request)


def _server_error(request: httpx.Request) -> httpx.Response:
    return httpx.Response(503, request=request)


@pytest.mark.parametrize("fail", [_unreachable, _server_error], ids=["unreachable", "server-error"])
async def test_a_failed_fetch_serves_the_bundled_catalog(fail: Callable[[httpx.Request], httpx.Response]) -> None:
    github: Final = _GitHub({"0.170.0": _release_files("gpt-from-0.170.0", "p")}, fail=fail)

    assert await _source(github).stock("0.170.0") is bundled_codex_stock()


async def test_a_release_that_never_answers_serves_the_bundled_catalog_within_the_timeout() -> None:
    async def hang(_: httpx.Request) -> httpx.Response:
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    client: Final = httpx.AsyncClient(transport=httpx.MockTransport(hang))
    source: Final = CodexCatalogSource(lambda: client, offline=lambda: False, clock=_Clock(), timeout=0.01)

    assert await asyncio.wait_for(source.stock("0.170.0"), timeout=30) is bundled_codex_stock()


@pytest.mark.parametrize(
    "files",
    [
        {"models.json": b'{"models": [{"slug": "gpt-x"}]}', "prompt.md": b"p"},
        {"models.json": b"<html>rate limited</html>", "prompt.md": b"p"},
        {"models.json": _release_files("gpt-x", "p")["models.json"], "prompt.md": b"\xff\xfe"},
        {"models.json": _release_files("gpt-x", "p")["models.json"]},
    ],
    ids=["entry-missing-fields", "not-json", "prompt-not-utf8", "prompt-missing"],
)
async def test_a_release_whose_files_do_not_validate_serves_the_bundled_catalog(files: Mapping[str, bytes]) -> None:
    assert await _source(_GitHub({"0.170.0": files})).stock("0.170.0") is bundled_codex_stock()


async def test_a_failed_fetch_is_not_retried_until_the_failure_expires() -> None:
    github: Final = _GitHub({}, fail=_unreachable)
    clock: Final = _Clock()
    source: Final = _source(github, clock, failure_ttl=_TTL)

    first: Final = await source.stock("0.170.0")
    after_first: Final = len(github.requested)
    clock.now = _TTL - 1
    within_ttl: Final = await source.stock("0.170.0")
    after_within: Final = len(github.requested)
    clock.now = _TTL + 1
    await source.stock("0.170.0")

    assert first is within_ttl is bundled_codex_stock()
    assert (after_first > 0, after_within == after_first, len(github.requested) > after_within) == (True, True, True)


async def test_a_fetched_release_is_not_fetched_again() -> None:
    github: Final = _GitHub({"0.170.0": _release_files("gpt-from-0.170.0", "p")})
    clock: Final = _Clock()
    source: Final = _source(github, clock)

    first: Final = await source.stock("0.170.0")
    fetches: Final = len(github.requested)
    clock.now = _TTL * 100

    assert await source.stock("0.170.0") is first
    assert len(github.requested) == fetches


async def test_only_the_most_recent_versions_are_kept() -> None:
    github: Final = _GitHub({version: _release_files(version, "p") for version in ("0.1.0", "0.2.0", "0.3.0")})
    source: Final = _source(github, max_versions=2)
    for version in ("0.1.0", "0.2.0", "0.3.0"):
        await source.stock(version)
    fetches: Final = len(github.requested)

    await source.stock("0.3.0")
    kept_was_cached: Final = len(github.requested) == fetches
    await source.stock("0.1.0")

    assert (kept_was_cached, len(github.requested) > fetches) == (True, True)


async def test_versions_that_fail_never_push_out_a_fetched_one() -> None:
    github: Final = _GitHub({"0.170.0": _release_files("gpt-from-0.170.0", "p")})
    source: Final = _source(github, max_versions=2)
    fetched: Final = await source.stock("0.170.0")
    for made_up in ("9.9.1", "9.9.2", "9.9.3"):
        await source.stock(made_up)
    fetches: Final = len(github.requested)

    assert await source.stock("0.170.0") is fetched
    assert len(github.requested) == fetches


async def test_a_failed_version_keeps_its_cooldown_past_the_fetched_catalog_cap() -> None:
    github: Final = _GitHub({}, fail=_unreachable)
    source: Final = _source(github, max_versions=2)
    for made_up in ("9.9.1", "9.9.2", "9.9.3", "9.9.4"):
        await source.stock(made_up)
    fetches: Final = len(github.requested)

    await source.stock("9.9.1")

    assert len(github.requested) == fetches, github.requested


async def test_a_worker_starts_at_most_its_fetch_budget_each_minute() -> None:
    github: Final = _GitHub({})
    clock: Final = _Clock()
    source: Final = _source(github, clock, fetches_per_minute=2)
    for made_up in ("9.9.1", "9.9.2", "9.9.3"):
        await source.stock(made_up)
    within_minute: Final = len(github.requested)
    clock.now = 61
    await source.stock("9.9.3")

    assert (within_minute, len(github.requested)) == (4, 6), github.requested


async def test_openais_fetches_never_use_up_a_workers_release_fetches() -> None:
    github: Final = _GitHub({version: _release_files(f"gpt-from-{version}", "p") for version in ("0.170.0", "0.171.0")})
    openai: Final = _OpenAI({"key-a": _catalog(_entry("gpt-a")), "key-b": _catalog(_entry("gpt-b"))})
    source: Final = _source(github, openai=openai, fetches_per_minute=2)
    keys: Final = {"model-a": "key-a", "model-b": "key-b"}

    await source.stock("0.170.0", keys)
    later: Final = await source.stock("0.171.0", keys)

    assert list(later.models) == ["gpt-from-0.171.0"]
    assert openai.asked == [("0.170.0", "key-a"), ("0.170.0", "key-b")]


async def test_requests_for_a_version_being_fetched_share_that_fetch() -> None:
    answer: Final = asyncio.Event()
    files: Final = _release_files("gpt-from-0.170.0", "p")
    requested: Final[list[str]] = []

    async def slow_github(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        await answer.wait()
        return httpx.Response(200, content=files[str(request.url).rsplit("/", 1)[1]])

    client: Final = httpx.AsyncClient(transport=httpx.MockTransport(slow_github))
    source: Final = CodexCatalogSource(lambda: client, offline=lambda: False, clock=_Clock())
    waiting: Final = [asyncio.ensure_future(source.stock("0.170.0")) for _ in range(5)]
    await asyncio.sleep(0)
    answer.set()
    served: Final = await asyncio.gather(*waiting)

    assert [list(stock.models) for stock in served] == [["gpt-from-0.170.0"]] * 5
    assert len(requested) == 2, requested


async def test_offline_mode_never_fetches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_OFFLINE_MODE", "true")
    github: Final = _GitHub({"0.170.0": _release_files("gpt-from-0.170.0", "p")})
    openai: Final = _OpenAI({"key-a": _catalog(_entry("gpt-from-openai"))})
    client: Final = httpx.AsyncClient(transport=_both(github, openai))

    stock: Final = await CodexCatalogSource(lambda: client, clock=_Clock()).stock("0.170.0", _route("key-a"))

    assert (stock, github.requested, openai.asked) == (bundled_codex_stock(), [], [])


@pytest.mark.parametrize("client_version", ["../../main", "0.170.0/../../x", "latest", "", "\u0660.\u0661.\u0662"])
async def test_a_version_that_is_no_release_tag_is_never_fetched(client_version: str) -> None:
    github: Final = _GitHub({})
    openai: Final = _OpenAI({"key-a": _catalog(_entry("gpt-from-openai"))})

    assert await _source(github, openai=openai).stock(client_version, _route("key-a")) is bundled_codex_stock()
    assert (github.requested, openai.asked) == ([], [])


def _release_with(*entries: Mapping[str, object]) -> _GitHub:
    return _GitHub({"0.170.0": {"models.json": _catalog(*entries), "prompt.md": b"prompt of 0.170.0"}})


async def _refreshed() -> None:
    await asyncio.gather(*(asyncio.all_tasks() - {asyncio.current_task()}))


_ON_OPENAI: Final = "model-on-openai"


def _route(api_key: str) -> Mapping[str, str]:
    return {_ON_OPENAI: api_key}


def _on_openai(stock: CodexStock) -> Mapping[str, CodexStockModel]:
    return stock.models_by_id.get(_ON_OPENAI, stock.models)


async def test_openais_entries_for_the_callers_key_are_laid_over_the_release_catalog() -> None:
    github: Final = _release_with(_entry("gpt-shared"), _entry("gpt-release-only"))
    openai: Final = _OpenAI(
        {"key-a": _catalog(_entry("gpt-shared", display_name="Shared from OpenAI"), _entry("gpt-openai-only"))}
    )

    stock: Final = await _source(github, openai=openai).stock("0.170.0", _route("key-a"))

    assert sorted(_on_openai(stock)) == ["gpt-openai-only", "gpt-release-only", "gpt-shared"]
    assert (_on_openai(stock)["gpt-shared"].display_name, stock.instructions) == (
        "Shared from OpenAI",
        "prompt of 0.170.0",
    )
    assert (sorted(stock.models), stock.models["gpt-shared"].display_name) == (
        ["gpt-release-only", "gpt-shared"],
        bundled_codex_models()["gpt-5.5"].display_name,
    )
    assert openai.asked == [("0.170.0", "key-a")]


async def test_openai_is_asked_only_for_a_tagged_release_so_made_up_versions_never_push_out_its_catalog() -> None:
    openai: Final = _OpenAI({"key-a": _catalog(_entry("gpt-openai-only"))})
    source: Final = _source(_release_with(_entry("gpt-release-only")), openai=openai, max_versions=2)

    await source.stock("0.170.0", _route("key-a"))
    made_up: Final = [await source.stock(f"0.999.{patch}", _route("key-a")) for patch in range(4)]
    kept: Final = await source.stock("0.170.0", _route("key-a"))

    assert [stock.models_by_id for stock in made_up] == [{}] * 4
    assert sorted(_on_openai(kept)) == ["gpt-openai-only", "gpt-release-only"]
    assert openai.asked == [("0.170.0", "key-a")]


async def test_without_a_key_openai_is_never_asked() -> None:
    github: Final = _release_with(_entry("gpt-release-only"))
    openai: Final = _OpenAI({"key-a": _catalog(_entry("gpt-openai-only"))})

    stock: Final = await _source(github, openai=openai).stock("0.170.0")

    assert (list(stock.models), openai.asked) == (["gpt-release-only"], [])


async def test_each_key_gets_its_own_openai_catalog() -> None:
    openai: Final = _OpenAI({"key-a": _catalog(_entry("gpt-for-a")), "key-b": _catalog(_entry("gpt-for-b"))})
    source: Final = _source(_release_with(_entry("gpt-release-only")), openai=openai)

    for_a: Final = await source.stock("0.170.0", _route("key-a"))
    for_b: Final = await source.stock("0.170.0", _route("key-b"))

    assert (sorted(_on_openai(for_a)), sorted(_on_openai(for_b))) == (
        ["gpt-for-a", "gpt-release-only"],
        ["gpt-for-b", "gpt-release-only"],
    )


async def test_a_revoked_key_costs_only_its_own_models_openais_entries() -> None:
    openai: Final = _OpenAI({"key-working": _catalog(_entry("gpt-openai-only"))})
    source: Final = _source(_release_with(_entry("gpt-release-only")), openai=openai)

    stock: Final = await source.stock("0.170.0", {"working-model": "key-working", "revoked-model": "key-revoked"})

    assert sorted(stock.models_by_id) == ["working-model"]
    assert sorted(stock.models_by_id["working-model"]) == ["gpt-openai-only", "gpt-release-only"]
    assert sorted(openai.asked) == [("0.170.0", "key-revoked"), ("0.170.0", "key-working")]


@pytest.mark.parametrize("fail", [_unreachable, _server_error], ids=["unreachable", "server-error"])
async def test_openais_entries_are_laid_over_the_bundled_catalog_when_github_cannot_answer(
    fail: Callable[[httpx.Request], httpx.Response],
) -> None:
    github: Final = _GitHub({"0.170.0": _release_files("gpt-from-0.170.0", "p")}, fail=fail)
    openai: Final = _OpenAI({"key-a": _catalog(_entry("gpt-openai-only"))})

    stock: Final = await _source(github, openai=openai).stock("0.170.0", _route("key-a"))

    assert stock.models is bundled_codex_models()
    assert set(_on_openai(stock)) == {*bundled_codex_models(), "gpt-openai-only"}


async def test_keys_whose_catalogs_match_share_one_kept_copy_past_the_catalog_cap() -> None:
    same: Final = _catalog(_entry("gpt-openai-only"))
    openai: Final = _OpenAI({f"key-{index}": same for index in range(4)})
    source: Final = _source(_release_with(), openai=openai, max_openai_catalogs=1)

    for _ in range(3):
        for index in range(4):
            await source.stock("0.170.0", _route(f"key-{index}"))
    served: Final = await source.stock("0.170.0", _route("key-0"))

    assert list(_on_openai(served)) == ["gpt-openai-only"]
    assert len(openai.asked) == 4


async def test_a_catalog_pushed_out_by_others_is_fetched_again_and_still_served() -> None:
    openai: Final = _OpenAI({f"key-{index}": _catalog(_entry(f"gpt-for-{index}")) for index in range(3)})
    source: Final = _source(_release_with(), openai=openai, max_openai_catalogs=2)

    for index in range(3):
        await source.stock("0.170.0", _route(f"key-{index}"))
    served: Final = await source.stock("0.170.0", _route("key-0"))

    assert list(_on_openai(served)) == ["gpt-for-0"]
    assert [key for _, key in openai.asked] == ["key-0", "key-1", "key-2", "key-0"]


_HALF_PAST_THE_DEADLINE: Final = CODEX_CATALOG_RESPONSE_DEADLINE_SECONDS * 1.5


class _SkipsAheadSelector(selectors.DefaultSelector):
    def __init__(self) -> None:
        super().__init__()
        self.now = 0.0

    def select(self, timeout: float | None = None) -> list[tuple[selectors.SelectorKey, int]]:
        ready: Final = super().select(0)
        if not ready and timeout:
            self.now += timeout
        return ready


class _VirtualTimeLoop(asyncio.SelectorEventLoop):
    def __init__(self) -> None:
        self._skips_ahead: Final = _SkipsAheadSelector()
        super().__init__(self._skips_ahead)

    def time(self) -> float:
        return self._skips_ahead.now


def _in_virtual_time(scenario: Callable[[asyncio.AbstractEventLoop], Coroutine[object, object, None]]) -> None:
    loop: Final = _VirtualTimeLoop()
    try:
        loop.run_until_complete(scenario(loop))
    finally:
        loop.close()


def _timed_source(github: _GitHub, openai: _OpenAI, *, github_delay: float, openai_delay: float) -> CodexCatalogSource:
    async def handle(request: httpx.Request) -> httpx.Response:
        on_openai: Final = request.url.host == httpx.URL(CODEX_OPENAI_CATALOG_URL).host
        await asyncio.sleep(openai_delay if on_openai else github_delay)
        return await (openai.handle(request) if on_openai else github.handle(request))

    client: Final = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    return CodexCatalogSource(lambda: client, offline=lambda: False, openai_disabled=lambda: False, clock=_Clock())


def test_a_slow_openai_answer_serves_the_release_by_the_deadline_and_fills_in_for_the_next_listing() -> None:
    async def scenario(loop: asyncio.AbstractEventLoop) -> None:
        openai: Final = _OpenAI({"key-a": _catalog(_entry("gpt-openai-only"))})
        source: Final = _timed_source(
            _release_with(_entry("gpt-release-only")), openai, github_delay=0.0, openai_delay=_HALF_PAST_THE_DEADLINE
        )

        first: Final = await source.stock("0.170.0", _route("key-a"))
        answered_at: Final = loop.time()
        await _refreshed()
        second: Final = await source.stock("0.170.0", _route("key-a"))

        assert answered_at <= CODEX_CATALOG_RESPONSE_DEADLINE_SECONDS
        assert (list(_on_openai(first)), sorted(_on_openai(second))) == (
            ["gpt-release-only"],
            ["gpt-openai-only", "gpt-release-only"],
        )
        assert openai.asked == [("0.170.0", "key-a")]

    _in_virtual_time(scenario)


def test_a_slow_release_serves_the_bundled_catalog_by_the_deadline_and_fills_in_for_the_next_listing() -> None:
    async def scenario(loop: asyncio.AbstractEventLoop) -> None:
        github: Final = _release_with(_entry("gpt-release-only"))
        source: Final = _timed_source(github, _OpenAI({}), github_delay=_HALF_PAST_THE_DEADLINE, openai_delay=0.0)

        first: Final = await source.stock("0.170.0")
        answered_at: Final = loop.time()
        await _refreshed()
        second: Final = await source.stock("0.170.0")

        assert answered_at <= CODEX_CATALOG_RESPONSE_DEADLINE_SECONDS
        assert (first, list(second.models)) == (bundled_codex_stock(), ["gpt-release-only"])
        assert len(github.requested) == 2

    _in_virtual_time(scenario)


def test_a_release_that_lands_after_the_deadline_still_fetches_openais_entries_for_the_next_listing() -> None:
    async def scenario(loop: asyncio.AbstractEventLoop) -> None:
        openai: Final = _OpenAI({"key-a": _catalog(_entry("gpt-openai-only"))})
        source: Final = _timed_source(
            _release_with(_entry("gpt-release-only")),
            openai,
            github_delay=_HALF_PAST_THE_DEADLINE,
            openai_delay=_HALF_PAST_THE_DEADLINE,
        )

        first: Final = await source.stock("0.170.0", _route("key-a"))
        await _refreshed()
        second: Final = await source.stock("0.170.0", _route("key-a"))

        assert first == bundled_codex_stock()
        assert sorted(_on_openai(second)) == ["gpt-openai-only", "gpt-release-only"]
        assert openai.asked == [("0.170.0", "key-a")]

    _in_virtual_time(scenario)


def test_a_listing_answers_by_the_deadline_counted_from_when_it_began() -> None:
    async def scenario(loop: asyncio.AbstractEventLoop) -> None:
        source: Final = _timed_source(
            _release_with(_entry("gpt-release-only")),
            _OpenAI({"key-a": _catalog(_entry("gpt-openai-only"))}),
            github_delay=0.0,
            openai_delay=_HALF_PAST_THE_DEADLINE,
        )
        began: Final = loop.time()
        await asyncio.sleep(CODEX_CATALOG_RESPONSE_DEADLINE_SECONDS / 2)

        stock: Final = await source.stock("0.170.0", _route("key-a"), started=began)

        assert loop.time() <= began + CODEX_CATALOG_RESPONSE_DEADLINE_SECONDS
        assert list(_on_openai(stock)) == ["gpt-release-only"]

    _in_virtual_time(scenario)


@pytest.mark.parametrize(
    ("github_delay", "first_listing"),
    [(CODEX_RELEASE_MIN_WAIT_SECONDS / 2, ["gpt-release-only"]), (CODEX_RELEASE_MIN_WAIT_SECONDS * 1.5, None)],
    ids=["release-within-the-wait", "release-past-the-wait"],
)
def test_a_listing_whose_own_work_used_up_the_deadline_still_waits_for_github_from_when_it_is_asked(
    github_delay: float, first_listing: list[str] | None
) -> None:
    async def scenario(loop: asyncio.AbstractEventLoop) -> None:
        source: Final = _timed_source(
            _release_with(_entry("gpt-release-only")),
            _OpenAI({"key-a": _catalog(_entry("gpt-openai-only"))}),
            github_delay=github_delay,
            openai_delay=_HALF_PAST_THE_DEADLINE,
        )
        began: Final = loop.time()
        await asyncio.sleep(CODEX_CATALOG_RESPONSE_DEADLINE_SECONDS + 1)
        asked_at: Final = loop.time()

        first: Final = await source.stock("0.170.0", _route("key-a"), started=began)
        answered_at: Final = loop.time()
        await _refreshed()
        second: Final = await source.stock("0.170.0", _route("key-a"))

        assert answered_at <= asked_at + CODEX_RELEASE_MIN_WAIT_SECONDS
        assert (list(_on_openai(first)) if first_listing else first) == (first_listing or bundled_codex_stock())
        assert sorted(_on_openai(second)) == ["gpt-openai-only", "gpt-release-only"]

    _in_virtual_time(scenario)


def test_a_release_slower_than_the_minimum_wait_is_still_served_within_the_deadline() -> None:
    async def scenario(loop: asyncio.AbstractEventLoop) -> None:
        source: Final = _timed_source(
            _release_with(_entry("gpt-release-only")),
            _OpenAI({}),
            github_delay=(CODEX_RELEASE_MIN_WAIT_SECONDS + CODEX_CATALOG_RESPONSE_DEADLINE_SECONDS) / 2,
            openai_delay=0.0,
        )

        stock: Final = await source.stock("0.170.0")

        assert list(stock.models) == ["gpt-release-only"]

    _in_virtual_time(scenario)


@pytest.mark.parametrize(
    ("openai_disabled", "reader_env"),
    [(None, "true"), (None, " TRUE "), (lambda: True, None)],
    ids=["env-var", "env-var-padded", "injected"],
)
async def test_turning_the_openai_catalog_off_never_sends_a_key_to_openai(
    monkeypatch: pytest.MonkeyPatch, openai_disabled: Callable[[], bool] | None, reader_env: str | None
) -> None:
    if reader_env is not None:
        monkeypatch.setenv("LITELLM_DISABLE_CODEX_OPENAI_CATALOG", reader_env)
    github: Final = _release_with(_entry("gpt-release-only"))
    openai: Final = _OpenAI({"key-a": _catalog(_entry("gpt-openai-only"))})
    client: Final = httpx.AsyncClient(transport=_both(github, openai))
    source: Final = (
        CodexCatalogSource(lambda: client, offline=lambda: False, clock=_Clock())
        if openai_disabled is None
        else CodexCatalogSource(lambda: client, offline=lambda: False, openai_disabled=openai_disabled, clock=_Clock())
    )

    stock: Final = await source.stock("0.170.0", _route("key-a"))

    assert (list(_on_openai(stock)), openai.asked) == (["gpt-release-only"], [])


@pytest.mark.parametrize(
    "openai",
    [
        _OpenAI({}),
        _OpenAI({}, fail=_unreachable),
        _OpenAI({"key-a": b"<html>Just a moment...</html>"}),
        _OpenAI({"key-a": _catalog({"slug": "gpt-missing-fields"})}),
    ],
    ids=["rejected-key", "unreachable", "challenge-page", "entry-missing-fields"],
)
async def test_a_failed_openai_fetch_serves_the_release_catalog_and_waits_out_the_failure(openai: _OpenAI) -> None:
    clock: Final = _Clock()
    source: Final = _source(_release_with(_entry("gpt-release-only")), clock, openai=openai)

    first: Final = await source.stock("0.170.0", _route("key-a"))
    clock.now = _TTL - 1
    await source.stock("0.170.0", _route("key-a"))
    asked_within_ttl: Final = len(openai.asked)
    clock.now = _TTL + 1
    await source.stock("0.170.0", _route("key-a"))

    assert list(_on_openai(first)) == ["gpt-release-only"]
    assert (asked_within_ttl, len(openai.asked)) == (1, 2)


async def test_openais_catalog_is_refreshed_while_the_previous_one_is_still_served() -> None:
    clock: Final = _Clock()
    openai: Final = _OpenAI({"key-a": _catalog(_entry("gpt-first"))})
    source: Final = _source(_release_with(), clock, openai=openai, openai_refresh=_TTL)

    first: Final = await source.stock("0.170.0", _route("key-a"))
    openai.catalogs["key-a"] = _catalog(_entry("gpt-second"))
    clock.now = _TTL - 1
    before_refresh: Final = await source.stock("0.170.0", _route("key-a"))
    clock.now = _TTL + 1
    while_refreshing: Final = await source.stock("0.170.0", _route("key-a"))
    await _refreshed()
    refreshed: Final = await source.stock("0.170.0", _route("key-a"))

    assert [list(_on_openai(stock)) for stock in (first, before_refresh, while_refreshing, refreshed)] == [
        ["gpt-first"],
        ["gpt-first"],
        ["gpt-first"],
        ["gpt-second"],
    ]
    assert len(openai.asked) == 2


async def test_a_failed_refresh_keeps_the_previous_openai_catalog_until_the_failure_expires() -> None:
    clock: Final = _Clock()
    openai: Final = _OpenAI({"key-a": _catalog(_entry("gpt-first"))})
    source: Final = _source(_release_with(), clock, openai=openai, failure_ttl=_TTL, openai_refresh=_TTL)
    await source.stock("0.170.0", _route("key-a"))
    openai.catalogs.clear()

    clock.now = _TTL + 1
    await source.stock("0.170.0", _route("key-a"))
    await _refreshed()
    after_failed_refresh: Final = await source.stock("0.170.0", _route("key-a"))
    asked_after_failure: Final = len(openai.asked)
    clock.now = 2 * _TTL
    await source.stock("0.170.0", _route("key-a"))
    clock.now = 2 * _TTL + 2
    await source.stock("0.170.0", _route("key-a"))
    await _refreshed()

    assert list(_on_openai(after_failed_refresh)) == ["gpt-first"]
    assert (asked_after_failure, len(openai.asked)) == (2, 3)


async def test_only_an_exact_copy_of_the_instructions_template_is_dropped_from_openais_entries() -> None:
    template: Final = {"instructions_template": "You are Codex, {{ personality }}"}
    openai: Final = _OpenAI(
        {
            "key-a": _catalog(
                _entry("gpt-copy", base_instructions=template["instructions_template"], model_messages=template),
                _entry("gpt-own-prompt", base_instructions="Own prompt", model_messages=template),
                _entry("gpt-no-template", base_instructions="Only prompt"),
            )
        }
    )

    stock: Final = await _source(_release_with(), openai=openai).stock("0.170.0", _route("key-a"))
    served: Final = {slug: model.model_dump(exclude_unset=True) for slug, model in _on_openai(stock).items()}

    assert {slug: entry.get("base_instructions") for slug, entry in served.items()} == {
        "gpt-copy": None,
        "gpt-own-prompt": "Own prompt",
        "gpt-no-template": "Only prompt",
    }
    assert served["gpt-copy"]["model_messages"] == template
    assert served["gpt-copy"]["display_name"] == bundled_codex_models()["gpt-5.5"].display_name


@pytest.fixture
def openai_call_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_BASE", "USE_LITELLM_PROXY"):
        monkeypatch.delenv(name, raising=False)
    for name in ("api_key", "openai_key", "api_base"):
        monkeypatch.setattr(litellm, name, None)
    monkeypatch.setattr(litellm, "use_litellm_proxy", False)
    monkeypatch.setattr(litellm, "credential_list", [])


def _router_with(*litellm_params: Mapping[str, str | bool]) -> litellm.Router:
    return litellm.Router(
        model_list=[
            {"model_name": f"catalog-model-{index}", "litellm_params": dict(params)}
            for index, params in enumerate(litellm_params)
        ]
    )


def _listed(count: int, start: int = 0) -> list[tuple[str, str]]:
    return [(f"catalog-model-{index}", f"catalog-model-{index}") for index in range(start, count)]


def _keys(llm_router: litellm.Router | None, entries: list[tuple[str, str]]) -> Mapping[str, str]:
    return dict(codex_catalog_openai_keys(llm_router, entries, None))


@pytest.mark.usefixtures("openai_call_defaults")
def test_only_models_whose_every_deployment_goes_to_openai_take_openais_entries() -> None:
    foreign: Final = {"api_key": "key-foreign", "api_base": "https://inference.internal.example/v1"}
    router: Final = litellm.Router(
        model_list=[
            {"model_name": "foreign-sol", "litellm_params": {"model": "openai/gpt-6.2-sol", **foreign}},
            {"model_name": "mixed-sol", "litellm_params": {"model": "openai/gpt-6.2-sol", "api_key": "key-mixed"}},
            {"model_name": "mixed-sol", "litellm_params": {"model": "openai/gpt-6.2-sol", **foreign}},
            {"model_name": "gpt-6.2-sol", "litellm_params": {"model": "openai/gpt-6.2-sol", "api_key": "key-openai"}},
            {"model_name": "gpt-5.5", "litellm_params": {"model": "openai/gpt-5.5", "api_key": "key-second"}},
        ]
    )
    listed: Final = [(name, name) for name in ("foreign-sol", "mixed-sol", "gpt-6.2-sol", "gpt-5.5")]

    assert _keys(router, listed) == {"gpt-6.2-sol": "key-openai", "gpt-5.5": "key-second"}
    assert _keys(router, listed[:2]) == {}


@pytest.mark.usefixtures("openai_call_defaults")
def test_each_model_takes_its_own_deployments_key_and_the_environments_only_when_keyless(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "key-from-env")
    monkeypatch.setenv("CATALOG_OPENAI_KEY", "key-from-secret-ref")
    router: Final = _router_with(
        {"model": "anthropic/claude-sonnet-4-5", "api_key": "key-ant-not-openai"},
        {"model": "openai/gpt-5.5", "api_key": "os.environ/CATALOG_OPENAI_KEY"},
        {"model": "openai/gpt-5.5", "api_key": "key-second-openai"},
        {"model": "openai/gpt-5.5"},
    )

    assert _keys(router, _listed(4)) == {
        "catalog-model-1": "key-from-secret-ref",
        "catalog-model-2": "key-second-openai",
        "catalog-model-3": "key-from-env",
    }
    assert _keys(router, _listed(4)[::-1]) == _keys(router, _listed(4))
    assert _keys(None, _listed(4)) == {}


@pytest.mark.usefixtures("openai_call_defaults")
def test_a_model_reached_through_an_alias_or_a_wildcard_route_takes_the_key_its_requests_send() -> None:
    router: Final = litellm.Router(
        model_list=[
            {"model_name": "gpt-6.2-sol", "litellm_params": {"model": "openai/gpt-6.2-sol", "api_key": "key-sol"}},
            {"model_name": "openai/*", "litellm_params": {"model": "openai/*", "api_key": "key-wildcard"}},
            {
                "model_name": "internal/*",
                "litellm_params": {
                    "model": "openai/*",
                    "api_key": "key-internal",
                    "api_base": "https://inference.internal.example/v1",
                },
            },
        ],
        model_group_alias={"codex-sol": "gpt-6.2-sol"},
    )
    listed: Final = [(name, name) for name in ("codex-sol", "openai/gpt-6.2-sol", "internal/gpt-6.2-sol")]

    assert _keys(router, listed) == {"codex-sol": "key-sol", "openai/gpt-6.2-sol": "key-wildcard"}


@pytest.mark.usefixtures("openai_call_defaults")
def test_a_keyless_deployment_sends_the_global_key_the_call_path_would(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "key-from-env")
    monkeypatch.setattr(litellm, "openai_key", "key-litellm-openai-key")
    router: Final = _router_with({"model": "openai/gpt-5.5"})

    assert _keys(router, _listed(1)) == {"catalog-model-0": "key-litellm-openai-key"}


@pytest.mark.usefixtures("openai_call_defaults")
def test_a_bare_openai_model_name_supplies_its_key_and_a_bare_name_of_another_provider_does_not() -> None:
    router: Final = _router_with(
        {"model": "claude-sonnet-4-5", "api_key": "key-ant-bare-alias"},
        {"model": "gpt-5.5", "custom_llm_provider": "azure", "api_key": "key-azure-bare"},
        {"model": "gpt-5.5", "api_key": "key-bare-openai"},
    )

    assert _keys(router, _listed(3)) == {"catalog-model-2": "key-bare-openai"}


@pytest.mark.usefixtures("openai_call_defaults")
def test_a_model_whose_prefix_routes_it_to_another_provider_keeps_its_key_despite_an_openai_provider() -> None:
    router: Final = _router_with(
        {"model": f"cohere/{min(litellm.cohere_chat_models)}", "custom_llm_provider": "openai", "api_key": "key-cohere"},
        {"model": "anthropic/claude-2", "custom_llm_provider": "openai", "api_key": "key-anthropic-text"},
        {"model": "gpt-5.5", "custom_llm_provider": "openai", "api_key": "key-bare-openai"},
        {"model": "openai/gpt-5.5", "custom_llm_provider": "openai", "api_key": "key-prefixed-openai"},
    )

    assert _keys(router, _listed(4)) == {
        "catalog-model-2": "key-bare-openai",
        "catalog-model-3": "key-prefixed-openai",
    }


@pytest.mark.usefixtures("openai_call_defaults")
def test_a_key_for_another_server_or_a_redirected_environment_never_goes_to_openai(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "https://llm-gateway.internal.example/v1")
    router: Final = _router_with(
        {
            "model": "openai/local-llama",
            "api_key": "key-internal-server",
            "api_base": "https://inference.internal.example/v1",
        },
        {"model": "openai/gpt-5.5", "api_key": "key-through-the-gateway"},
        {"model": "openai/gpt-5.5", "api_key": "key-eu-openai", "api_base": "https://eu.api.openai.com/v1"},
        {"model": "openai/gpt-5.5", "api_key": "key-unparseable-base", "api_base": "https://[my-vllm]:8000/v1"},
        {"model": "openai/gpt-5.5", "api_key": "key-real-openai", "api_base": "https://api.openai.com/v1"},
    )

    assert _keys(router, _listed(5)) == {"catalog-model-4": "key-real-openai"}
    monkeypatch.delenv("OPENAI_BASE_URL")
    monkeypatch.setattr(litellm, "api_base", "https://llm-gateway.internal.example/v1")
    assert _keys(router, _listed(2)) == {}
    monkeypatch.setattr(litellm, "api_base", None)
    assert _keys(router, _listed(2)) == {"catalog-model-1": "key-through-the-gateway"}


@pytest.mark.usefixtures("openai_call_defaults")
def test_the_routers_default_params_override_the_deployments_like_they_do_on_the_call() -> None:
    def keys_with(defaults: Mapping[str, str | bool]) -> Mapping[str, str]:
        router: Final = litellm.Router(
            model_list=[{"model_name": "gpt-5.5", "litellm_params": {"model": "openai/gpt-5.5", "api_key": "key-own"}}],
            default_litellm_params=defaults,
        )
        return _keys(router, [("gpt-5.5", "gpt-5.5")])

    assert keys_with({"api_base": "https://llm-gateway.internal.example/v1"}) == {}
    assert keys_with({"use_litellm_proxy": True}) == {}
    assert keys_with({"model": "anthropic/claude-sonnet-4-5"}) == {"gpt-5.5": "key-own"}
    assert keys_with({"api_key": "key-router-default"}) == {"gpt-5.5": "key-router-default"}


@pytest.mark.usefixtures("openai_call_defaults")
def test_a_listing_never_logs_in_to_a_provider_that_authenticates_on_lookup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path / "copilot"))
    monkeypatch.setenv("CHATGPT_TOKEN_DIR", str(tmp_path / "chatgpt"))
    router: Final = _router_with({"model": "github_copilot/gpt-5.5"}, {"model": "chatgpt/gpt-5.5"})

    assert _keys(router, _listed(2)) == {}
    assert list(tmp_path.iterdir()) == []


def _fedramp_key(account: str, name: str) -> str:
    return f"sk-{account}-fedramp-{name}"


@pytest.mark.usefixtures("openai_call_defaults")
def test_a_fedramp_or_oidc_key_never_goes_to_openais_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", _fedramp_key("proj", "from-env"))
    monkeypatch.setenv("CATALOG_OIDC_KEY", "key-behind-the-reference")
    router: Final = _router_with(
        {"model": "openai/gpt-5.5", "api_key": _fedramp_key("proj", "own")},
        {"model": "openai/gpt-5.5", "api_key": _fedramp_key("svcacct", "own")},
        {"model": "openai/gpt-5.5"},
        {"model": "openai/gpt-5.5", "api_key": "oidc/env/CATALOG_OIDC_KEY"},
        {"model": "openai/gpt-5.5", "api_key": "key-commercial"},
    )

    assert _keys(router, _listed(5)) == {"catalog-model-4": "key-commercial"}


@pytest.mark.usefixtures("openai_call_defaults")
def test_a_named_credential_fills_only_what_the_deployment_leaves_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="internal-server",
                credential_values={"api_key": "key-internal", "api_base": "https://inference.internal.example/v1"},
                credential_info={},
            ),
            CredentialItem(
                credential_name="openai-org", credential_values={"api_key": "key-org-credential"}, credential_info={}
            ),
        ],
    )
    router: Final = _router_with(
        {"model": "openai/gpt-5.5", "api_key": "key-base-url", "base_url": "https://inference.internal.example/v1"},
        {"model": "openai/gpt-5.5", "litellm_credential_name": "internal-server"},
        {"model": "openai/gpt-5.5", "api_key": "key-own-key", "litellm_credential_name": "internal-server"},
        {"model": "openai/gpt-5.5", "api_key": "key-own-over-org", "litellm_credential_name": "openai-org"},
        {"model": "openai/gpt-5.5", "litellm_credential_name": "openai-org"},
    )

    assert _keys(router, _listed(5)) == {
        "catalog-model-3": "key-own-over-org",
        "catalog-model-4": "key-org-credential",
    }


@pytest.mark.usefixtures("openai_call_defaults")
def test_a_deployment_sent_through_a_litellm_proxy_keeps_its_key_from_openai(monkeypatch: pytest.MonkeyPatch) -> None:
    router: Final = _router_with(
        {"model": "openai/gpt-5.5", "api_key": "key-downstream-proxy", "use_litellm_proxy": True},
        {"model": "openai/gpt-5.5", "api_key": "key-plain-openai"},
    )

    assert _keys(router, _listed(2)) == {"catalog-model-1": "key-plain-openai"}
    monkeypatch.setattr(litellm, "use_litellm_proxy", True)
    assert _keys(router, _listed(2)) == {}
    monkeypatch.setattr(litellm, "use_litellm_proxy", False)
    monkeypatch.setenv("USE_LITELLM_PROXY", "True")
    assert _keys(router, _listed(2)) == {}


class _RecordingSecretManager(CustomSecretManager):
    def __init__(self) -> None:
        super().__init__(secret_manager_name="recording")
        self.read: list[str] = []
        self.answering: Final = threading.Event()
        self.answering.set()

    async def async_read_secret(
        self, secret_name: str, optional_params: dict[str, object] | None = None, timeout: float | None = None
    ) -> str | None:
        self.read.append(secret_name)
        return None

    def sync_read_secret(
        self, secret_name: str, optional_params: dict[str, object] | None = None, timeout: float | None = None
    ) -> str | None:
        self.answering.wait()
        self.read.append(secret_name)
        return None


def _record_secret_reads(monkeypatch: pytest.MonkeyPatch) -> _RecordingSecretManager:
    manager: Final = _RecordingSecretManager()
    monkeypatch.setattr(litellm, "secret_manager_client", manager)
    monkeypatch.setattr(litellm, "_key_management_system", KeyManagementSystem.CUSTOM)
    monkeypatch.setattr(litellm, "_key_management_settings", KeyManagementSettings(access_mode="read_only"))
    return manager


_GLOBAL_OPENAI_SETTINGS: Final = ("OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENAI_API_KEY", "USE_LITELLM_PROXY")


@pytest.mark.usefixtures("openai_call_defaults")
def test_a_listing_asks_the_secret_manager_for_each_global_call_setting_at_most_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    router: Final = _router_with(*({"model": "openai/gpt-5.5"} for _ in range(5)))
    secret_manager: Final = _record_secret_reads(monkeypatch)

    _keys(router, _listed(5))

    assert {name: secret_manager.read.count(name) for name in _GLOBAL_OPENAI_SETTINGS} == dict.fromkeys(
        _GLOBAL_OPENAI_SETTINGS, 1
    )


def _rows(count: int) -> list[ModelInfoResponse]:
    return [
        {"id": public_id, "object": "model", "created": 0, "owned_by": "openai"} for public_id, _ in _listed(count)
    ]


@pytest.mark.usefixtures("openai_call_defaults")
@pytest.mark.parametrize(("offline", "openai_disabled"), [(False, True), (True, False)], ids=["openai-off", "offline"])
async def test_a_listing_that_never_asks_openai_never_reads_its_deployments_settings(
    monkeypatch: pytest.MonkeyPatch, offline: bool, openai_disabled: bool
) -> None:
    client: Final = httpx.AsyncClient(transport=_both(_release_with(), _OpenAI({})))
    source: Final = CodexCatalogSource(
        lambda: client, offline=lambda: offline, openai_disabled=lambda: openai_disabled, clock=_Clock()
    )
    router: Final = _router_with(*({"model": "openai/gpt-5.5"} for _ in range(3)))
    secret_manager: Final = _record_secret_reads(monkeypatch)

    await source.listing_stock(
        "0.170.0", router, _rows(3), _listed(3), None, started=asyncio.get_running_loop().time()
    )

    assert secret_manager.read == []


@pytest.mark.usefixtures("openai_call_defaults")
async def test_a_slow_secret_manager_never_holds_a_listing_past_its_deadline_and_openai_fills_in_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    openai: Final = _OpenAI({"key-a": _catalog(_entry("gpt-openai-only"))})
    client: Final = httpx.AsyncClient(transport=_both(_release_with(_entry("gpt-release-only")), openai))
    source: Final = CodexCatalogSource(lambda: client, offline=lambda: False, openai_disabled=lambda: False, clock=_Clock())
    router: Final = _router_with({"model": "openai/gpt-5.5", "api_key": "key-a"})
    secret_manager: Final = _record_secret_reads(monkeypatch)
    loop: Final = asyncio.get_running_loop()
    secret_manager.answering.clear()
    try:
        first: Final = await asyncio.wait_for(
            source.listing_stock(
                "0.170.0",
                router,
                _rows(1),
                _listed(1),
                None,
                started=loop.time() - CODEX_CATALOG_RESPONSE_DEADLINE_SECONDS,
            ),
            timeout=CODEX_RELEASE_MIN_WAIT_SECONDS,
        )
    finally:
        secret_manager.answering.set()
    await _refreshed()
    asked_by_then: Final = list(openai.asked)
    second: Final = await source.listing_stock("0.170.0", router, _rows(1), _listed(1), None, started=loop.time())

    assert (list(first.models), dict(first.models_by_id)) == (["gpt-release-only"], {})
    assert asked_by_then == openai.asked == [("0.170.0", "key-a")]
    assert sorted(second.models_by_id["catalog-model-0"]) == ["gpt-openai-only", "gpt-release-only"]
