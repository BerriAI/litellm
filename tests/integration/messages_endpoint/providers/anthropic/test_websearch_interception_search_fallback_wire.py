import json
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import httpx
import pytest
import yaml
from integration._support.client import Gateway, eventually
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, Wire, wire_server

_QUERY: Final = "which search tool answered"
_OBJECTIVE: Final = "find which search tool answered"
_KEYWORD_QUERIES: Final = ("search tool", "answered")
_BACKUP_RESULT_TEXT: Final = "Title: Backup result\nURL: https://backup.invalid/a\nSnippet: backup snippet"
_FINAL_BLOCK: Final = {"type": "text", "text": "answered after the search"}
_BEDROCK_MODEL: Final = "us.anthropic.claude-haiku-4-5-20251001-v1:0"


@dataclass(frozen=True, slots=True)
class _Rig:
    proxy: Gateway
    wire: Wire
    primary: str
    backup: str
    model: str

    def ask(self, key: str | None = None) -> httpx.Response:
        return self.proxy.request(
            "POST",
            "/v1/messages",
            {
                "model": self.model,
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "search control"}],
                "tools": [{"type": "web_search_20250305", "name": "web_search"}],
            },
            key=key,
        )

    def search_targets(self) -> tuple[str, ...]:
        return tuple(
            "/" + request.target.split("/")[1]
            for request in self.wire.drain()
            if request.target.startswith(("/primary", "/backup"))
        )


def _content_blocks(body: Mapping[str, object]) -> Iterator[Mapping[str, object]]:
    for message in body["messages"]:
        if isinstance(message["content"], list):
            yield from message["content"]


def _tool_results(body: Mapping[str, object]) -> list[object]:
    return [block["content"] for block in _content_blocks(body) if block["type"] == "tool_result"]


def _model_reply(body: Mapping[str, object], tool_input: Mapping[str, object], seen_results: list[object]) -> Reply:
    results: Final = _tool_results(body)
    seen_results.extend(results)
    content: Final = (
        [_FINAL_BLOCK]
        if results
        else [{"type": "tool_use", "id": "toolu_fallback", "name": "litellm_web_search", "input": dict(tool_input)}]
    )
    return Reply(
        body=json.dumps(
            {
                "id": "msg_" + uuid.uuid4().hex,
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5-20250929",
                "content": content,
                "stop_reason": "end_turn" if results else "tool_use",
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 4},
            }
        ).encode()
    )


def _backup_reply(request: Request) -> Reply:
    assert request.headers["authorization"] == "Bearer synthetic-backup-key", request.headers
    return Reply(
        body=json.dumps(
            {
                "query": _QUERY,
                "results": [{"title": "Backup result", "url": "https://backup.invalid/a", "content": "backup snippet"}],
            }
        ).encode()
    )


@contextmanager
def _fallback_rig(
    gateway: Gateway,
    tmp_path: Path,
    *,
    provider: str = "anthropic",
    primary_provider: str = "tavily",
    tool_input: Mapping[str, object] | None = None,
    primary_reply: Callable[[Request], Reply] = lambda _: Reply(status=429, body=b'{"detail":"rate limited"}'),
    backup_requests: list[dict[str, object]] | None = None,
    tool_results: list[object] | None = None,
) -> Iterator[_Rig]:
    primary: Final = "search-primary-" + uuid.uuid4().hex
    backup: Final = "search-backup-" + uuid.uuid4().hex
    seen_results: Final = [] if tool_results is None else tool_results

    def respond(request: Request) -> Reply:
        if request.target.startswith("/primary"):
            return primary_reply(request)
        if request.target.startswith("/backup"):
            if backup_requests is not None:
                backup_requests.append(json.loads(request.body))
            return _backup_reply(request)
        return _model_reply(json.loads(request.body), tool_input or {"query": _QUERY}, seen_results)

    with wire_server(respond) as wire:
        config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
        config["search_tools"] = [
            {
                "search_tool_name": primary,
                "litellm_params": {
                    "search_provider": primary_provider,
                    "api_key": "synthetic-primary-key",
                    "api_base": wire.url + "/primary",
                },
            },
            {
                "search_tool_name": backup,
                "litellm_params": {
                    "search_provider": "tavily",
                    "api_key": "synthetic-backup-key",
                    "api_base": wire.url + "/backup",
                },
            },
        ]
        config["router_settings"] = {**config.get("router_settings", {}), "fallbacks": [{primary: [backup]}]}
        config["litellm_settings"].update(
            {
                "callbacks": ["websearch_interception"],
                "websearch_interception_params": {
                    "enabled": True,
                    "enabled_providers": [provider],
                    "search_tool_name": primary,
                },
            }
        )
        path: Final = tmp_path / "websearch-fallback.yaml"
        path.write_text(yaml.safe_dump(config))
        with (
            owned_proxy(gateway, tmp_path, {"ANTHROPIC_API_BASE": wire.url}, config=path) as proxy,
            proxy.scenario() as scenario,
        ):
            model: Final = (
                scenario.model(
                    model=f"bedrock/{_BEDROCK_MODEL}",
                    api_key="synthetic-bedrock-token",
                    api_base=wire.url,
                    aws_region_name="us-east-1",
                    aws_bedrock_runtime_endpoint=wire.url,
                )
                if provider == "bedrock"
                else scenario.model(
                    model="anthropic/claude-sonnet-4-5-20250929", api_base=wire.url, api_key="synthetic-anthropic-key"
                )
            )
            yield _Rig(proxy=proxy, wire=wire, primary=primary, backup=backup, model=model)


@pytest.mark.parametrize("provider", ["anthropic", "bedrock"])
def test_intercepted_web_search_falls_back_to_the_router_fallback_search_tool_when_the_primary_is_rate_limited(
    gateway: Gateway, tmp_path: Path, provider: str
) -> None:
    tool_results: Final[list[object]] = []
    with _fallback_rig(gateway, tmp_path, provider=provider, tool_results=tool_results) as rig:
        direct: Final = rig.proxy.request("POST", f"/v1/search/{rig.primary}", {"query": _QUERY})
        assert direct.status_code == 200, direct.text
        assert rig.search_targets() == ("/primary", "/backup"), "the rig's fallback must serve /v1/search first"

        response: Final = rig.ask()
        assert response.status_code == 200, response.text
        assert response.json()["content"][-1] == _FINAL_BLOCK, response.text
        assert tool_results == [_BACKUP_RESULT_TEXT], tool_results
        assert rig.search_targets() == ("/primary", "/backup")


def test_intercepted_web_search_bills_the_fallback_search_tool_that_answered(gateway: Gateway, tmp_path: Path) -> None:
    with _fallback_rig(gateway, tmp_path) as rig:
        response: Final = rig.ask()
        assert response.status_code == 200, response.text
        rows: Final = eventually(
            lambda: rig.proxy.rows(
                'SELECT model_group, status, session_id FROM "LiteLLM_SpendLogs" WHERE model_group = ANY(%s)',
                ([rig.primary, rig.backup, rig.model],),
            ),
            lambda found: (
                {rig.backup, rig.model} <= {row["model_group"] for row in found if row["status"] == "success"}
            ),
            seconds=70,
            return_last_on_timeout=True,
        )
        succeeded: Final = [(row["model_group"], row["session_id"]) for row in rows if row["status"] == "success"]
        searches: Final = [session for group, session in succeeded if group != rig.model]
        assert [group for group, _ in succeeded if group != rig.model] == [rig.backup], rows
        assert searches[0] and searches[0] in [session for group, session in succeeded if group == rig.model], rows


def test_intercepted_web_search_skips_a_fallback_search_tool_the_key_may_not_use(
    gateway: Gateway, tmp_path: Path
) -> None:
    tool_results: Final[list[object]] = []
    with _fallback_rig(gateway, tmp_path, tool_results=tool_results) as rig, rig.proxy.scenario() as scenario:
        primary_only: Final = scenario.key(object_permission={"search_tools": [rig.primary]})
        both: Final = scenario.key(object_permission={"search_tools": [rig.primary, rig.backup]})

        allowed: Final = rig.ask(key=both)
        assert allowed.status_code == 200, allowed.text
        assert rig.search_targets() == ("/primary", "/backup")
        assert tool_results == [_BACKUP_RESULT_TEXT], tool_results

        denied: Final = rig.ask(key=primary_only)
        assert denied.status_code == 200, denied.text
        assert rig.search_targets() == ("/primary",)
        assert denied.json()["content"][-1]["content"]["type"] == "web_search_tool_result_error", denied.text
        assert tool_results == [_BACKUP_RESULT_TEXT], tool_results


def test_intercepted_web_search_sends_the_fallback_provider_its_own_query_shape(
    gateway: Gateway, tmp_path: Path
) -> None:
    backup_requests: Final[list[dict[str, object]]] = []
    rich_input: Final = {"query": _QUERY, "objective": _OBJECTIVE, "search_queries": list(_KEYWORD_QUERIES)}
    with _fallback_rig(
        gateway, tmp_path, primary_provider="parallel_ai", tool_input=rich_input, backup_requests=backup_requests
    ) as rig:
        response: Final = rig.ask()
        assert response.status_code == 200, response.text
        assert response.json()["content"][-1] == _FINAL_BLOCK, response.text
        assert rig.search_targets() == ("/primary", "/backup")
        assert [request["query"] for request in backup_requests] == [_QUERY], backup_requests
        assert not {"objective", "search_queries"} & set(backup_requests[0]), backup_requests


def test_intercepted_web_search_keeps_using_the_primary_search_tool_while_it_answers(
    gateway: Gateway, tmp_path: Path
) -> None:
    def primary_answers(request: Request) -> Reply:
        assert request.headers["authorization"] == "Bearer synthetic-primary-key", request.headers
        return Reply(body=json.dumps({"query": _QUERY, "results": []}).encode())

    with _fallback_rig(gateway, tmp_path, primary_reply=primary_answers) as rig:
        response: Final = rig.ask()
        assert response.status_code == 200, response.text
        assert rig.search_targets() == ("/primary",)
