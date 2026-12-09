import asyncio
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import httpx
import pytest
import respx
from click.testing import CliRunner
from pydantic import TypeAdapter, ValidationError

import litellm
from litellm.agent_config import AgentConfig, AgentConfigError, AgentPrompt
from litellm.cli.agent_prompts import prompts

_URL: Final = "https://gateway.example/lens/agents/config"
_REVISION: Final = {
    "id": "agent-config/team/agent",
    "agent": "support/eu",
    "version": 3,
    "author": "editor",
    "created_at": "2026-01-01T00:00:00Z",
    "message": "Tune support",
    "config": {
        "model": "chat",
        "params": {"temperature": 0.2, "max_tokens": 128},
        "prompts": {
            "system": {
                "template": "{{name}} {{ count }} {{ratio}} {{enabled}} {{locale}}",
                "variables": {
                    "name": {"type": "str"},
                    "count": {"type": "int"},
                    "ratio": {"type": "float"},
                    "enabled": {"type": "bool"},
                    "locale": {"type": "enum", "values": ["es", "en"]},
                },
            },
        },
    },
}
_VALUES: Final = {"name": "Banco {{count}}", "count": 2, "ratio": 0.5, "enabled": False, "locale": "es"}


@pytest.fixture
def configure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_PROXY_API_BASE", "https://gateway.example/v1/")
    monkeypatch.setenv("LITELLM_PROXY_API_KEY", "<API_KEY>")


@pytest.fixture
def transport():
    with respx.mock(base_url="https://gateway.example") as mock:
        yield mock


def test_fetch_and_render_typed_gateway_revision(configure: None, transport: respx.MockRouter) -> None:
    route = transport.get("/lens/agents/config", params={"agent": "support/eu", "label": "production"}).respond(
        json=_REVISION
    )

    config = litellm.get_agent_config("support/eu")

    assert isinstance(config, AgentConfig)
    assert (config.model, config.params.max_tokens, config.version) == ("chat", 128, 3)
    assert config.metadata == {"lens.config.id": "agent-config/team/agent", "lens.config.version": 3}
    assert config.prompt("system").render(**_VALUES) == "Banco {{count}} 2 0.5 false es"
    assert config.completion_kwargs(**_VALUES) == {
        "model": "chat",
        "messages": [{"role": "system", "content": "Banco {{count}} 2 0.5 false es"}],
        "metadata": config.metadata,
        "temperature": 0.2,
        "max_tokens": 128,
    }
    assert route.calls.last.request.headers["authorization"] == "Bearer <API_KEY>"


def test_reads_standalone_prompt_by_name(configure: None, transport: respx.MockRouter) -> None:
    route = transport.get("/lens/agents/config", params={"name": "order-status", "label": "production"}).respond(
        json={**_REVISION, "agent": "order-status", "name": "order-status"}
    )

    config = litellm.get_agent_config(name="order-status")

    assert (config.name, config.linked_agent, config.version) == ("order-status", None, 3)
    assert route.called


@pytest.mark.asyncio
async def test_explicit_version_selects_version_not_label(configure: None, transport: respx.MockRouter) -> None:
    transport.get("/lens/agents/config", params={"agent": "support/eu", "version": "3"}).respond(json=_REVISION)

    config = await litellm.aget_agent_config("support/eu", version=3)

    assert config.version == 3


@dataclass
class Clock:
    now: float = 100.0

    def monotonic(self) -> float:
        return self.now


def test_cache_copies_configs_expires_and_is_scoped_to_key(
    configure: None, transport: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = Clock()
    monkeypatch.setattr("litellm.agent_config.time", clock)
    route = transport.get("/lens/agents/config").mock(
        side_effect=[
            httpx.Response(200, json=_REVISION),
            httpx.Response(403),
            httpx.Response(200, json=_REVISION | {"version": 4}),
        ]
    )
    config = litellm.get_agent_config("support/eu", api_key="first")
    config.params.max_tokens = 256

    assert litellm.get_agent_config("support/eu", api_key="first").params.max_tokens == 128
    with pytest.raises(AgentConfigError, match="403"):
        litellm.get_agent_config("support/eu", api_key="second")
    clock.now += 5
    assert litellm.get_agent_config("support/eu", api_key="first").version == 4
    assert route.call_count == 3


@pytest.mark.asyncio
async def test_refresh_bypasses_cache_and_fallback_never_masks_authorization(
    configure: None, transport: respx.MockRouter
) -> None:
    route = transport.get("/lens/agents/config").mock(
        side_effect=[
            httpx.Response(200, json=_REVISION),
            httpx.Response(200, json=_REVISION | {"version": 2}),
            httpx.Response(503),
            httpx.Response(403, json={"detail": "No access to this team"}),
        ]
    )
    assert litellm.get_agent_config(name="support").version == 3
    assert (await litellm.aget_agent_config(name="support", refresh=True)).version == 2
    assert litellm.get_agent_config(name="support", refresh=True, fallback=True, timeout=2).version == 2
    assert route.calls.last.request.extensions["timeout"]["read"] == 2
    with pytest.raises(AgentConfigError, match="No access to this team") as error:
        await litellm.aget_agent_config(name="support", refresh=True, fallback=True)
    assert (error.value.status_code, error.value.reason) == (403, "No access to this team")


@pytest.mark.asyncio
async def test_cold_fetch_coalesces_and_scopes_team_overrides(configure: None, transport: respx.MockRouter) -> None:
    parameters = {"name": "coalesced", "label": "production"}
    alpha = transport.get("/lens/agents/config", params=parameters | {"team": "alpha"}).respond(json=_REVISION)
    beta = transport.get("/lens/agents/config", params=parameters | {"team": "beta"}).respond(
        json=_REVISION | {"version": 4}
    )

    first, second, other_team = await asyncio.gather(
        litellm.aget_agent_config(name="coalesced", team="alpha"),
        litellm.aget_agent_config(name="coalesced", team="alpha"),
        litellm.aget_agent_config(name="coalesced", team="beta"),
    )

    assert (alpha.call_count, beta.call_count) == (1, 1)
    assert (first.version, second.version, other_team.version) == (3, 3, 4)
    assert first.prompts is not second.prompts


def test_completion_kwargs_applies_named_prompt_output_schema() -> None:
    schema = {"type": "object", "properties": {"status": {"type": "string"}}}
    config = AgentConfig(
        **{key: value for key, value in _REVISION.items() if key != "config"},
        model="chat",
        params={},
        prompts={"summary-v1": {"template": "Summarize.", "output_schema": schema}},
    )
    assert config.completion_kwargs("summary-v1")["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "summary-v1", "schema": schema},
    }


@pytest.mark.parametrize(
    ("values", "error"),
    [
        ({}, "Missing variables:"),
        (_VALUES | {"unexpected": "oops"}, "Unknown variables: unexpected"),
        (_VALUES | {"count": True}, "'count' must be int"),
        (_VALUES | {"ratio": float("inf")}, "'ratio' must be float"),
        (_VALUES | {"enabled": 1}, "'enabled' must be bool"),
        (_VALUES | {"locale": "fr"}, "'locale' must be one of"),
        (_VALUES | {"name": 1}, "'name' must be str"),
    ],
)
def test_render_rejects_wrong_variables(values: dict, error: str) -> None:
    prompt = AgentPrompt.model_validate(_REVISION["config"]["prompts"]["system"])

    with pytest.raises(ValueError, match=error):
        prompt.render(**values)


def test_optional_variable_renders_empty_when_omitted() -> None:
    prompt = AgentPrompt.model_validate(
        {
            "template": "Hello {{name}}!",
            "variables": {"name": {"type": "str", "required": False}},
        }
    )

    assert prompt.render() == "Hello !"
    assert prompt.render(name="Alex") == "Hello Alex!"


def test_pull_writes_importable_typed_render_functions(
    configure: None, transport: respx.MockRouter, tmp_path: Path
) -> None:
    transport.get("/lens/agents/config", params={"name": "support/eu", "label": "staging"}).respond(json=_REVISION)
    output = tmp_path / "agent_prompts.py"

    result = CliRunner().invoke(prompts, ["pull", "support/eu", "--label", "staging", "--output", str(output)])

    assert result.exit_code == 0, result.output
    module = types.ModuleType("generated_prompts")
    exec(compile(output.read_text(), str(output), "exec"), module.__dict__)
    config = litellm.get_agent_config(name="support/eu", label="staging")
    assert module.render_system(config, **_VALUES) == "Banco {{count}} 2 0.5 false es"
    assert module._Variables_system.__required_keys__ == {"name", "count", "ratio", "enabled", "locale"}
    with pytest.raises(ValidationError):
        TypeAdapter(module._Variables_system).validate_python(_VALUES | {"count": True})
    with pytest.raises(ValueError, match="'count' must be int"):
        module.render_system(config, **(_VALUES | {"count": True}))

    args = ["pull", "support/eu", "--label", "staging", "--output", str(output)]
    assert CliRunner().invoke(prompts, args).exit_code != 0
    assert CliRunner().invoke(prompts, [*args, "--force"]).exit_code == 0
