"""
A request that needs a capability skips the deployments that lack it, unless that leaves none: a
request for persistent reasoning skips the ones that declare ``supports_persistent_reasoning``
false, in their ``model_info`` or their cost map row, and a Messages request using a beta-gated
feature skips the ones whose provider drops every beta that carries it. The retry count leaves
them out too.

The weights put the deployment that must be skipped first, so a core that does not narrow the
group picks it every time.
"""

import asyncio
import inspect
from collections.abc import Callable, Coroutine, Mapping
from typing import Final, cast

import pytest

import litellm
from litellm.anthropic_beta_headers_manager import is_beta_header_supported_by_bundled_config
from litellm.router_core import RouterCore
from litellm.types.llms.anthropic import ANTHROPIC_BETA_HEADER_VALUES
from tests.unit.test_router.core.scripted_host import ScriptedHost, deployment, server_error

MakeCore = Callable[..., RouterCore]

PERSISTENT: Final[Mapping[str, object]] = {"experimental": {"persistent": {"deadline": "24h"}}}
MESSAGES: Final = [{"role": "user", "content": "hi"}]

_DECLINES: Final = deployment("g", "declines", weight=1, model_info={"supports_persistent_reasoning": False})
_ACCEPTS: Final = deployment("g", "accepts", weight=0)


def _call(
    core: RouterCore, method: str, model: str = "g", **request: object
) -> None:  # kwargs-ok: the endpoint's request
    endpoint: Final = cast("Callable[..., object]", getattr(core, method))  # cast-ok: a core endpoint
    answer: Final = endpoint(model=model, **request)
    if inspect.isawaitable(answer):
        _ = asyncio.run(cast("Coroutine[object, object, object]", answer))  # cast-ok: an async endpoint


PERSISTENT_REQUESTS: Final = [
    pytest.param("aresponses", {"input": "hi", "reasoning": PERSISTENT}, id="aresponses"),
    pytest.param("responses", {"input": "hi", "reasoning": PERSISTENT}, id="responses"),
    pytest.param("aresponses", {"input": "hi", "extra_body": {"reasoning": PERSISTENT}}, id="aresponses-extra-body"),
    pytest.param("acompletion", {"messages": MESSAGES, "reasoning_effort": PERSISTENT}, id="acompletion"),
    pytest.param("completion", {"messages": MESSAGES, "reasoning_effort": PERSISTENT}, id="completion"),
    pytest.param(
        "acompletion",
        {"messages": MESSAGES, "extra_body": {"reasoning_effort": PERSISTENT}},
        id="acompletion-extra-body",
    ),
]


@pytest.mark.parametrize(("op", "request_body"), PERSISTENT_REQUESTS)
def test_a_persistent_reasoning_request_skips_a_heavier_deployment_that_declares_no_support(
    make_core: MakeCore, host: ScriptedHost, op: str, request_body: Mapping[str, object]
) -> None:
    core: Final = make_core(model_list=[_DECLINES, _ACCEPTS], num_retries=0)

    for _ in range(5):
        _call(core, op, **request_body)

    assert host.deployments_called(op) == ["accepts"] * 5


@pytest.mark.parametrize(
    "reasoning",
    [
        pytest.param({"effort": "high"}, id="fixed-effort"),
        pytest.param({"experimental": {"persistent": None}}, id="persistent-unset"),
    ],
)
def test_a_request_without_persistent_reasoning_keeps_every_deployment(
    make_core: MakeCore, host: ScriptedHost, reasoning: Mapping[str, object]
) -> None:
    core: Final = make_core(model_list=[_DECLINES, _ACCEPTS], num_retries=0)

    _call(core, "aresponses", input="hi", reasoning=reasoning)

    assert host.deployments_called("aresponses") == ["declines"]


def test_a_group_whose_every_deployment_declares_no_support_still_picks(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    other: Final = deployment("g", "declines-too", weight=0, model_info={"supports_persistent_reasoning": False})
    core: Final = make_core(model_list=[_DECLINES, other], num_retries=0)

    _call(core, "aresponses", input="hi", reasoning=PERSISTENT)

    assert host.deployments_called("aresponses") == ["declines"]


def _from_a_declining_row(
    deployment_id: str, weight: int, **model_info: object
) -> dict[str, object]:  # mutable-ok: a model_list entry  # kwargs-ok: model_info flags
    """A deployment of the first cost map row that declares no persistent reasoning."""
    name: Final = next(
        name for name, row in litellm.model_cost.items() if row.get("supports_persistent_reasoning") is False
    )
    provider: Final = str(litellm.model_cost[name]["litellm_provider"])
    return deployment(
        "g", deployment_id, model=name, custom_llm_provider=provider, weight=weight, model_info=model_info
    )


def test_a_cost_map_row_that_declares_no_support_is_skipped(make_core: MakeCore, host: ScriptedHost) -> None:
    core: Final = make_core(model_list=[_from_a_declining_row("declines", weight=1), _ACCEPTS], num_retries=0)

    _call(core, "aresponses", input="hi", reasoning=PERSISTENT)

    assert host.deployments_called("aresponses") == ["accepts"]


def test_model_info_overrides_the_cost_map_row(make_core: MakeCore, host: ScriptedHost) -> None:
    overridden: Final = _from_a_declining_row("overridden", weight=0, supports_persistent_reasoning=True)
    core: Final = make_core(model_list=[_DECLINES, overridden], num_retries=0)

    _call(core, "aresponses", input="hi", reasoning=PERSISTENT)

    assert host.deployments_called("aresponses") == ["overridden"]


def test_the_retry_count_leaves_out_a_deployment_that_declares_no_support(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.answer("openai/accepts", server_error(), None)
    core: Final = make_core(model_list=[_DECLINES, _ACCEPTS], num_retries=1, retry_after=0)

    _call(core, "aresponses", input="hi", reasoning=PERSISTENT)

    assert host.deployments_called("aresponses") == ["accepts", "accepts"]
    assert len(host.sleeps) == 1
    assert host.sleeps[0] > 0


@pytest.fixture
def bundled_beta_table(monkeypatch: pytest.MonkeyPatch) -> None:
    """A beta table the router loads in the background comes from the bundled file, never the network."""
    monkeypatch.setenv("LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS", "True")


MESSAGE_THREADS: Final = ANTHROPIC_BETA_HEADER_VALUES.MESSAGE_THREADS_2026_08_12.value
SYSTEM_CLEAR_AT: Final = "mid-conversation-system-clear-at-2026-08-21"
_FOUNDRY: Final = deployment(
    "c",
    "foundry",
    model="azure_ai/claude-sonnet-5-6",
    api_base="https://example.services.ai.azure.com/anthropic",
    weight=0,
)
_BEDROCK_INVOKE: Final = deployment("c", "bedrock", model="bedrock/global.anthropic.claude-sonnet-5-6", weight=1)
_BEDROCK_MANTLE: Final = deployment("c", "bedrock", model="bedrock_mantle/anthropic.claude-sonnet-5-5", weight=1)


def _forwards(beta: str, row: str) -> bool:
    return is_beta_header_supported_by_bundled_config(beta, row)


@pytest.mark.usefixtures("bundled_beta_table")
@pytest.mark.parametrize(
    ("lacking", "row"),
    [
        pytest.param(_BEDROCK_INVOKE, "bedrock", id="bedrock-invoke"),
        pytest.param(_BEDROCK_MANTLE, "bedrock_mantle", id="bedrock-mantle"),
    ],
)
@pytest.mark.parametrize("method", ["aanthropic_messages", "anthropic_messages"])
def test_a_threaded_messages_request_skips_a_heavier_deployment_whose_provider_drops_the_beta(
    make_core: MakeCore, host: ScriptedHost, method: str, lacking: Mapping[str, object], row: str
) -> None:
    assert _forwards(MESSAGE_THREADS, "azure_ai") and not _forwards(MESSAGE_THREADS, row), (
        "the bundled anthropic_beta_headers_config.json no longer splits message threads between these rows"
    )
    core: Final = make_core(model_list=[lacking, _FOUNDRY], num_retries=0)

    for _ in range(3):
        _call(core, method, model="c", messages=MESSAGES, max_tokens=5, thread={"type": "create"})

    assert host.deployments_called("anthropic_messages") == ["foundry"] * 3


@pytest.mark.usefixtures("bundled_beta_table")
def test_a_messages_request_using_a_beta_gated_field_skips_a_deployment_whose_provider_drops_the_beta(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    assert _forwards(SYSTEM_CLEAR_AT, "azure_ai") and not _forwards(SYSTEM_CLEAR_AT, "bedrock"), (
        "the bundled anthropic_beta_headers_config.json no longer splits system clear_at between these rows"
    )
    core: Final = make_core(model_list=[_BEDROCK_INVOKE, _FOUNDRY], num_retries=0)
    conversation: Final = [
        *MESSAGES,
        {"role": "system", "content": "Be brief.", "clear_at": {"type": "turns", "value": 2}},
        {"role": "user", "content": "again"},
    ]

    _call(core, "aanthropic_messages", model="c", messages=conversation, max_tokens=5)

    assert host.deployments_called("anthropic_messages") == ["foundry"]


@pytest.mark.usefixtures("bundled_beta_table")
def test_a_beta_the_messages_request_only_sends_keeps_every_deployment(make_core: MakeCore, host: ScriptedHost) -> None:
    core: Final = make_core(model_list=[_BEDROCK_INVOKE, _FOUNDRY], num_retries=0)

    _call(
        core,
        "aanthropic_messages",
        model="c",
        messages=MESSAGES,
        max_tokens=5,
        extra_headers={"anthropic-beta": MESSAGE_THREADS},
    )

    assert host.deployments_called("anthropic_messages") == ["bedrock"]


@pytest.mark.usefixtures("bundled_beta_table")
def test_a_thread_outside_the_messages_api_keeps_every_deployment(make_core: MakeCore, host: ScriptedHost) -> None:
    core: Final = make_core(model_list=[_BEDROCK_INVOKE, _FOUNDRY], num_retries=0)

    _call(core, "acompletion", model="c", messages=MESSAGES, thread={"type": "create"})

    assert host.deployments_called("acompletion") == ["bedrock"]
