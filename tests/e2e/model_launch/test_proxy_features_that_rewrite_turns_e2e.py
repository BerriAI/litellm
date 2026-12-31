"""Live e2e launch case: the suite's conversation through each proxy feature that takes a model's turns apart and puts
them back together.

Another LiteLLM hop, reasoning merged into the content, a stream guardrail, web search interception, safeguard review
and encrypted content affinity each rewrite what the model wrote before it reaches the client or the provider again.
Each was written against how the models of its day order their thinking, text and tool blocks, so a new model can break
any of them on a later turn."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from types import MappingProxyType
from typing import Final

import pytest
from anthropic.types import WebSearchTool20250305Param
from e2e_config import PROXY_BASE_URL, settle_propagation, unique_marker
from e2e_metadata import Capability, Domain, Provider
from guardrails.guardrails_client import GuardrailsClient, ToolPermissionParamsBody, ToolPermissionRuleBody
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from model_launch.conversations import (
    GET_INVENTORY,
    SUITE_TURNS,
    ChatClient,
    MessagesClient,
    Stock,
    Transcript,
    Turn,
    assert_agent_finishes,
)
from model_launch.launch_models import LaunchRoute, deployment_params
from model_launch.legs import (
    CHAT,
    CHAT_STREAM,
    MESSAGES_STREAM,
    RESPONSES,
    RESPONSES_STREAM,
    KnownBug,
    Launch,
    Leg,
    anthropic_models,
    claude_on_bedrock,
    gemini_models,
    launch,
    launches,
    openai_models,
    register,
)
from model_launch.replies import Reply
from models import LiteLLMParamsBody
from proxy_client import ProxyClient

pytestmark = pytest.mark.e2e

MERGED_REASONING: Final = ChatClient(extra_body=MappingProxyType({"merge_reasoning_content_in_choices": True}))
WEB_SEARCH_TOOL: Final[WebSearchTool20250305Param] = {
    "type": "web_search_20250305",
    "name": "web_search",
    "max_uses": 3,
}
SEARCH_FIRST: Final = (
    "First search the web for one recent freight or logistics news item about {cities}. Then think about which "
    "warehouse to check, write one sentence telling me your plan, and keep going after it: think again about whether "
    "{cities} is the better choice and call get_inventory for it. I can only read your sentence once the get_inventory "
    "call has been made, so never end the reply on the sentence."
)
SEARCH_TURNS: Final = (
    Turn(SEARCH_FIRST.format(cities="Linz or Graz")),
    Turn(SEARCH_FIRST.format(cities="Wels or Steyr")),
    *SUITE_TURNS[2:],
)
WEB_SEARCHING: Final = MessagesClient(server_tools=(WEB_SEARCH_TOOL,))
SAFEGUARDED: Final = MessagesClient(extra_body=MappingProxyType({"safeguards": [{"type": "dangerous_tool_use"}]}))
TURNS_ON_THE_ORIGIN: Final = 3
AFFINITY_GROUP: Final = "e2e-model-launch-affinity"
SUCCESSOR_MODEL: Final = "gpt-6.2-sol"
SUCCESSOR_ON_ANOTHER_PROVIDER: Final = LiteLLMParamsBody(
    model=f"bedrock_mantle/openai.{SUCCESSOR_MODEL}", aws_region_name="us-east-1"
)


def _hop_inner_routes(model: str, provider_route: LaunchRoute) -> bool:
    return anthropic_models(model, provider_route) and provider_route in {"anthropic", "bedrock"}


def _merged_reasoning_routes(model: str, provider_route: LaunchRoute) -> bool:
    return gemini_models(model, provider_route) and provider_route == "gemini"


WEB_SEARCH_REWRITE: Final = KnownBug(
    claude_on_bedrock,
    "Release lines from before #62316 fake the intercepted stream from a non-streamed call and rewrite the content in "
    "front of Claude's thinking, and Claude 5.6 refuses that thinking block on the next turn",
    ("bound to a different conversation", "Content before this block was rewritten"),
)


def _reviewed_by_the_proxy(model: str, provider_route: LaunchRoute) -> bool:
    return not anthropic_models(model, provider_route)


def _replies(transcript: Transcript) -> Iterator[Reply]:
    for replies in transcript.turns:
        yield from replies


def _searched_the_web(transcript: Transcript) -> str | None:
    searched: Final = any(reply.server_calls for reply in _replies(transcript))
    return None if searched else "the model never called web_search, so no turn went through the interception"


def _evaluated(reply: Reply) -> bool:
    return bool(reply.safeguard_verdicts) and all(verdict == "evaluated" for verdict in reply.safeguard_verdicts)


def _origin_replies(transcript: Transcript) -> Iterator[Reply]:
    for replies in transcript.turns[:TURNS_ON_THE_ORIGIN]:
        yield from replies


def _reasoned_on_the_origin(transcript: Transcript) -> str | None:
    reasoned: Final = any(reply.thinking for reply in _origin_replies(transcript))
    return None if reasoned else "the origin deployment wrote no reasoning, so there was nothing to pin or strip"


def _register_params(proxy: ProxyClient, resources: ResourceManager, name: str, params: LiteLLMParamsBody) -> str:
    model_id: Final = proxy.create_model(name, params)
    resources.defer(lambda: proxy.delete_model(model_id))
    return model_id


def _hold_behind(
    proxy: ProxyClient,
    resources: ResourceManager,
    sdk: SdkClients,
    model: str,
    provider_route: LaunchRoute,
    hop: Callable[[str, str], LiteLLMParamsBody],
    leg: Leg,
) -> Transcript:
    """Holds the conversation on a deployment whose upstream is this same LiteLLM proxy, serving the launch model under
    another name. Each attempt registers new names, because the hop does not pass the client's `cache: no-cache` on to
    the second proxy, so a retry on the same names would get the earlier attempt's cached turns back."""
    inner: Final = register(proxy, resources, model, provider_route)
    name: Final = f"e2e-model-launch-{unique_marker()}"
    _ = _register_params(proxy, resources, name, hop(inner, resources.key()))
    return Launch(sdk, resources.key(), name).hold(leg, SUITE_TURNS, Stock.uniform())


def _litellm_proxy_hop(inner: str, key: str) -> LiteLLMParamsBody:
    return LiteLLMParamsBody(model=f"litellm_proxy/{inner}", api_base=PROXY_BASE_URL, api_key=key)


def _openai_base_hop(inner: str, key: str) -> LiteLLMParamsBody:
    return LiteLLMParamsBody(model=f"openai/{inner}", api_base=f"{PROXY_BASE_URL}/v1", api_key=key)


def _stream_guardrail(guardrails: GuardrailsClient, resources: ResourceManager) -> str:
    name: Final = f"e2e-model-launch-tool-permission-{unique_marker()}"
    guardrail_id: Final = guardrails.register(
        name,
        ToolPermissionParamsBody(
            mode=["pre_call", "post_call"],
            default_on=False,
            rules=[ToolPermissionRuleBody(id="allow-get-inventory", tool_name=GET_INVENTORY.name, decision="allow")],
        ),
    )
    resources.defer(lambda: guardrails.delete_guardrail(guardrail_id))
    return name


def _after_the_origin_goes(
    proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute, leg: Leg
) -> Transcript:
    """Turns 1 to 3 run on the launch deployment. Before turn 4 a deployment on another provider joins the group and
    the origin leaves, so the turns its encrypted reasoning came from can no longer be served by anyone who decrypts it.

    The stack turns affinity on for this one group (`router_settings.model_group_affinity_config`), so no other test's
    routing changes, and the group's tests run one after another in this file. Each attempt takes its deployments out of
    the group when it ends, so a retry's first turns cannot land on the last attempt's successor."""
    origin_id: Final = proxy.create_model(AFFINITY_GROUP, deployment_params(model, provider_route))
    successor_id: Final = Future[str]()

    def replace_the_origin(turn: int) -> None:
        if turn != TURNS_ON_THE_ORIGIN:
            return
        successor_id.set_result(proxy.create_model(AFFINITY_GROUP, SUCCESSOR_ON_ANOTHER_PROVIDER))
        proxy.delete_model(origin_id)
        settle_propagation(time.monotonic())

    try:
        return Launch(sdk, resources.key(), AFFINITY_GROUP).hold(
            leg, SUITE_TURNS, Stock.uniform(), before_turn=replace_the_origin
        )
    finally:
        proxy.delete_model(successor_id.result() if successor_id.done() else origin_id)
        settle_propagation(time.monotonic())


class TestThroughAnotherLiteLLMProxy:
    """A `litellm_proxy/` deployment sends each turn on to a second LiteLLM proxy, which serves the launch model.

    Chat runs on bedrock only: through two hops an Anthropic upstream's forwarded response headers pass 4 KB, which the
    stack's nginx answers with 502 before the conversation starts."""

    @launches(CHAT_STREAM, where=claude_on_bedrock, through=(Provider.LITELLM_PROXY,))
    def test_streamed_chat_conversation(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        assert_agent_finishes(
            lambda: _hold_behind(proxy, resources, sdk, model, provider_route, _litellm_proxy_hop, CHAT_STREAM)
        )

    @launches(CHAT, where=claude_on_bedrock, through=(Provider.LITELLM_PROXY,))
    def test_chat_conversation(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        assert_agent_finishes(
            lambda: _hold_behind(proxy, resources, sdk, model, provider_route, _litellm_proxy_hop, CHAT)
        )

    @launches(MESSAGES_STREAM, where=_hop_inner_routes, through=(Provider.LITELLM_PROXY,))
    def test_streamed_messages_conversation(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        assert_agent_finishes(
            lambda: _hold_behind(proxy, resources, sdk, model, provider_route, _litellm_proxy_hop, MESSAGES_STREAM)
        )


class TestThroughAnOpenAIDeploymentServedByLiteLLM:
    """An `openai/` deployment whose api_base is another LiteLLM proxy keeps the reply fields api.openai.com drops.

    It runs on bedrock only, for the same forwarded header size as the `litellm_proxy/` chat legs."""

    @launches(CHAT_STREAM, where=claude_on_bedrock, through=(Provider.OPENAI,))
    def test_streamed_chat_conversation(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        assert_agent_finishes(
            lambda: _hold_behind(proxy, resources, sdk, model, provider_route, _openai_base_hop, CHAT_STREAM)
        )

    @launches(CHAT, where=claude_on_bedrock, through=(Provider.OPENAI,))
    def test_chat_conversation(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        assert_agent_finishes(
            lambda: _hold_behind(proxy, resources, sdk, model, provider_route, _openai_base_hop, CHAT)
        )


class TestWithReasoningMergedIntoTheContent:
    """`merge_reasoning_content_in_choices` streams the reasoning inside `<think>` tags at the front of the content."""

    @launches(CHAT_STREAM, where=_merged_reasoning_routes)
    def test_streamed_chat_conversation(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        deployment: Final = launch(proxy, resources, sdk, model, provider_route)
        assert_agent_finishes(
            lambda: deployment.hold(CHAT_STREAM, SUITE_TURNS, Stock.uniform(), chat_client=MERGED_REASONING)
        )


class TestThroughAStreamScanningGuardrail:
    """A post-call guardrail buffers the /v1/messages stream, scans it, and sends it on as it came or rebuilt."""

    @launches(MESSAGES_STREAM, domain=Domain.GUARDRAILS)
    def test_streamed_messages_conversation(
        self,
        proxy: ProxyClient,
        resources: ResourceManager,
        sdk: SdkClients,
        guardrails: GuardrailsClient,
        model: str,
        provider_route: LaunchRoute,
    ) -> None:
        deployment: Final = launch(proxy, resources, sdk, model, provider_route)
        guardrail: Final = _stream_guardrail(guardrails, resources)
        scanned: Final = MessagesClient(extra_body=MappingProxyType({"guardrails": [guardrail]}))
        transcript: Final = assert_agent_finishes(
            lambda: deployment.hold(MESSAGES_STREAM, SUITE_TURNS, Stock.uniform(), messages_client=scanned)
        )
        unscanned: Final = tuple(
            reply.outline() for reply in _replies(transcript) if guardrail not in reply.applied_guardrails
        )
        assert not unscanned, (
            f"the {guardrail} guardrail did not run on these replies, so they skipped its scan: {unscanned}"
        )


class TestWithWebSearchInterception:
    """The proxy runs the native web_search tool itself and splices the search into the model's own stream.

    The stack intercepts web search on bedrock only (`websearch_interception_params.enabled_providers`), and this is
    the agentic loop the proxy runs between the model's tool call and its follow-up request."""

    @launches(
        MESSAGES_STREAM,
        where=claude_on_bedrock,
        capabilities=(Capability.FUNCTION_CALLING, Capability.REASONING, Capability.WEB_SEARCH),
    )
    def test_streamed_messages_conversation(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        deployment: Final = launch(proxy, resources, sdk, model, provider_route, WEB_SEARCH_REWRITE)
        assert_agent_finishes(
            lambda: deployment.hold(MESSAGES_STREAM, SEARCH_TURNS, Stock.uniform(), messages_client=WEB_SEARCHING),
            _searched_the_web,
        )


class TestWithSafeguardReview:
    """The proxy's safeguard classifier reviews each tool call on the routes whose provider does not review it itself.

    The stack names the classifier in `general_settings.safeguards_classifier_model`. Claude's providers review tool
    calls themselves, so only the other launch models run the proxy's review."""

    @launches(MESSAGES_STREAM, where=_reviewed_by_the_proxy, domain=Domain.GUARDRAILS)
    def test_streamed_messages_conversation(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        deployment: Final = launch(proxy, resources, sdk, model, provider_route)
        transcript: Final = assert_agent_finishes(
            lambda: deployment.hold(MESSAGES_STREAM, SUITE_TURNS, Stock.uniform(), messages_client=SAFEGUARDED)
        )
        unreviewed: Final = tuple(
            f"{reply.outline()}: {', '.join(reply.safeguard_verdicts) or 'no safeguard_results'}"
            for reply in _replies(transcript)
            if reply.calls and not _evaluated(reply)
        )
        assert not unreviewed, (
            f"the proxy's classifier did not evaluate every tool call: {unreviewed}. No safeguard_results means "
            "general_settings.safeguards_classifier_model is unset, unsupported means the proxy does not serve that "
            "model, and unavailable means its call failed, as on its provider's credit or rate limit"
        )


class TestWithEncryptedContentAffinity:
    """The router pins each turn to the deployment that wrote its encrypted reasoning, and strips that reasoning once
    the deployment is gone and the rest of its group cannot decrypt it."""

    @launches(
        RESPONSES_STREAM,
        where=openai_models,
        through=(Provider.BEDROCK_MANTLE,),
        with_models=(SUCCESSOR_MODEL,),
        domain=Domain.ROUTING,
    )
    def test_streamed_responses_conversation(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        assert_agent_finishes(
            lambda: _after_the_origin_goes(proxy, resources, sdk, model, provider_route, RESPONSES_STREAM),
            _reasoned_on_the_origin,
        )

    @launches(
        RESPONSES,
        where=openai_models,
        through=(Provider.BEDROCK_MANTLE,),
        with_models=(SUCCESSOR_MODEL,),
        domain=Domain.ROUTING,
    )
    def test_responses_conversation(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        assert_agent_finishes(
            lambda: _after_the_origin_goes(proxy, resources, sdk, model, provider_route, RESPONSES),
            _reasoned_on_the_origin,
        )

    @launches(
        MESSAGES_STREAM,
        where=openai_models,
        through=(Provider.BEDROCK_MANTLE,),
        with_models=(SUCCESSOR_MODEL,),
        domain=Domain.ROUTING,
    )
    def test_streamed_messages_conversation(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        assert_agent_finishes(
            lambda: _after_the_origin_goes(proxy, resources, sdk, model, provider_route, MESSAGES_STREAM),
            _reasoned_on_the_origin,
        )
