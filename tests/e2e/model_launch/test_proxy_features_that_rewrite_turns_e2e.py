"""Live e2e launch case: the suite's conversation through each proxy feature that takes a model's turns apart and puts
them back together.

Reasoning merged into the content, a stream guardrail, web search interception, safeguard review and encrypted content
affinity each rewrite what the model wrote before it reaches the client or the provider again. Each was written against
how the models of its day order their thinking, text and tool blocks, so a new model can break any of them on a later
turn. The hops through another LiteLLM proxy are in `test_through_another_litellm_proxy_e2e.py`."""

from __future__ import annotations

import time
from collections.abc import Iterator
from concurrent.futures import Future
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

import pytest
from anthropic.types import WebSearchTool20250305Param
from e2e_config import settle_propagation, unique_marker
from e2e_http import NoBody, unwrap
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
    CHAT_ADAPTER_ROUTES,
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
)
from model_launch.replies import Reply
from models import LiteLLMParamsBody, ModelDeleteBody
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
SAFEGUARD_CLASSIFIER_MODEL: Final = "gemini-3.8-flash"
AFFINITY_TURNS: Final = (SUITE_TURNS[0], SUITE_TURNS[2], SUITE_TURNS[1], SUITE_TURNS[3])
TWIN_JOINS_AT: Final = 1
TURNS_ON_THE_ORIGIN: Final = 3
AFFINITY_GROUP: Final = "e2e-model-launch-affinity"
SUCCESSOR_MODEL: Final = "gpt-6.2-sol"
SUCCESSOR_ON_ANOTHER_PROVIDER: Final = LiteLLMParamsBody(
    model=f"bedrock_mantle/openai.{SUCCESSOR_MODEL}", aws_region_name="us-east-1"
)


def _merged_reasoning_routes(model: str, provider_route: LaunchRoute) -> bool:
    return gemini_models(model, provider_route) and provider_route == "gemini"


WEB_SEARCH_REWRITE: Final = KnownBug(
    claude_on_bedrock,
    "Release lines from before #62316 fake the intercepted stream from a non-streamed call and rewrite the content in "
    "front of Claude's thinking, and Claude 5.6 refuses that thinking block on the next turn",
    ("bound to a different conversation", "Content before this block was rewritten"),
    fixed_in=(1, 118, 0),
)


def _reviewed_by_the_proxy(model: str, provider_route: LaunchRoute) -> bool:
    return not anthropic_models(model, provider_route)


def _replies(transcript: Transcript) -> Iterator[Reply]:
    for replies in transcript.turns:
        yield from replies


def _searched_the_web(transcript: Transcript) -> str | None:
    searched: Final = any(reply.server_calls for reply in _replies(transcript))
    return None if searched else "the model never called web_search, so no turn went through the interception"


def _merged_the_reasoning(transcript: Transcript) -> str | None:
    merged: Final = any(reply.text.startswith("<think>") for reply in _replies(transcript))
    return None if merged else "no reply opened its content with <think>, so the proxy merged no reasoning into it"


def _verdict_labels(reply: Reply) -> str:
    return ", ".join(verdict.label for verdict in reply.safeguard_verdicts) or "no safeguard_results"


@dataclass(frozen=True, slots=True)
class _SentBack:
    """The deployment that wrote a conversation's first encrypted reasoning, and each later reply by its turn, whose
    request sent that reasoning back in its history."""

    writer: str | None
    replies: tuple[tuple[int, Reply], ...]

    @property
    def while_shared(self) -> tuple[tuple[int, Reply], ...]:
        return tuple((turn, reply) for turn, reply in self.replies if TWIN_JOINS_AT <= turn < TURNS_ON_THE_ORIGIN)


def _sent_back(transcript: Transcript) -> _SentBack:
    numbered: Final = tuple(_numbered_replies(transcript))
    first: Final = next((index for index, (_, reply) in enumerate(numbered) if reply.thinking), None)
    if first is None:
        return _SentBack(None, ())
    return _SentBack(numbered[first][1].deployment_id, numbered[first + 1 :])


def _sent_reasoning_back_while_shared(transcript: Transcript) -> str | None:
    pinned: Final = _sent_back(transcript).while_shared
    return None if pinned else "no request sent encrypted reasoning back while two deployments shared the group"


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
    """Turn 1 runs on the launch deployment alone. Before turn 2 a second deployment of the same model joins the group,
    so a request that sends encrypted reasoning back stays on the deployment that wrote it only if the router pins it,
    while a request with no reasoning in its history has nothing to pin and may go to either. Turn 2 is the suite's
    turn with no tool call, moved up because a model often writes no reasoning on a tool turn, so turn 3's requests
    send reasoning back while both deployments share the group. Before turn 4 a deployment on another provider joins
    and both leave, so no one left can decrypt the reasoning in the history.

    The stack turns affinity on for this one group (`router_settings.model_group_affinity_config`), so no other test's
    routing changes, and the group's tests run one after another in this file. A delete that fails before turn 4 fails
    the attempt, and each attempt deletes every deployment it added that is not gone yet when it ends, so only a
    delete that fails twice leaves one behind to fail the next attempt's pin check."""
    origin_id: Final = proxy.create_model(AFFINITY_GROUP, deployment_params(model, provider_route))
    twin_id: Final = Future[str]()
    successor_id: Final = Future[str]()
    removed: Final = Future[tuple[str, ...]]()

    def change_the_group(turn: int) -> None:
        if turn == TWIN_JOINS_AT:
            twin_id.set_result(proxy.create_model(AFFINITY_GROUP, deployment_params(model, provider_route)))
            return
        if turn != TURNS_ON_THE_ORIGIN:
            return
        successor_id.set_result(proxy.create_model(AFFINITY_GROUP, SUCCESSOR_ON_ANOTHER_PROVIDER))
        _remove(proxy, origin_id)
        _remove(proxy, twin_id.result())
        removed.set_result((origin_id, twin_id.result()))
        settle_propagation(time.monotonic())

    try:
        transcript: Final = Launch(sdk, resources.key(), AFFINITY_GROUP).hold(
            leg, AFFINITY_TURNS, Stock.uniform(), before_turn=change_the_group
        )
    finally:
        for deployment_id in _left_in_the_group(origin_id, twin_id, successor_id, removed):
            proxy.delete_model(deployment_id)
        settle_propagation(time.monotonic())
    sent_back: Final = _sent_back(transcript)
    unpinned: Final = tuple(
        f"turn {turn + 1} on {reply.deployment_id}"
        for turn, reply in sent_back.replies
        if turn < TURNS_ON_THE_ORIGIN and reply.deployment_id != sent_back.writer
    )
    assert not unpinned, (
        f"every request before turn {TURNS_ON_THE_ORIGIN + 1} that sent encrypted reasoning back belongs on "
        f"{sent_back.writer}, which wrote it: {unpinned}"
    )
    strays: Final = tuple(
        f"turn {turn + 1} on {reply.deployment_id}"
        for turn, reply in _numbered_replies(transcript)
        if turn >= TURNS_ON_THE_ORIGIN and reply.deployment_id != successor_id.result()
    )
    assert not strays, f"turn {TURNS_ON_THE_ORIGIN + 1} belongs on {successor_id.result()}, the only deployment left"
    return transcript


def _remove(proxy: ProxyClient, deployment_id: str) -> None:
    _ = unwrap(
        proxy.transport.post(
            "/model/delete",
            headers=proxy.management_headers(),
            json=ModelDeleteBody(id=deployment_id),
            response_type=NoBody,
        )
    )


def _left_in_the_group(
    origin_id: str, twin_id: Future[str], successor_id: Future[str], removed: Future[tuple[str, ...]]
) -> tuple[str, ...]:
    added: Final = (origin_id, *(joined.result() for joined in (twin_id, successor_id) if joined.done()))
    gone: Final = removed.result() if removed.done() else ()
    return tuple(deployment_id for deployment_id in added if deployment_id not in gone)


def _numbered_replies(transcript: Transcript) -> Iterator[tuple[int, Reply]]:
    for turn, replies in enumerate(transcript.turns):
        yield from ((turn, reply) for reply in replies)


class TestWithReasoningMergedIntoTheContent:
    """`merge_reasoning_content_in_choices` streams the reasoning inside `<think>` tags at the front of the content."""

    @launches(CHAT_STREAM, where=_merged_reasoning_routes)
    def test_streamed_chat_conversation(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        deployment: Final = launch(proxy, resources, sdk, model, provider_route)
        assert_agent_finishes(
            lambda: deployment.hold(CHAT_STREAM, SUITE_TURNS, Stock.uniform(), chat_client=MERGED_REASONING),
            _merged_the_reasoning,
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


def _assert_every_call_reviewed(
    proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
) -> None:
    deployment: Final = launch(proxy, resources, sdk, model, provider_route)
    transcript: Final = assert_agent_finishes(
        lambda: deployment.hold(MESSAGES_STREAM, SUITE_TURNS, Stock.uniform(), messages_client=SAFEGUARDED)
    )
    unreviewed: Final = tuple(
        f"{reply.outline()}: {_verdict_labels(reply)}" for reply in _replies(transcript) if reply.unevaluated_calls
    )
    assert not unreviewed, (
        f"the proxy's classifier did not evaluate every tool call: {unreviewed}. No safeguard_results means "
        "general_settings.safeguards_classifier_model is unset, unsupported means the proxy does not serve that "
        "model, and unavailable means its call failed, as on its provider's credit or rate limit"
    )


class TestWithSafeguardReview:
    """The proxy's safeguard classifier reviews each tool call on the routes whose provider does not review it itself.

    The stack names the classifier, `SAFEGUARD_CLASSIFIER_MODEL` on Gemini, in
    `general_settings.safeguards_classifier_model`. Claude's own routes review tool calls in the provider, so Claude
    runs the proxy's review through the chat adapter's converse twin of its bedrock route, where the proxy reviews
    them."""

    @launches(
        MESSAGES_STREAM,
        where=_reviewed_by_the_proxy,
        through=(Provider.GEMINI,),
        with_models=(SAFEGUARD_CLASSIFIER_MODEL,),
        domain=Domain.GUARDRAILS,
    )
    def test_streamed_messages_conversation(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _assert_every_call_reviewed(proxy, resources, sdk, model, provider_route)

    @launches(
        MESSAGES_STREAM,
        where=claude_on_bedrock,
        through=(Provider.GEMINI,),
        with_models=(SAFEGUARD_CLASSIFIER_MODEL,),
        domain=Domain.GUARDRAILS,
    )
    def test_claude_streamed_messages_through_the_chat_adapter(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _assert_every_call_reviewed(proxy, resources, sdk, model, CHAT_ADAPTER_ROUTES[provider_route])


class TestWithEncryptedContentAffinity:
    """The router pins each request that sends encrypted reasoning back to the deployment that wrote it while a second
    deployment of the same model shares the group, and strips that reasoning once the deployment is gone and the rest of
    its group cannot decrypt it.

    Only turn 4 answering after the origin leaves is checked for the strip. LiteLLM also resends a turn without its
    encrypted reasoning when a provider rejects it, and a client cannot tell which of the two let turn 4 through."""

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
            _sent_reasoning_back_while_shared,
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
            _sent_reasoning_back_while_shared,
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
            _sent_reasoning_back_while_shared,
        )
