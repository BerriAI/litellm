"""The legs a launch case runs on: every launch model on every provider route it is listed for, through one endpoint.

A case has one test function per leg, parametrized over the models and routes it needs, and registers a fresh
deployment per test."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Final, Literal

import anthropic
import openai
import pytest
from e2e_config import unique_marker
from e2e_metadata import Capability, Domain, Mode, Provider, Route, Subject, meta
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from model_launch.conversations import (
    PLAIN_CHAT_CLIENT,
    PLAIN_MESSAGES_CLIENT,
    ChatClient,
    MessagesClient,
    Stock,
    Transcript,
    Turn,
    hold_chat,
    hold_messages,
    hold_responses,
)
from model_launch.launch_models import LAUNCH_MODELS, LaunchRoute, deployment_params, provider_for
from proxy_client import ProxyClient

# On every other route LiteLLM rebuilds the turns behind previous_response_id from spend logs, which cut each string to
# MAX_STRING_LENGTH_PROMPT_IN_DB (2048 by default) and so break a long thinking signature on any model, new or old
STORES_RESPONSES: Final = frozenset[LaunchRoute]({"openai"})

type Endpoint = Literal["responses", "chat", "messages"]


@dataclass(frozen=True, slots=True)
class Leg:
    endpoint: Endpoint
    stream: bool
    previous_response_id: bool = False

    @property
    def id(self) -> str:
        chained: Final = "-previous-response-id" if self.previous_response_id else ""
        return f"{self.endpoint}{'-stream' if self.stream else ''}{chained}"

    @property
    def route(self) -> Route:
        match self.endpoint:
            case "responses":
                return Route.RESPONSES
            case "chat":
                return Route.CHAT_COMPLETIONS
            case "messages":
                return Route.MESSAGES

    @property
    def mode(self) -> Mode:
        return Mode.STREAM if self.stream else Mode.NONSTREAM


RESPONSES_STREAM: Final = Leg("responses", stream=True)
RESPONSES: Final = Leg("responses", stream=False)
RESPONSES_PREVIOUS_ID: Final = Leg("responses", stream=True, previous_response_id=True)
CHAT_STREAM: Final = Leg("chat", stream=True)
CHAT: Final = Leg("chat", stream=False)
MESSAGES_STREAM: Final = Leg("messages", stream=True)
MESSAGES: Final = Leg("messages", stream=False)

type Where = Callable[[str, LaunchRoute], bool]


def every_route(model: str, provider_route: LaunchRoute) -> bool:
    return True


def anthropic_models(model: str, provider_route: LaunchRoute) -> bool:
    return LAUNCH_MODELS.family(model) == "anthropic"


def gemini_models(model: str, provider_route: LaunchRoute) -> bool:
    return LAUNCH_MODELS.family(model) == "gemini"


def openai_models(model: str, provider_route: LaunchRoute) -> bool:
    return LAUNCH_MODELS.family(model) == "openai"


def _runs(leg: Leg, provider_route: LaunchRoute) -> bool:
    return not leg.previous_response_id or provider_route in STORES_RESPONSES


def _pairs(where: Where, route: LaunchRoute | None) -> Iterator[tuple[str, LaunchRoute]]:
    listed: Final[tuple[tuple[str, LaunchRoute], ...]] = tuple(
        launch for launch in LAUNCH_MODELS.launches() if where(*launch)
    )
    if route is None:
        return iter(listed)
    return ((model, route) for model in dict.fromkeys(model for model, _ in listed))


@dataclass(frozen=True, slots=True)
class KnownBug:
    """A LiteLLM bug that makes the provider answer 400 on a leg on main, on the runs where the model writes the shape
    that triggers it. That 400 is reported as an expected failure naming the bug, and every other outcome still
    counts: any other error or a lost tool result fails, and a run the bug did not reach has to pass."""

    where: Where
    reason: str
    rejection: tuple[str, ...]

    def explains(self, rejection: str) -> bool:
        return all(phrase in rejection for phrase in self.rejection)


def launches(
    leg: Leg,
    *,
    where: Where = every_route,
    capabilities: tuple[Capability, ...] = (Capability.FUNCTION_CALLING, Capability.REASONING),
    route: LaunchRoute | None = None,
    through: tuple[Provider, ...] = (),
    with_models: tuple[str, ...] = (),
    domain: Domain = Domain.LLM_TRANSLATION,
) -> pytest.MarkDecorator:
    """One test per launch model and route, with the id `<model>-<route>`, since the release line builds select the
    launches a pull request adds with `-k "[<model>-<route>]"`. `route` runs each model `where` selects on that route
    instead of the ones it is listed on, `through` names the providers a hop in front of the route adds, and
    `with_models` the other models the test drives."""
    return pytest.mark.parametrize(
        ("model", "provider_route"),
        [
            pytest.param(
                model,
                provider_route,
                id=f"{model}-{provider_route}",
                marks=meta(
                    Subject(
                        domain=domain,
                        route=leg.route,
                        providers=(provider_for(provider_route), *through),
                        models=(model, *with_models),
                        capabilities=capabilities,
                        mode=leg.mode,
                    )
                ),
            )
            for model, provider_route in _pairs(where, route)
            if _runs(leg, provider_route)
        ],
    )


def register(proxy: ProxyClient, resources: ResourceManager, model: str, provider_route: LaunchRoute) -> str:
    name: Final = f"e2e-model-launch-{unique_marker()}"
    model_id: Final = proxy.create_model(name, deployment_params(model, provider_route))
    resources.defer(lambda: proxy.delete_model(model_id))
    return name


@dataclass(frozen=True, slots=True)
class Launch:
    """One registered deployment of a launch model, and a key that can call it."""

    sdk: SdkClients
    key: str
    name: str
    known_bug: KnownBug | None = None

    def hold(
        self,
        leg: Leg,
        turns: Sequence[Turn],
        stock: Stock,
        *,
        chat_client: ChatClient = PLAIN_CHAT_CLIENT,
        messages_client: MessagesClient = PLAIN_MESSAGES_CLIENT,
        summary: bool = True,
        before_turn: Callable[[int], None] | None = None,
    ) -> Transcript:
        try:
            return self._hold(
                leg,
                turns,
                stock,
                chat_client=chat_client,
                messages_client=messages_client,
                summary=summary,
                before_turn=before_turn,
            )
        except (openai.BadRequestError, anthropic.BadRequestError) as rejected:
            if self.known_bug is not None and self.known_bug.explains(str(rejected)):
                pytest.xfail(f"{self.known_bug.reason}: {rejected}")
            raise

    def _hold(
        self,
        leg: Leg,
        turns: Sequence[Turn],
        stock: Stock,
        *,
        chat_client: ChatClient = PLAIN_CHAT_CLIENT,
        messages_client: MessagesClient = PLAIN_MESSAGES_CLIENT,
        summary: bool = True,
        before_turn: Callable[[int], None] | None = None,
    ) -> Transcript:
        match leg.endpoint:
            case "responses":
                return hold_responses(
                    self.sdk.openai(self.key),
                    self.name,
                    turns,
                    stock,
                    stream=leg.stream,
                    resend_history=not leg.previous_response_id,
                    summary=summary,
                    before_turn=before_turn,
                )
            case "chat":
                return hold_chat(
                    self.sdk.openai(self.key), self.name, turns, stock, stream=leg.stream, chat_client=chat_client
                )
            case "messages":
                return hold_messages(
                    self.sdk.anthropic(self.key),
                    self.name,
                    turns,
                    stock,
                    stream=leg.stream,
                    messages_client=messages_client,
                    before_turn=before_turn,
                )


def launch(
    proxy: ProxyClient,
    resources: ResourceManager,
    sdk: SdkClients,
    model: str,
    provider_route: LaunchRoute,
    known_bug: KnownBug | None = None,
) -> Launch:
    reached: Final = known_bug if known_bug is not None and known_bug.where(model, provider_route) else None
    return Launch(sdk, resources.key(), register(proxy, resources, model, provider_route), reached)
