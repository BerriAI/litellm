from __future__ import annotations

import functools
import itertools
import time
from collections.abc import Callable
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal, TypeAlias

import pytest
from _pytest.mark.structures import ParameterSet
from anthropic import Anthropic
from anthropic.types import MessageParam
from e2e_config import unique_marker
from e2e_metadata import Capability, Domain, Mode, Provider, Route, Subject, meta, step
from lifecycle import ResourceManager
from models import LiteLLMParamsBody
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
from openai.types.responses import ResponseInputParam
from proxy_client import ProxyClient
from sdk_clients import NO_PROXY_CACHE, SdkClients

CONVERSATION_ATTEMPTS: Final = 3
SECONDS_BETWEEN_TURNS: Final = 3.0
RULES: Final = 160
# On 2026-11-25 OpenAI cached in 128-token steps and GPT-6.2 did not reuse the last ~75 tokens of the previous
# request (OpenAI usage.cached_tokens), so every question adds several times that
NOTES_PER_QUESTION: Final = 24
TURNS: Final = 3
MESSAGES_MAX_TOKENS: Final = 1024

Surface: TypeAlias = Literal["chat_completions", "messages", "responses"]

OPENAI_API_KEY: Final = "os.environ/OPENAI_API_KEY"
AZURE_API_BASE: Final = "os.environ/AZURE_API_BASE"
AZURE_API_KEY: Final = "os.environ/AZURE_API_KEY"
AZURE_EASTUS_API_BASE: Final = "os.environ/AZURE_EASTUS_API_BASE"
AZURE_EASTUS_API_KEY: Final = "os.environ/AZURE_EASTUS_API_KEY"
BEDROCK_REGION: Final = "us-east-1"

DEPLOYMENTS: Final = (
    LiteLLMParamsBody(model="openai/gpt-6.2-sol", api_key=OPENAI_API_KEY),
    LiteLLMParamsBody(model="openai/responses/gpt-6.2-sol", api_key=OPENAI_API_KEY),
    LiteLLMParamsBody(model="azure/gpt-6.2-sol", api_base=AZURE_EASTUS_API_BASE, api_key=AZURE_EASTUS_API_KEY),
    LiteLLMParamsBody(
        model="azure/responses/gpt-6.2-sol", api_base=AZURE_EASTUS_API_BASE, api_key=AZURE_EASTUS_API_KEY
    ),
    LiteLLMParamsBody(model="bedrock_mantle/openai.gpt-6.2-sol", aws_region_name=BEDROCK_REGION),
    LiteLLMParamsBody(model="openai/gpt-6.1-sol", api_key=OPENAI_API_KEY),
    LiteLLMParamsBody(model="openai/responses/gpt-6.1-sol", api_key=OPENAI_API_KEY),
    LiteLLMParamsBody(model="azure/gpt-6.1-sol", api_base=AZURE_API_BASE, api_key=AZURE_API_KEY),
    LiteLLMParamsBody(model="azure/responses/gpt-6.1-sol", api_base=AZURE_API_BASE, api_key=AZURE_API_KEY),
    LiteLLMParamsBody(model="bedrock_mantle/openai.gpt-6.1-sol", aws_region_name=BEDROCK_REGION),
    LiteLLMParamsBody(model="openai/gpt-6-sol", api_key=OPENAI_API_KEY),
    LiteLLMParamsBody(model="openai/responses/gpt-6-sol", api_key=OPENAI_API_KEY),
    LiteLLMParamsBody(model="azure/gpt-6-sol", api_base=AZURE_API_BASE, api_key=AZURE_API_KEY),
    LiteLLMParamsBody(model="azure/responses/gpt-6-sol", api_base=AZURE_API_BASE, api_key=AZURE_API_KEY),
    LiteLLMParamsBody(model="bedrock_mantle/openai.gpt-6-sol", aws_region_name=BEDROCK_REGION),
    LiteLLMParamsBody(model="openai/gpt-5.6-sol", api_key=OPENAI_API_KEY),
    LiteLLMParamsBody(model="openai/responses/gpt-5.6-sol", api_key=OPENAI_API_KEY),
    LiteLLMParamsBody(model="azure/gpt-5.6-sol", api_base=AZURE_API_BASE, api_key=AZURE_API_KEY),
    LiteLLMParamsBody(model="azure/responses/gpt-5.6-sol", api_base=AZURE_API_BASE, api_key=AZURE_API_KEY),
    LiteLLMParamsBody(model="bedrock_mantle/openai.gpt-5.6-sol", aws_region_name=BEDROCK_REGION),
)


@dataclass(frozen=True, slots=True)
class _Route:
    provider: Provider
    registry_route: str


ROUTES: Final = MappingProxyType(
    {
        "openai": _Route(Provider.OPENAI, "openai"),
        "azure": _Route(Provider.AZURE, "azure_openai"),
        "bedrock_mantle": _Route(Provider.BEDROCK_MANTLE, "bedrock_mantle"),
    }
)


def deployment_id(deployment: LiteLLMParamsBody) -> str:
    return deployment.model.replace("/", "-")


def _route(deployment: LiteLLMParamsBody) -> _Route:
    return ROUTES[deployment.model.partition("/")[0]]


def _covered_cell(surface: Surface, deployment: LiteLLMParamsBody, assertion: str) -> str:
    via: Final = "_via_responses_api" if deployment.model.partition("/")[2].startswith("responses/") else ""
    return f"llm.{surface}.{_route(deployment).registry_route}.prompt_cache_5m.nonstream.{assertion}{via}"


def deployments(surface: Surface, assertion: str) -> tuple[ParameterSet, ...]:
    return tuple(
        pytest.param(
            deployment,
            id=deployment_id(deployment),
            marks=(
                pytest.mark.covers(_covered_cell(surface, deployment, assertion), exercised_on=[surface]),
                meta(
                    Subject(
                        domain=Domain.LLM_TRANSLATION,
                        route=Route(surface),
                        providers=(_route(deployment).provider,),
                        models=(deployment.model,),
                        capabilities=(Capability.PROMPT_CACHING,),
                        mode=Mode.NONSTREAM,
                    )
                ),
            ),
        )
        for deployment in DEPLOYMENTS
    )


@dataclass(frozen=True, slots=True)
class Turn:
    response_id: str
    text: str
    cached_tokens: int


TurnSender: TypeAlias = Callable[[str, tuple[Turn, ...]], Turn]


def _system_prompt(marker: str) -> str:
    rules: Final = " ".join(f"Rule {index} is to answer in one short sentence." for index in range(RULES))
    return f"Session {marker}. {rules}"


def _question(turn: int) -> str:
    notes: Final = " ".join(
        f"Shift {turn} note {index} is that dock {index} stays closed." for index in range(NOTES_PER_QUESTION)
    )
    return f"{notes} In one short sentence, which dock does note 3 of shift {turn} mention?"


def _history(turns: tuple[Turn, ...]) -> tuple[tuple[str, str], ...]:
    return tuple((_question(index), turn.text) for index, turn in enumerate(turns))


def _chat_pair(question: str, answer: str) -> tuple[ChatCompletionMessageParam, ChatCompletionMessageParam]:
    return {"role": "user", "content": question}, {"role": "assistant", "content": answer}


def _chat_messages(prompt: str, turns: tuple[Turn, ...]) -> list[ChatCompletionMessageParam]:
    earlier: Final = itertools.chain.from_iterable(_chat_pair(question, answer) for question, answer in _history(turns))
    return [{"role": "system", "content": prompt}, *earlier, {"role": "user", "content": _question(len(turns))}]


def _messages_pair(question: str, answer: str) -> tuple[MessageParam, MessageParam]:
    return {"role": "user", "content": question}, {"role": "assistant", "content": answer}


def _messages_history(turns: tuple[Turn, ...]) -> list[MessageParam]:
    earlier: Final = itertools.chain.from_iterable(
        _messages_pair(question, answer) for question, answer in _history(turns)
    )
    return [*earlier, {"role": "user", "content": _question(len(turns))}]


def _responses_pair(question: str, answer: str) -> ResponseInputParam:
    return [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]


def _responses_input(prompt: str, turns: tuple[Turn, ...]) -> ResponseInputParam:
    earlier: Final = itertools.chain.from_iterable(
        _responses_pair(question, answer) for question, answer in _history(turns)
    )
    return [{"role": "system", "content": prompt}, *earlier, {"role": "user", "content": _question(len(turns))}]


@step("Send a /chat/completions conversation turn to {model}")
def chat_turn(client: OpenAI, model: str, prompt: str, turns: tuple[Turn, ...]) -> Turn:
    completion: Final = client.chat.completions.create(
        model=model,
        messages=_chat_messages(prompt, turns),
        reasoning_effort="low",
        extra_body=dict(NO_PROXY_CACHE),
    )
    usage: Final = completion.usage
    details: Final = usage.prompt_tokens_details if usage is not None else None
    return Turn(
        response_id=completion.id,
        text=completion.choices[0].message.content or "",
        cached_tokens=(details.cached_tokens or 0) if details is not None else 0,
    )


def chat_sender(sdk: SdkClients, key: str, model: str) -> TurnSender:
    return functools.partial(chat_turn, sdk.openai(key), model)


@step("Send a /v1/messages conversation turn to {model}")
def messages_turn(client: Anthropic, model: str, prompt: str, turns: tuple[Turn, ...]) -> Turn:
    message: Final = client.messages.create(
        model=model,
        max_tokens=MESSAGES_MAX_TOKENS,
        system=prompt,
        messages=_messages_history(turns),
        extra_body=dict(NO_PROXY_CACHE),
    )
    return Turn(
        response_id=message.id,
        text="".join(block.text for block in message.content if block.type == "text"),
        cached_tokens=message.usage.cache_read_input_tokens or 0,
    )


def messages_sender(sdk: SdkClients, key: str, model: str) -> TurnSender:
    return functools.partial(messages_turn, sdk.anthropic(key), model)


def _responses_turn(client: OpenAI, model: str, request_input: ResponseInputParam, previous: str | None) -> Turn:
    response: Final = client.responses.create(
        model=model,
        input=request_input,
        previous_response_id=previous,
        reasoning={"effort": "low"},
        extra_body=dict(NO_PROXY_CACHE),
    )
    usage: Final = response.usage
    return Turn(
        response_id=response.id,
        text=response.output_text,
        cached_tokens=usage.input_tokens_details.cached_tokens if usage is not None else 0,
    )


@step("Send a /v1/responses conversation turn to {model} with the whole conversation as input")
def responses_turn(client: OpenAI, model: str, prompt: str, turns: tuple[Turn, ...]) -> Turn:
    return _responses_turn(client, model, _responses_input(prompt, turns), None)


def responses_sender(sdk: SdkClients, key: str, model: str) -> TurnSender:
    return functools.partial(responses_turn, sdk.openai(key), model)


@step("Send a /v1/responses conversation turn to {model} that continues from the previous response id")
def chained_responses_turn(client: OpenAI, model: str, prompt: str, turns: tuple[Turn, ...]) -> Turn:
    if not turns:
        return _responses_turn(client, model, _responses_input(prompt, ()), None)
    return _responses_turn(client, model, [{"role": "user", "content": _question(len(turns))}], turns[-1].response_id)


def chained_responses_sender(sdk: SdkClients, key: str, model: str) -> TurnSender:
    return functools.partial(chained_responses_turn, sdk.openai(key), model)


def _continue(send: TurnSender, prompt: str, turns: tuple[Turn, ...]) -> tuple[Turn, ...]:
    if len(turns) == TURNS:
        return turns
    if turns:
        time.sleep(SECONDS_BETWEEN_TURNS)
    return _continue(send, prompt, (*turns, send(prompt, turns)))


def _reads_more_cached_tokens_every_turn(turns: tuple[Turn, ...]) -> bool:
    return all(earlier.cached_tokens < later.cached_tokens for earlier, later in itertools.pairwise(turns))


def _conversations_until_the_cache_grows(send: TurnSender, attempts: int) -> tuple[tuple[Turn, ...], ...]:
    turns: Final = _continue(send, _system_prompt(unique_marker()), ())
    if _reads_more_cached_tokens_every_turn(turns) or attempts <= 1:
        return (turns,)
    return (turns, *_conversations_until_the_cache_grows(send, attempts - 1))


@step("Add a prompt cache growth deployment that calls {deployment.model}")
def register(proxy: ProxyClient, resources: ResourceManager, deployment: LiteLLMParamsBody) -> str:
    model: Final = f"e2e-prompt-cache-growth-{deployment_id(deployment)}-{unique_marker()}"
    model_id: Final = proxy.create_model(model, deployment)
    resources.defer(lambda: proxy.delete_model(model_id))
    return model


def _cached_tokens(turns: tuple[Turn, ...]) -> list[int]:
    return [turn.cached_tokens for turn in turns]


def assert_cached_tokens_grow_every_turn(send: TurnSender) -> None:
    conversations: Final = _conversations_until_the_cache_grows(send, CONVERSATION_ATTEMPTS)
    turns: Final = conversations[-1]

    assert all(turn.text for turn in turns), turns
    assert _reads_more_cached_tokens_every_turn(turns), (
        f"cached input tokens per turn were {[_cached_tokens(conversation) for conversation in conversations]} "
        f"across {len(conversations)} conversations, one of them should read more on every turn than the turn before"
    )
