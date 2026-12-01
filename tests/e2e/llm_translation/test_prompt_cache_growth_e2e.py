from __future__ import annotations

import itertools
import time
from collections.abc import Callable
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal, TypeAlias

import pytest
from _pytest.mark.structures import ParameterSet
from anthropic.types import MessageParam
from e2e_config import unique_marker
from e2e_metadata import Capability, Domain, Mode, Provider, Route, Subject, meta
from lifecycle import ResourceManager
from models import LiteLLMParamsBody
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
from openai.types.responses import ResponseInputParam
from proxy_client import ProxyClient
from sdk_clients import NO_PROXY_CACHE, SdkClients

pytestmark = [pytest.mark.e2e, pytest.mark.provider_live]

MODELS: Final = ("gpt-6.2-sol", "gpt-6.1-sol", "gpt-6-sol", "gpt-5.6-sol")
CONVERSATION_ATTEMPTS: Final = 3
SECONDS_BETWEEN_TURNS: Final = 3.0
RULES: Final = 160
# On 2026-11-25 OpenAI cached in 128-token steps and GPT-6.2 did not reuse the last ~75 tokens of the previous
# request (OpenAI usage.cached_tokens), so every question adds several times that
NOTES_PER_QUESTION: Final = 24
TURNS: Final = 3
MESSAGES_MAX_TOKENS: Final = 1024

Surface: TypeAlias = Literal["chat_completions", "messages", "responses"]


@dataclass(frozen=True, slots=True)
class Backend:
    id: str
    registry_route: str
    provider: Provider
    litellm_params: LiteLLMParamsBody
    skip_reason: str | None = None


SKIP_REASONS: Final = MappingProxyType(
    {
        "azure-gpt-6.2-sol": "The stage Azure resource is in East US 2, where Azure does not offer gpt-6.2-sol",
        "bedrock_mantle-gpt-6.2-sol": "Stage IAM lacks aws-marketplace:Subscribe for Mantle openai.gpt-6.2-sol",
    }
)


def _openai(model: str) -> Backend:
    return _backend(
        "openai",
        model,
        "openai",
        Provider.OPENAI,
        LiteLLMParamsBody(model=f"openai/{model}", api_key="os.environ/OPENAI_API_KEY"),
    )


def _azure(model: str) -> Backend:
    return _backend(
        "azure",
        model,
        "azure_openai",
        Provider.AZURE,
        LiteLLMParamsBody(
            model=f"azure/{model}", api_base="os.environ/AZURE_API_BASE", api_key="os.environ/AZURE_API_KEY"
        ),
    )


def _bedrock_mantle(model: str) -> Backend:
    return _backend(
        "bedrock_mantle",
        model,
        "bedrock_mantle",
        Provider.BEDROCK_MANTLE,
        LiteLLMParamsBody(model=f"bedrock_mantle/openai.{model}", aws_region_name="us-east-1"),
    )


def _backend(
    prefix: str, model: str, registry_route: str, provider: Provider, litellm_params: LiteLLMParamsBody
) -> Backend:
    backend_id: Final = f"{prefix}-{model}"
    return Backend(backend_id, registry_route, provider, litellm_params, skip_reason=SKIP_REASONS.get(backend_id))


BACKENDS: Final = tuple(
    provider(model) for provider, model in itertools.product((_openai, _azure, _bedrock_mantle), MODELS)
)


def _backends(surface: Surface, assertion: str) -> tuple[ParameterSet, ...]:
    return tuple(
        pytest.param(
            backend,
            id=backend.id,
            marks=(
                pytest.mark.covers(
                    f"llm.{surface}.{backend.registry_route}.prompt_cache_5m.nonstream.{assertion}",
                    exercised_on=[surface],
                ),
                meta(
                    Subject(
                        domain=Domain.LLM_TRANSLATION,
                        route=Route(surface),
                        providers=(backend.provider,),
                        models=(backend.litellm_params.model,),
                        capabilities=(Capability.PROMPT_CACHING,),
                        mode=Mode.NONSTREAM,
                    )
                ),
                *((pytest.mark.skip(reason=backend.skip_reason),) if backend.skip_reason else ()),
            ),
        )
        for backend in BACKENDS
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


def _chat_sender(sdk: SdkClients, key: str, model: str) -> TurnSender:
    client: Final = sdk.openai(key)

    def send(prompt: str, turns: tuple[Turn, ...]) -> Turn:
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

    return send


def _messages_sender(sdk: SdkClients, key: str, model: str) -> TurnSender:
    client: Final = sdk.anthropic(key)

    def send(prompt: str, turns: tuple[Turn, ...]) -> Turn:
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

    return send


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


def _responses_sender(sdk: SdkClients, key: str, model: str) -> TurnSender:
    client: Final = sdk.openai(key)

    def send(prompt: str, turns: tuple[Turn, ...]) -> Turn:
        return _responses_turn(client, model, _responses_input(prompt, turns), None)

    return send


def _chained_responses_sender(sdk: SdkClients, key: str, model: str) -> TurnSender:
    client: Final = sdk.openai(key)

    def send(prompt: str, turns: tuple[Turn, ...]) -> Turn:
        if not turns:
            return _responses_turn(client, model, _responses_input(prompt, ()), None)
        return _responses_turn(
            client, model, [{"role": "user", "content": _question(len(turns))}], turns[-1].response_id
        )

    return send


def _continue(send: TurnSender, prompt: str, turns: tuple[Turn, ...]) -> tuple[Turn, ...]:
    if len(turns) == TURNS:
        return turns
    if turns:
        time.sleep(SECONDS_BETWEEN_TURNS)
    return _continue(send, prompt, (*turns, send(prompt, turns)))


def _reads_more_cached_tokens_every_turn(turns: tuple[Turn, ...]) -> bool:
    return all(earlier.cached_tokens < later.cached_tokens for earlier, later in itertools.pairwise(turns))


def _converse_until_the_cache_grows(send: TurnSender, attempts: int) -> tuple[Turn, ...]:
    turns: Final = _continue(send, _system_prompt(unique_marker()), ())
    if _reads_more_cached_tokens_every_turn(turns) or attempts <= 1:
        return turns
    return _converse_until_the_cache_grows(send, attempts - 1)


def _register(proxy: ProxyClient, resources: ResourceManager, backend: Backend) -> str:
    model: Final = f"e2e-prompt-cache-growth-{backend.id}-{unique_marker()}"
    model_id: Final = proxy.create_model(model, backend.litellm_params)
    resources.defer(lambda: proxy.delete_model(model_id))
    return model


def _assert_cached_tokens_grow_every_turn(send: TurnSender) -> None:
    turns: Final = _converse_until_the_cache_grows(send, CONVERSATION_ATTEMPTS)

    assert all(turn.text for turn in turns), turns
    assert _reads_more_cached_tokens_every_turn(turns), (
        f"cached input tokens per turn were {[turn.cached_tokens for turn in turns]} "
        f"in the best of {CONVERSATION_ATTEMPTS} conversations, every turn should read more than the one before it"
    )


class TestPromptCacheGrowsEveryTurn:
    @pytest.mark.parametrize("backend", _backends("chat_completions", "cached_tokens_grow_every_turn"))
    def test_chat_completions_conversation_reads_more_cached_tokens_every_turn(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, backend: Backend
    ) -> None:
        key: Final = resources.key()
        _assert_cached_tokens_grow_every_turn(_chat_sender(sdk, key, _register(proxy, resources, backend)))

    @pytest.mark.parametrize("backend", _backends("messages", "cached_tokens_grow_every_turn"))
    def test_messages_conversation_reads_more_cached_tokens_every_turn(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, backend: Backend
    ) -> None:
        key: Final = resources.key()
        _assert_cached_tokens_grow_every_turn(_messages_sender(sdk, key, _register(proxy, resources, backend)))

    @pytest.mark.parametrize("backend", _backends("responses", "cached_tokens_grow_every_turn"))
    def test_responses_conversation_reads_more_cached_tokens_every_turn(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, backend: Backend
    ) -> None:
        key: Final = resources.key()
        _assert_cached_tokens_grow_every_turn(_responses_sender(sdk, key, _register(proxy, resources, backend)))

    @pytest.mark.parametrize("backend", _backends("responses", "cached_tokens_grow_with_previous_response_id"))
    def test_responses_conversation_continued_by_previous_response_id_reads_more_cached_tokens_every_turn(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, backend: Backend
    ) -> None:
        key: Final = resources.key()
        _assert_cached_tokens_grow_every_turn(_chained_responses_sender(sdk, key, _register(proxy, resources, backend)))
