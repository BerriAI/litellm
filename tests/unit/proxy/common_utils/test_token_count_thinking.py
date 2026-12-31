import itertools
from collections.abc import Iterable, Iterator, Mapping
from typing import Final

import pytest

from litellm.proxy.common_utils.token_count_settings import (
    ALL_THINKING_SWITCHES,
    DEFAULT_RESPONSES_THINKING_SWITCHES,
)
from litellm.llms.anthropic.messages.native.handler import native_messages_config
from litellm.llms.anthropic.messages.native.transformation import AnthropicMessagesConfig
from litellm.proxy.common_utils.token_count_thinking import (
    ChatCount,
    CountedDeployment,
    CountedRequest,
    MessagesCount,
    NativeMessages,
    ResponsesCount,
    host_reasoning_effort,
    thinks,
)
from litellm.types.token_count import TokenCountThinkingSwitch


@pytest.mark.parametrize(
    ("params", "expected"),
    [
        ({}, True),
        ({"reasoning_effort": "none"}, False),
        ({"thinking": {"type": "disabled"}}, False),
        ({"extra_body": {"reasoning": {"enabled": False}}}, False),
        ({"reasoning": {"effort": "none"}, "extra_body": {"reasoning": {"effort": "high"}}}, True),
    ],
)
def test_a_deployment_with_no_known_provider_reads_thinking_from_the_request_as_sent(
    params: Mapping[str, object], expected: bool
) -> None:
    deployment: Final = CountedDeployment(
        model="self-hosted-deepseek",
        custom_llm_provider=None,
        params={},
        model_info=None,
        base_model=None,
        model_group=None,
        drop_params=True,
        additional_drop_params=(),
        allowed_openai_params=(),
        thinks_by_default=True,
        host_switches=ALL_THINKING_SWITCHES,
        responses_host_switches=DEFAULT_RESPONSES_THINKING_SWITCHES,
    )

    assert thinks(ChatCount(params=params), deployment) is expected


@pytest.mark.parametrize(
    ("deployment_params", "request_body", "host_switches", "expected"),
    [
        ({"extra_body": {"reasoning": {"effort": "none"}}}, {}, ALL_THINKING_SWITCHES, False),
        ({}, {"reasoning": {"effort": "none"}, "extra_body": {"reasoning": {"effort": "high"}}}, ALL_THINKING_SWITCHES, True),
        ({}, {"reasoning_effort": "none"}, ALL_THINKING_SWITCHES, False),
        ({}, {"extra_body": {"chat_template_kwargs": {"thinking": False}}}, ALL_THINKING_SWITCHES, True),
        ({}, {"extra_body": {"reasoning": {"enabled": False}}}, ALL_THINKING_SWITCHES, True),
        ({}, {"chat_template_kwargs": {"thinking": False}}, ALL_THINKING_SWITCHES, True),
        ({"reasoning_effort": "none"}, {"reasoning": {"summary": "auto"}}, ALL_THINKING_SWITCHES, True),
        ({"reasoning_effort": "none"}, {}, ALL_THINKING_SWITCHES, False),
        ({}, {"reasoning": {"effort": "none"}}, frozenset(), False),
    ],
)
def test_a_native_responses_count_reads_thinking_from_the_body_the_host_receives(
    deployment_params: Mapping[str, object],
    request_body: Mapping[str, object],
    host_switches: frozenset[TokenCountThinkingSwitch],
    expected: bool,
) -> None:
    deployment: Final = CountedDeployment(
        model="deepseek-v4.1-flash",
        custom_llm_provider="openai",
        params=deployment_params,
        model_info=None,
        base_model=None,
        model_group=None,
        drop_params=True,
        additional_drop_params=(),
        allowed_openai_params=(),
        thinks_by_default=True,
        host_switches=host_switches,
        responses_host_switches=DEFAULT_RESPONSES_THINKING_SWITCHES,
    )

    assert thinks(ResponsesCount(request=request_body, native=True), deployment) is expected


@pytest.mark.parametrize(
    ("request_body", "declared_levels", "expected"),
    [
        ({"reasoning": {"effort": "none"}}, ["high"], True),
        ({"reasoning_effort": "none"}, ["high"], True),
        ({"reasoning": {"effort": "none", "summary": "auto"}}, ["high"], True),
        ({"reasoning": {"effort": "none"}}, ["none", "high"], False),
        ({"reasoning": {"effort": "none"}}, None, False),
        ({"reasoning_effort": {"effort": "none"}}, None, False),
        ({"reasoning_effort": {"effort": "none", "summary": "auto"}}, ["none", "high"], False),
        ({"reasoning_effort": {"effort": "none"}}, ["high"], True),
        ({"reasoning_effort": {"effort": "high"}}, None, True),
    ],
)
def test_a_native_responses_count_reads_the_reasoning_level_the_deployment_lets_through(
    request_body: Mapping[str, object],
    declared_levels: list[str] | None,
    expected: bool,
) -> None:
    deployment: Final = CountedDeployment(
        model="accounts/fireworks/models/deepseek-v4p1-flash-1017",
        custom_llm_provider="fireworks_ai",
        params={},
        model_info=None if declared_levels is None else {"reasoning_effort_levels": declared_levels},
        base_model=None,
        model_group=None,
        drop_params=True,
        additional_drop_params=(),
        allowed_openai_params=(),
        thinks_by_default=True,
        host_switches=ALL_THINKING_SWITCHES,
        responses_host_switches=DEFAULT_RESPONSES_THINKING_SWITCHES,
    )

    assert thinks(ResponsesCount(request=request_body, native=True), deployment) is expected


_REASONING_OBJECT_SWITCHES: Final[frozenset[TokenCountThinkingSwitch]] = frozenset(
    {"reasoning.effort", "reasoning.enabled"}
)


@pytest.mark.parametrize(
    ("request_body", "responses_host_switches", "expected"),
    [
        ({"reasoning": {"enabled": False}}, _REASONING_OBJECT_SWITCHES, False),
        ({"reasoning": {"enabled": False}}, DEFAULT_RESPONSES_THINKING_SWITCHES, True),
        ({"extra_body": {"reasoning": {"enabled": False}}}, _REASONING_OBJECT_SWITCHES, False),
        ({"reasoning": {"enabled": True}}, _REASONING_OBJECT_SWITCHES, True),
        ({"reasoning": {"effort": "none"}}, frozenset({"reasoning.enabled"}), True),
        ({"reasoning": {"effort": "none"}}, _REASONING_OBJECT_SWITCHES, False),
    ],
)
def test_a_native_responses_count_reads_only_the_fields_the_host_reads_on_its_responses_endpoint(
    request_body: Mapping[str, object],
    responses_host_switches: frozenset[TokenCountThinkingSwitch],
    expected: bool,
) -> None:
    deployment: Final = CountedDeployment(
        model="deepseek-v4.1-flash",
        custom_llm_provider="openai",
        params={},
        model_info=None,
        base_model=None,
        model_group=None,
        drop_params=True,
        additional_drop_params=(),
        allowed_openai_params=(),
        thinks_by_default=True,
        host_switches=ALL_THINKING_SWITCHES,
        responses_host_switches=responses_host_switches,
    )

    assert thinks(ResponsesCount(request=request_body, native=True), deployment) is expected


@pytest.mark.parametrize(
    ("additional_drop_params", "request_body", "expected"),
    [
        (("reasoning",), {"reasoning": {"effort": "none"}}, True),
        (("reasoning",), {"reasoning_effort": "none"}, True),
        (("reasoning.effort",), {"reasoning": {"effort": "none", "summary": "auto"}}, True),
        (("reasoning.summary",), {"reasoning": {"effort": "none", "summary": "auto"}}, False),
    ],
)
def test_a_native_responses_count_reads_thinking_from_the_body_left_after_the_deployment_drops_fields(
    additional_drop_params: tuple[str, ...],
    request_body: Mapping[str, object],
    expected: bool,
) -> None:
    deployment: Final = CountedDeployment(
        model="deepseek-v4.1-flash",
        custom_llm_provider="openai",
        params={},
        model_info=None,
        base_model=None,
        model_group=None,
        drop_params=True,
        additional_drop_params=additional_drop_params,
        allowed_openai_params=(),
        thinks_by_default=True,
        host_switches=ALL_THINKING_SWITCHES,
        responses_host_switches=DEFAULT_RESPONSES_THINKING_SWITCHES,
    )

    assert thinks(ResponsesCount(request=request_body, native=True), deployment) is expected


_UNMATCHED_NESTED_DROPS: Final = tuple(f"extra_body.unused_{index}" for index in range(2_000))


class _DeepCopyCountingTurn:
    def __init__(self, copies: Iterator[int]) -> None:
        self._copies: Final = copies

    def __deepcopy__(self, memo: dict[int, object]) -> "_DeepCopyCountingTurn":
        next(self._copies)
        return self


def _thinking_and_body_copies(additional_drop_params: tuple[str, ...]) -> tuple[bool, int]:
    copies: Final = itertools.count()
    deployment: Final = CountedDeployment(
        model="deepseek-ai/DeepSeek-V4.1-Flash",
        custom_llm_provider="together_ai",
        params={},
        model_info=None,
        base_model=None,
        model_group=None,
        drop_params=True,
        additional_drop_params=additional_drop_params,
        allowed_openai_params=(),
        thinks_by_default=True,
        host_switches=ALL_THINKING_SWITCHES,
        responses_host_switches=DEFAULT_RESPONSES_THINKING_SWITCHES,
    )
    request: Final = ChatCount(
        params={
            "extra_body": {
                "chat_template_kwargs": {"thinking": False},
                "history": [_DeepCopyCountingTurn(copies)],
            }
        }
    )
    counted_as_thinking: Final = thinks(request, deployment)
    return counted_as_thinking, next(copies)


@pytest.mark.parametrize(("matched_drops", "expected"), [((), False), (("extra_body.chat_template_kwargs",), True)])
def test_a_chat_count_copies_the_body_as_often_with_thousands_of_nested_drop_paths_as_with_one(
    matched_drops: tuple[str, ...], expected: bool
) -> None:
    with_one_path: Final = _thinking_and_body_copies((*_UNMATCHED_NESTED_DROPS[:1], *matched_drops))
    with_thousands: Final = _thinking_and_body_copies((*_UNMATCHED_NESTED_DROPS, *matched_drops))

    assert with_thousands[0] is expected
    assert with_thousands == with_one_path


_UNMATCHED_WILDCARD_DROPS: Final = tuple(f"extra_body.items[*].unused_{index}" for index in range(2_000))


class _IterationCountingList(list[object]):
    def __init__(self, items: Iterable[object], iterations: Iterator[int]) -> None:
        super().__init__(items)
        self._iterations: Final = iterations

    def __deepcopy__(self, memo: dict[int, object]) -> "_IterationCountingList":
        return self

    def __iter__(self) -> Iterator[object]:
        next(self._iterations)
        return super().__iter__()


def _thinking_and_array_walks(additional_drop_params: tuple[str, ...]) -> tuple[bool, int]:
    iterations: Final = itertools.count()
    deployment: Final = CountedDeployment(
        model="deepseek-ai/DeepSeek-V4.1-Flash",
        custom_llm_provider="together_ai",
        params={},
        model_info=None,
        base_model=None,
        model_group=None,
        drop_params=True,
        additional_drop_params=additional_drop_params,
        allowed_openai_params=(),
        thinks_by_default=True,
        host_switches=ALL_THINKING_SWITCHES,
        responses_host_switches=DEFAULT_RESPONSES_THINKING_SWITCHES,
    )
    request: Final = ChatCount(
        params={
            "extra_body": {
                "chat_template_kwargs": {"thinking": False},
                "items": _IterationCountingList(({"key": index} for index in range(3)), iterations),
            }
        }
    )
    counted_as_thinking: Final = thinks(request, deployment)
    return counted_as_thinking, next(iterations)


@pytest.mark.parametrize(("matched_drops", "expected"), [((), False), (("extra_body.chat_template_kwargs",), True)])
def test_a_chat_count_walks_an_array_it_never_reads_as_often_with_thousands_of_wildcard_drop_paths_as_with_one(
    matched_drops: tuple[str, ...], expected: bool
) -> None:
    with_one_path: Final = _thinking_and_array_walks((*_UNMATCHED_WILDCARD_DROPS[:1], *matched_drops))
    with_thousands: Final = _thinking_and_array_walks((*_UNMATCHED_WILDCARD_DROPS, *matched_drops))

    assert with_thousands[0] is expected
    assert with_thousands == with_one_path


def _counted_deployment(model: str, custom_llm_provider: str, *, thinks_by_default: bool) -> CountedDeployment:
    return CountedDeployment(
        model=model,
        custom_llm_provider=custom_llm_provider,
        params={},
        model_info=None,
        base_model=None,
        model_group=None,
        drop_params=True,
        additional_drop_params=(),
        allowed_openai_params=(),
        thinks_by_default=thinks_by_default,
        host_switches=ALL_THINKING_SWITCHES,
        responses_host_switches=DEFAULT_RESPONSES_THINKING_SWITCHES,
    )


_NATIVE_CLAUDE: Final = NativeMessages(config=AnthropicMessagesConfig(), custom_llm_provider="anthropic")


@pytest.mark.parametrize(
    ("options", "params", "thinks_by_default", "expected"),
    [
        ({"thinking": {"type": "enabled", "budget_tokens": 2048}}, {}, False, True),
        ({"thinking": {"type": "disabled"}}, {}, True, False),
        ({}, {"reasoning_effort": "extreme"}, True, True),
        ({}, {"reasoning_effort": "extreme"}, False, False),
    ],
)
def test_a_native_messages_count_reads_thinking_from_the_body_the_host_receives_and_its_default_when_it_would_reject(
    options: Mapping[str, object], params: Mapping[str, object], thinks_by_default: bool, expected: bool
) -> None:
    deployment: Final = _counted_deployment("claude-sonnet-4-6", "anthropic", thinks_by_default=thinks_by_default)

    assert thinks(MessagesCount(options=options, params=params, native=_NATIVE_CLAUDE), deployment) is expected


_ENABLED_THINKING: Final = {"thinking": {"type": "enabled", "budget_tokens": 1024}}


@pytest.mark.parametrize(
    ("request_", "expected"),
    [
        (ChatCount(params={"reasoning_effort": "high"}), "high"),
        (ChatCount(params={"reasoning_effort": "high", "extra_body": {"reasoning_effort": "none"}}), "none"),
        (MessagesCount(options=_ENABLED_THINKING, params={}, native=None), "low"),
        (MessagesCount(options={"thinking": {"type": "enabled"}}, params={}, native=None), "low"),
        (MessagesCount(options={"thinking": {"type": "enabled", "budget_tokens": 0}}, params={}, native=None), "low"),
        (ResponsesCount(request={"reasoning": {"effort": "high"}}, native=False), "high"),
        (ResponsesCount(request={"reasoning": {"effort": "high"}}, native=True), None),
    ],
)
def test_a_count_sends_the_reasoning_effort_of_the_chat_request_the_host_gets(
    request_: CountedRequest, expected: str | None
) -> None:
    deployment: Final = _counted_deployment("deepseek-v4-1-flash-1017", "mistral", thinks_by_default=True)

    assert host_reasoning_effort(request_, deployment) == expected


def test_a_count_sends_no_chat_reasoning_effort_for_a_messages_request_the_host_takes_natively() -> None:
    config: Final = native_messages_config("deepseek-v4-flash", "deepseek", None, None)
    assert config is not None
    request: Final = MessagesCount(
        options=_ENABLED_THINKING,
        params={"reasoning_effort": "high"},
        native=NativeMessages(config=config, custom_llm_provider="deepseek"),
    )

    deployment: Final = _counted_deployment("deepseek-v4-flash", "deepseek", thinks_by_default=True)

    assert host_reasoning_effort(request, deployment) is None

