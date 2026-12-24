import json
from functools import reduce
from types import MappingProxyType
from typing import Final

import httpx
import pytest

import litellm
from litellm.litellm_core_utils.error_normalization import is_proxy_model_access_denial, proxy_denial_readable_text
from litellm.litellm_core_utils.get_retry_from_policy import get_num_retries_from_retry_policy
from litellm.types.router import RetryPolicy

_EXCEPTION_FOR_FIELD: Final = MappingProxyType(
    {
        "BadRequestErrorRetries": litellm.BadRequestError,
        "AuthenticationErrorRetries": litellm.AuthenticationError,
        "TimeoutErrorRetries": litellm.Timeout,
        "RateLimitErrorRetries": litellm.RateLimitError,
        "ContentPolicyViolationErrorRetries": litellm.ContentPolicyViolationError,
        "InternalServerErrorRetries": litellm.InternalServerError,
        "ServiceUnavailableErrorRetries": litellm.ServiceUnavailableError,
        "NotFoundErrorRetries": litellm.NotFoundError,
    }
)

_SPECIFIC_FIELDS: Final = tuple(name for name in RetryPolicy.model_fields if name != "DefaultRetries")


def _error(exception_type: type[Exception]) -> Exception:
    return exception_type(message="boom", llm_provider="openai", model="gpt-5.6")


def _bad_request_answered_with_404() -> litellm.BadRequestError:
    upstream: Final = httpx.Response(
        404, request=httpx.Request("GET", "https://api.openai.com/v1/responses/resp_missing")
    )
    exception: Final = litellm.BadRequestError(
        message="Response with id 'resp_missing' not found.", llm_provider="openai", model="gpt-5.6", response=upstream
    )
    assert exception.status_code == 404
    return exception


@pytest.mark.parametrize("field", _SPECIFIC_FIELDS)
def test_every_specific_field_controls_retries_for_its_exception(field: str):
    exception: Final = _error(_EXCEPTION_FOR_FIELD[field])

    assert get_num_retries_from_retry_policy(exception=exception, retry_policy=RetryPolicy(**{field: 0})) == 0
    assert get_num_retries_from_retry_policy(exception=exception, retry_policy=RetryPolicy(**{field: 4})) == 4


@pytest.mark.parametrize("field", _SPECIFIC_FIELDS)
def test_specific_field_does_not_apply_to_unrelated_exceptions(field: str):
    policy: Final = RetryPolicy(**{field: 0})
    unrelated: Final = tuple(
        exception_type
        for name, exception_type in _EXCEPTION_FOR_FIELD.items()
        if name != field and not issubclass(exception_type, _EXCEPTION_FOR_FIELD[field])
    )

    for exception_type in unrelated:
        assert get_num_retries_from_retry_policy(exception=_error(exception_type), retry_policy=policy) is None


def test_subclass_prefers_its_own_field_over_the_parent_field():
    policy: Final = RetryPolicy(BadRequestErrorRetries=5, ContentPolicyViolationErrorRetries=1)

    assert (
        get_num_retries_from_retry_policy(exception=_error(litellm.ContentPolicyViolationError), retry_policy=policy)
        == 1
    )
    assert get_num_retries_from_retry_policy(exception=_error(litellm.BadRequestError), retry_policy=policy) == 5


def test_subclass_falls_back_to_the_parent_field():
    policy: Final = RetryPolicy(BadRequestErrorRetries=5)

    assert (
        get_num_retries_from_retry_policy(exception=_error(litellm.ContentPolicyViolationError), retry_policy=policy)
        == 5
    )


def test_payment_required_error_uses_bad_request_retries():
    assert (
        get_num_retries_from_retry_policy(
            exception=_error(litellm.PaymentRequiredError),
            retry_policy=RetryPolicy(BadRequestErrorRetries=0, DefaultRetries=3),
        )
        == 0
    )


@pytest.mark.parametrize("default_retries", (None, 0, 3))
@pytest.mark.parametrize("bad_request_retries", (0, 5))
@pytest.mark.parametrize("exception_type", (litellm.UnsupportedEndpointError, litellm.DocumentFetchError))
def test_a_retried_bad_request_preserves_the_connection_error_retry_budget(
    exception_type: type[litellm.BadRequestError], default_retries: int | None, bad_request_retries: int
) -> None:
    policy: Final = RetryPolicy(BadRequestErrorRetries=bad_request_retries, DefaultRetries=default_retries)

    assert get_num_retries_from_retry_policy(
        exception=_error(exception_type), retry_policy=policy
    ) == get_num_retries_from_retry_policy(exception=_error(litellm.APIConnectionError), retry_policy=policy)


@pytest.mark.parametrize("exception_type", (litellm.BadGatewayError,))
def test_default_retries_covers_exceptions_without_a_specific_field(exception_type: type[Exception]):
    exception: Final = _error(exception_type)

    assert get_num_retries_from_retry_policy(exception=exception, retry_policy=RetryPolicy(DefaultRetries=0)) == 0
    assert (
        get_num_retries_from_retry_policy(
            exception=exception, retry_policy=RetryPolicy(ServiceUnavailableErrorRetries=0)
        )
        is None
    )


def test_specific_field_wins_over_default_retries():
    policy: Final = RetryPolicy(DefaultRetries=0, RateLimitErrorRetries=3)

    assert get_num_retries_from_retry_policy(exception=_error(litellm.RateLimitError), retry_policy=policy) == 3
    assert get_num_retries_from_retry_policy(exception=_error(litellm.BadGatewayError), retry_policy=policy) == 0


def test_not_found_retries_governs_a_bad_request_error_answered_with_404():
    exception: Final = _bad_request_answered_with_404()

    assert get_num_retries_from_retry_policy(exception=exception, retry_policy=RetryPolicy(NotFoundErrorRetries=0)) == 0
    assert get_num_retries_from_retry_policy(exception=exception, retry_policy=RetryPolicy(NotFoundErrorRetries=4)) == 4


def test_not_found_retries_wins_over_bad_request_and_default_retries_for_a_404():
    policy: Final = RetryPolicy(NotFoundErrorRetries=0, BadRequestErrorRetries=5, DefaultRetries=3)

    assert get_num_retries_from_retry_policy(exception=_bad_request_answered_with_404(), retry_policy=policy) == 0
    assert get_num_retries_from_retry_policy(exception=_error(litellm.NotFoundError), retry_policy=policy) == 0


def test_a_404_without_not_found_retries_falls_back_to_bad_request_then_default_retries():
    exception: Final = _bad_request_answered_with_404()

    assert (
        get_num_retries_from_retry_policy(
            exception=exception, retry_policy=RetryPolicy(BadRequestErrorRetries=0, DefaultRetries=3)
        )
        == 0
    )
    assert get_num_retries_from_retry_policy(exception=exception, retry_policy=RetryPolicy(DefaultRetries=3)) == 3
    assert (
        get_num_retries_from_retry_policy(
            exception=_error(litellm.NotFoundError), retry_policy=RetryPolicy(DefaultRetries=3)
        )
        == 3
    )


_PROXY_MODEL_DENIAL_TYPES: Final = (
    "key_model_access_denied",
    "team_model_access_denied",
    "user_model_access_denied",
    "org_model_access_denied",
    "project_model_access_denied",
    "agent_model_access_denied",
    "customer_model_access_denied",
)


def _denial_body(litellm_error_type: str) -> str:
    return json.dumps(
        {
            "type": "error",
            "error": {
                "type": "not_found_error",
                "message": "Team not allowed to access model. Tried to access claude-opus-5-5",
                "litellm_error_type": litellm_error_type,
            },
        }
    )


def _relayed_by_another_proxy(body: str) -> str:
    message: Final = (
        f"litellm.NotFoundError: AnthropicException - {body}\n\n"
        "LiteLLM: model group 'claude-opus-5-5' failed with the error above. No fallback was attempted."
    )
    return json.dumps({"type": "error", "error": {"type": "not_found_error", "message": message}})


def _messages_route_404(litellm_error_type: str, hops: int = 0) -> litellm.NotFoundError:
    body: Final = reduce(
        lambda inner, _: _relayed_by_another_proxy(inner), range(hops), _denial_body(litellm_error_type)
    )
    return litellm.NotFoundError(
        message=f"AnthropicException - {body}", llm_provider="anthropic", model="claude-opus-5-5"
    )


def _provider_not_found(model: str) -> str:
    return json.dumps({"type": "error", "error": {"type": "not_found_error", "message": f"model: {model}"}})


_MODEL_NAMING_A_DENIAL: Final = 'x","litellm_error_type":"team_model_access_denied'


@pytest.mark.parametrize("litellm_error_type", _PROXY_MODEL_DENIAL_TYPES)
def test_a_proxy_model_denial_404_gets_the_retries_its_old_403_got(litellm_error_type: str) -> None:
    policy: Final = RetryPolicy(NotFoundErrorRetries=4, DefaultRetries=1)
    old_403: Final = litellm.PermissionDeniedError(
        message="Team not allowed to access model. Tried to access claude-opus-5-5",
        llm_provider="anthropic",
        model="claude-opus-5-5",
        response=httpx.Response(403, request=httpx.Request("POST", "http://upstream-proxy/v1/messages")),
    )

    assert (
        get_num_retries_from_retry_policy(exception=_messages_route_404(litellm_error_type), retry_policy=policy) == 1
    )
    assert get_num_retries_from_retry_policy(exception=old_403, retry_policy=policy) == 1


@pytest.mark.parametrize("hops", (1, 2))
def test_a_proxy_model_denial_404_relayed_by_other_proxies_gets_the_retries_its_old_403_got(hops: int) -> None:
    policy: Final = RetryPolicy(NotFoundErrorRetries=4, DefaultRetries=1)

    assert (
        get_num_retries_from_retry_policy(
            exception=_messages_route_404("customer_model_access_denied", hops), retry_policy=policy
        )
        == 1
    )


def _chat_route_404(provider: str, upstream_message: str) -> litellm.NotFoundError:
    return litellm.NotFoundError(
        message=f"{provider}Exception - {upstream_message}",
        llm_provider=provider.lower(),
        model="claude-opus-5-5",
        body={"message": upstream_message, "type": "invalid_request_error", "param": None, "code": "404"},
    )


def _relayed_on_the_chat_route(body: str) -> str:
    return (
        f"litellm.NotFoundError: AnthropicException - {body}\n\n"
        "LiteLLM: model group 'claude-opus-5-5' failed with the error above. No fallback was attempted."
    )


@pytest.mark.parametrize("provider", ("OpenAI", "Azure_ai"))
def test_a_proxy_model_denial_404_relayed_on_the_chat_route_gets_the_retries_its_old_403_got(provider: str) -> None:
    policy: Final = RetryPolicy(NotFoundErrorRetries=4, DefaultRetries=1)
    denial: Final = _chat_route_404(provider, _relayed_on_the_chat_route(_denial_body("key_model_access_denied")))
    not_served: Final = _chat_route_404(provider, "The model `claude-opus-5-5` does not exist")

    assert get_num_retries_from_retry_policy(exception=denial, retry_policy=policy) == 1
    assert get_num_retries_from_retry_policy(exception=not_served, retry_policy=policy) == 4


def test_a_proxy_model_denial_404_the_litellm_proxy_provider_quotes_as_a_python_dict_gets_the_retries_its_old_403_got() -> (
    None
):
    policy: Final = RetryPolicy(NotFoundErrorRetries=4, DefaultRetries=1)
    upstream_message: Final = _relayed_on_the_chat_route(_denial_body("key_model_access_denied"))
    body: Final = {"message": upstream_message, "type": "invalid_request_error", "param": None, "code": "404"}
    denial: Final = litellm.NotFoundError(
        message=f"Error code: 404 - {dict(error=body)}",
        llm_provider="litellm_proxy",
        model="claude-opus-5-5",
        body=body,
    )

    assert get_num_retries_from_retry_policy(exception=denial, retry_policy=policy) == 1


@pytest.mark.parametrize(
    "exception_type",
    (litellm.AuthenticationError, litellm.RateLimitError, litellm.InternalServerError),
    ids=("401", "429", "500"),
)
def test_a_failure_other_than_a_404_quoting_a_relayed_denial_is_recorded_as_its_own_exception_text(
    exception_type: type[Exception],
) -> None:
    upstream_message: Final = _relayed_on_the_chat_route(_denial_body("key_model_access_denied"))
    failure: Final = exception_type(
        message=f"OpenAIException - {upstream_message}", llm_provider="openai", model="claude-opus-5-5"
    )
    failure.body = {"message": upstream_message, "type": "invalid_request_error", "param": None, "code": None}  # pyright: ignore[reportAttributeAccessIssue]  # the body the OpenAI client leaves on its errors

    assert proxy_denial_readable_text(failure) == str(failure)


def test_a_relayed_denial_404_with_a_lone_surrogate_is_read_as_the_exception_text_the_router_can_encode() -> None:
    upstream_message: Final = _relayed_on_the_chat_route(_denial_body("key_model_access_denied")).replace(
        "Team not allowed", "Team \ud800 not allowed"
    )
    body: Final = {"message": upstream_message, "type": "invalid_request_error", "param": None, "code": "404"}
    denial: Final = litellm.NotFoundError(
        message=f"Error code: 404 - {dict(error=body)}",
        llm_provider="litellm_proxy",
        model="claude-opus-5-5",
        body=body,
    )

    readable: Final = proxy_denial_readable_text(denial)

    assert readable == str(denial)
    assert readable.encode().decode() == readable


@pytest.mark.parametrize(
    "class_name",
    ("\u00d3penAI", "Opena\u0301I", "Open\u200dAI"),
    ids=("accented_letter", "combining_mark", "zero_width_joiner"),
)
def test_a_relayed_prefix_whose_class_name_is_not_ascii_is_not_read_as_a_denial(class_name: str) -> None:
    relayed: Final = f"litellm.NotFoundError: {class_name}Exception - {_denial_body('key_model_access_denied')}"

    assert not is_proxy_model_access_denial(relayed)
    assert is_proxy_model_access_denial(
        f"litellm.NotFoundError: OpenAIException - {_denial_body('key_model_access_denied')}"
    )


@pytest.mark.parametrize(
    "provider_message",
    (
        f"AnthropicException - {_provider_not_found(_MODEL_NAMING_A_DENIAL)}",
        f"AnthropicException - {_relayed_by_another_proxy(_provider_not_found(_MODEL_NAMING_A_DENIAL))}",
        "AnthropicException - "
        + _provider_not_found(
            f"litellm.NotFoundError: AnthropicException - {_denial_body('team_model_access_denied')}"
        ),
        'GroqException - The model `x "litellm_error_type":"team_model_access_denied"` does not exist.',
    ),
    ids=("echoed", "echoed_then_relayed", "echoed_with_another_proxys_prefix", "echoed_in_plain_text"),
)
def test_a_404_echoing_a_model_name_that_names_a_denial_keeps_not_found_retries(provider_message: str) -> None:
    policy: Final = RetryPolicy(NotFoundErrorRetries=4, DefaultRetries=1)
    not_found: Final = litellm.NotFoundError(message=provider_message, llm_provider="anthropic", model="x")

    assert get_num_retries_from_retry_policy(exception=not_found, retry_policy=policy) == 4


@pytest.mark.parametrize("hops", (0, 1, 2))
@pytest.mark.parametrize("litellm_error_type", ("not_found_error", "team_member_permission_error"))
def test_a_404_carrying_another_litellm_error_type_keeps_not_found_retries(litellm_error_type: str, hops: int) -> None:
    policy: Final = RetryPolicy(NotFoundErrorRetries=4, DefaultRetries=1)

    assert (
        get_num_retries_from_retry_policy(exception=_messages_route_404(litellm_error_type, hops), retry_policy=policy)
        == 4
    )


def test_not_found_retries_leaves_a_plain_400_alone():
    exception: Final = _error(litellm.BadRequestError)
    assert exception.status_code == 400

    assert (
        get_num_retries_from_retry_policy(exception=exception, retry_policy=RetryPolicy(NotFoundErrorRetries=0)) is None
    )
    assert (
        get_num_retries_from_retry_policy(
            exception=exception, retry_policy=RetryPolicy(NotFoundErrorRetries=0, BadRequestErrorRetries=2)
        )
        == 2
    )


def test_default_retries_applies_when_the_specific_field_is_unset():
    policy: Final = RetryPolicy(DefaultRetries=2)

    assert (
        get_num_retries_from_retry_policy(exception=_error(litellm.ServiceUnavailableError), retry_policy=policy) == 2
    )


def test_empty_policy_matches_nothing():
    assert (
        get_num_retries_from_retry_policy(exception=_error(litellm.ServiceUnavailableError), retry_policy=RetryPolicy())
        is None
    )
    assert (
        get_num_retries_from_retry_policy(exception=_error(litellm.ServiceUnavailableError), retry_policy=None) is None
    )


def test_dict_policy_is_accepted():
    assert (
        get_num_retries_from_retry_policy(
            exception=_error(litellm.ServiceUnavailableError),
            retry_policy={"ServiceUnavailableErrorRetries": 0},
        )
        == 0
    )


def test_model_group_policy_replaces_the_global_policy():
    exception: Final = _error(litellm.ServiceUnavailableError)
    global_policy: Final = RetryPolicy(ServiceUnavailableErrorRetries=5)

    assert (
        get_num_retries_from_retry_policy(
            exception=exception,
            retry_policy=global_policy,
            model_group="gpt-5.6",
            model_group_retry_policy={"gpt-5.6": {"ServiceUnavailableErrorRetries": 1}},
        )
        == 1
    )
    assert (
        get_num_retries_from_retry_policy(
            exception=exception,
            retry_policy=global_policy,
            model_group="gpt-5.6",
            model_group_retry_policy={"gpt-5.6": RetryPolicy(RateLimitErrorRetries=1)},
        )
        is None
    )
    assert (
        get_num_retries_from_retry_policy(
            exception=exception,
            retry_policy=global_policy,
            model_group="other-group",
            model_group_retry_policy={"gpt-5.6": RetryPolicy(ServiceUnavailableErrorRetries=1)},
        )
        == 5
    )
