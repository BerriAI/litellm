from __future__ import annotations

import datetime

import httpx
import openai
import pytest
import respx

import litellm
from litellm import exceptions as litellm_exceptions
from litellm.exceptions import (
    LITELLM_EXCEPTION_TYPES,
    VECTOR_STORE_SEARCH_FAILED_CODE,
    APIConnectionError,
    APIError,
    APIResponseValidationError,
    AuthenticationError,
    BadGatewayError,
    BadRequestError,
    BlockedPiiEntityError,
    BudgetExceededError,
    CallerCredentialAuthenticationError,
    CallerCredentialRateLimitError,
    ContentPolicyViolationError,
    ContextWindowExceededError,
    DeploymentCredentialAuthenticationError,
    DocumentFetchError,
    EndpointNotSupportedByModelError,
    GuardrailRaisedException,
    ImageFetchError,
    InternalServerError,
    InvalidRequestError,
    JSONSchemaValidationError,
    LiteLLMUnknownProvider,
    MalformedRequestFieldError,
    MidStreamFallbackError,
    MissingMessageRoleError,
    MissingResponsesMessageRoleError,
    MockException,
    ModelNotMappedError,
    ModifyResponseException,
    NotFoundError,
    OpenAIError,
    PaymentRequiredError,
    PermissionDeniedError,
    RateLimitError,
    RateLimitErrorCategory,
    RateLimitType,
    RejectedRequestError,
    RequestOverDeploymentTpmError,
    SensitiveDataRouteException,
    ServiceUnavailableError,
    SyncRequestOverDeploymentTpmError,
    Timeout,
    UnknownPreviousResponseError,
    UnprocessableEntityError,
    UnresolvablePreviousResponseError,
    UnsupportedEndpointError,
    UnsupportedParamsError,
    VectorStoreSearchError,
    error_response_without_credentials,
    is_stream_ttft_expiry,
    logged_class_name,
    validate_rate_limit_category,
    validate_rate_limit_type,
    with_provider_reply,
)
from tests._support.sdk_blackbox import disable_aiohttp_transport

OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"


def _httpx_response(
    status_code: int,
    *,
    body: bytes = b'{"error": "boom"}',
    url: str = OPENAI_CHAT_URL,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    return httpx.Response(
        status_code=status_code,
        content=body,
        headers=headers,
        request=httpx.Request("POST", url),
    )


REEXPORTED_EXCEPTION_NAMES = (
    "APIConnectionError",
    "APIError",
    "APIResponseValidationError",
    "AuthenticationError",
    "BadGatewayError",
    "BadRequestError",
    "BudgetExceededError",
    "CallerCredentialAuthenticationError",
    "CallerCredentialRateLimitError",
    "ContentPolicyViolationError",
    "ContextWindowExceededError",
    "DocumentFetchError",
    "ImageFetchError",
    "InternalServerError",
    "InvalidRequestError",
    "JSONSchemaValidationError",
    "LiteLLMUnknownProvider",
    "MalformedRequestFieldError",
    "MissingMessageRoleError",
    "MockException",
    "ModelNotMappedError",
    "NotFoundError",
    "OpenAIError",
    "PaymentRequiredError",
    "PermissionDeniedError",
    "RateLimitError",
    "RequestOverDeploymentTpmError",
    "ServiceUnavailableError",
    "Timeout",
    "UnprocessableEntityError",
    "UnsupportedEndpointError",
    "UnsupportedParamsError",
    "VectorStoreSearchError",
)


@pytest.mark.parametrize("name", REEXPORTED_EXCEPTION_NAMES)
def test_exception_reexported_on_top_level_litellm(name: str) -> None:
    exc_from_module = getattr(litellm_exceptions, name)
    exc_from_root = getattr(litellm, name)
    assert exc_from_root is exc_from_module
    assert issubclass(exc_from_root, Exception)


@pytest.mark.parametrize(
    ("exc_cls", "expected_bases"),
    [
        (AuthenticationError, (openai.AuthenticationError, openai.APIStatusError, openai.APIError)),
        (CallerCredentialAuthenticationError, (AuthenticationError, openai.AuthenticationError)),
        (DeploymentCredentialAuthenticationError, (AuthenticationError, openai.AuthenticationError)),
        (NotFoundError, (openai.NotFoundError, openai.APIStatusError, openai.APIError)),
        (BadRequestError, (openai.BadRequestError, openai.APIStatusError, openai.APIError)),
        (ImageFetchError, (BadRequestError, openai.BadRequestError)),
        (VectorStoreSearchError, (BadRequestError, openai.BadRequestError)),
        (MalformedRequestFieldError, (BadRequestError, openai.BadRequestError)),
        (MissingMessageRoleError, (MalformedRequestFieldError, BadRequestError)),
        (MissingResponsesMessageRoleError, (MissingMessageRoleError, BadRequestError)),
        (UnresolvablePreviousResponseError, (MalformedRequestFieldError, BadRequestError)),
        (UnknownPreviousResponseError, (UnresolvablePreviousResponseError, BadRequestError)),
        (UnsupportedEndpointError, (BadRequestError, openai.BadRequestError)),
        (DocumentFetchError, (BadRequestError, openai.BadRequestError)),
        (EndpointNotSupportedByModelError, (BadRequestError, openai.BadRequestError)),
        (UnprocessableEntityError, (openai.UnprocessableEntityError, openai.APIStatusError)),
        (Timeout, (openai.APITimeoutError, openai.APIConnectionError, openai.APIError)),
        (PermissionDeniedError, (openai.PermissionDeniedError, openai.APIStatusError)),
        (RateLimitError, (openai.RateLimitError, openai.APIStatusError)),
        (CallerCredentialRateLimitError, (RateLimitError, openai.RateLimitError)),
        (RequestOverDeploymentTpmError, (RateLimitError, openai.RateLimitError)),
        (SyncRequestOverDeploymentTpmError, (RequestOverDeploymentTpmError, RateLimitError, ValueError)),
        (ContextWindowExceededError, (BadRequestError, openai.BadRequestError)),
        (PaymentRequiredError, (BadRequestError, openai.BadRequestError)),
        (RejectedRequestError, (BadRequestError, openai.BadRequestError)),
        (ContentPolicyViolationError, (BadRequestError, openai.BadRequestError)),
        (ServiceUnavailableError, (openai.APIStatusError, openai.APIError)),
        (BadGatewayError, (openai.APIStatusError, openai.APIError)),
        (InternalServerError, (openai.InternalServerError, openai.APIStatusError)),
        (APIError, (openai.APIError, openai.OpenAIError)),
        (APIConnectionError, (openai.APIConnectionError, openai.APIError)),
        (APIResponseValidationError, (openai.APIResponseValidationError, openai.APIError)),
        (JSONSchemaValidationError, (APIResponseValidationError, openai.APIResponseValidationError)),
        (OpenAIError, (openai.OpenAIError, Exception)),
        (UnsupportedParamsError, (BadRequestError, openai.BadRequestError)),
        (InvalidRequestError, (openai.BadRequestError, openai.APIStatusError)),
        (MockException, (openai.APIError, openai.OpenAIError)),
        (LiteLLMUnknownProvider, (BadRequestError, openai.BadRequestError)),
        (MidStreamFallbackError, (ServiceUnavailableError, openai.APIStatusError)),
        (BudgetExceededError, (Exception,)),
        (ModelNotMappedError, (Exception,)),
        (GuardrailRaisedException, (Exception,)),
        (BlockedPiiEntityError, (Exception,)),
        (ModifyResponseException, (Exception,)),
        (SensitiveDataRouteException, (Exception,)),
    ],
)
def test_exception_inheritance_hierarchy(
    exc_cls: type[BaseException],
    expected_bases: tuple[type[BaseException], ...],
) -> None:
    for base in expected_bases:
        assert issubclass(exc_cls, base), f"{exc_cls.__name__} must subclass {base.__name__}"


def test_litellm_exception_types_registry_contains_core_openai_compatible_errors() -> None:
    expected = {
        AuthenticationError,
        NotFoundError,
        BadRequestError,
        UnprocessableEntityError,
        UnsupportedParamsError,
        UnsupportedEndpointError,
        DocumentFetchError,
        Timeout,
        PermissionDeniedError,
        RateLimitError,
        ContextWindowExceededError,
        PaymentRequiredError,
        RejectedRequestError,
        ContentPolicyViolationError,
        InternalServerError,
        ServiceUnavailableError,
        BadGatewayError,
        APIError,
        APIConnectionError,
        APIResponseValidationError,
        OpenAIError,
        JSONSchemaValidationError,
    }
    assert expected.issubset(set(LITELLM_EXCEPTION_TYPES))


@pytest.mark.parametrize(
    ("exc_cls", "expected_status", "expected_prefix"),
    [
        (AuthenticationError, 401, "litellm.AuthenticationError: "),
        (NotFoundError, 404, "litellm.NotFoundError: "),
        (BadRequestError, 400, "litellm.BadRequestError: "),
        (ServiceUnavailableError, 503, "litellm.ServiceUnavailableError: "),
        (BadGatewayError, 502, "litellm.BadGatewayError: "),
        (InternalServerError, 500, "litellm.InternalServerError: "),
    ],
)
def test_status_exceptions_fields_str_and_repr(
    exc_cls: type[Exception],
    expected_status: int,
    expected_prefix: str,
) -> None:
    response = _httpx_response(expected_status)
    err_no_retries = exc_cls(
        message="upstream rejected",
        llm_provider="openai",
        model="gpt-4o-mini",
        response=response,
        litellm_debug_info="debug-trace-1",
    )
    assert err_no_retries.status_code == expected_status
    assert err_no_retries.message == f"{expected_prefix}upstream rejected"
    assert err_no_retries.llm_provider == "openai"
    assert err_no_retries.model == "gpt-4o-mini"
    assert err_no_retries.litellm_debug_info == "debug-trace-1"
    assert err_no_retries.num_retries is None
    assert err_no_retries.max_retries is None
    assert isinstance(err_no_retries.response, httpx.Response)
    assert str(err_no_retries) == err_no_retries.message
    assert repr(err_no_retries) == err_no_retries.message

    err_with_retries = exc_cls(
        message="upstream rejected",
        llm_provider="openai",
        model="gpt-4o-mini",
        response=None,
        max_retries=3,
        num_retries=2,
    )
    expected_str = f"{expected_prefix}upstream rejected LiteLLM Retried: 2 times, LiteLLM Max Retries: 3"
    assert str(err_with_retries) == expected_str
    assert repr(err_with_retries) == expected_str
    assert isinstance(err_with_retries.response, httpx.Response)


def test_bad_request_error_reuses_valid_response_and_falls_back_for_unattached_response() -> None:
    attached = _httpx_response(400)
    err_attached = BadRequestError(message="bad", model="gpt-4o-mini", llm_provider="openai", response=attached)
    assert err_attached.response is attached

    detached = httpx.Response(400)
    err_detached = BadRequestError(message="bad", model="gpt-4o-mini", llm_provider="openai", response=detached)
    assert err_detached.response is not detached
    assert err_detached.response.status_code == 400


def test_unprocessable_entity_and_permission_denied_errors() -> None:
    resp_422 = _httpx_response(422)
    err_422 = UnprocessableEntityError(
        message="validation failed",
        model="gpt-4o-mini",
        llm_provider="openai",
        response=resp_422,
        litellm_debug_info="dbg",
        max_retries=2,
        num_retries=1,
    )
    assert err_422.status_code == 422
    assert err_422.message == "litellm.UnprocessableEntityError: validation failed"
    assert "LiteLLM Retried: 1 times, LiteLLM Max Retries: 2" in str(err_422)
    assert repr(err_422) == str(err_422)
    assert str(
        UnprocessableEntityError(message="plain", model="m", llm_provider="p", response=resp_422)
    ) == "litellm.UnprocessableEntityError: plain"

    resp_403 = _httpx_response(403)
    err_403 = PermissionDeniedError(
        message="forbidden",
        llm_provider="openai",
        model="gpt-4o-mini",
        response=resp_403,
        litellm_debug_info="dbg-403",
        max_retries=4,
        num_retries=2,
        body={"error": "forbidden"},
    )
    assert err_403.status_code == 403
    assert err_403.body == {"error": "forbidden"}
    assert "LiteLLM Retried: 2 times, LiteLLM Max Retries: 4" in str(err_403)
    assert repr(err_403) == str(err_403)
    assert str(
        PermissionDeniedError(message="plain", llm_provider="p", model="m", response=resp_403)
    ) == "litellm.PermissionDeniedError: plain"


def test_timeout_error_fields_and_custom_status_code() -> None:
    resp = _httpx_response(504)
    err = Timeout(
        message="gateway timed out",
        model="gpt-4o-mini",
        llm_provider="openai",
        litellm_debug_info="dbg-to",
        max_retries=2,
        num_retries=1,
        headers={"retry-after": "5"},
        exception_status_code=504,
        response=resp,
    )
    assert isinstance(err, openai.APITimeoutError)
    assert err.status_code == 504
    assert err.headers == {"retry-after": "5"}
    assert err.response is resp
    assert str(err) == "litellm.Timeout: gateway timed out LiteLLM Retried: 1 times, LiteLLM Max Retries: 2"
    assert repr(err) == str(err)

    default_err = Timeout(message="slow", model="m", llm_provider="p")
    assert default_err.status_code == 408
    assert str(default_err) == "litellm.Timeout: slow"
    assert repr(default_err) == "litellm.Timeout: slow"


def test_rate_limit_error_categories_types_headers_and_subclasses() -> None:
    vendor_resp = _httpx_response(429, headers={"x-vendor-header": "kept-on-response", "set-cookie": "a=b"})
    err = RateLimitError(
        message="too many requests",
        llm_provider="openai",
        model="gpt-4o-mini",
        response=vendor_resp,
        litellm_debug_info="dbg-429",
        max_retries=3,
        num_retries=2,
        category=RateLimitErrorCategory.LITELLM_RATE_LIMIT,
        rate_limit_type=RateLimitType.TOKENS,
        headers={"retry-after": "10"},
        detail={"limit": "tpm"},
        body={"error": "rate_limited"},
    )
    assert err.status_code == 429
    assert err.category == "litellm_rate_limit"
    assert err.rate_limit_type == "tokens"
    assert err.headers == {"retry-after": "10"}
    assert err.detail == {"limit": "tpm"}
    assert err.code == "429"
    assert err.type == "throttling_error"
    assert err.response.headers["x-vendor-header"] == "kept-on-response"
    assert "LiteLLM Retried: 2 times, LiteLLM Max Retries: 3" in str(err)
    assert repr(err) == str(err)

    vendor_default = RateLimitError(
        message="vendor 429",
        llm_provider="openai",
        model="gpt-4o-mini",
        response=vendor_resp,
    )
    assert vendor_default.category == "vendor_rate_limit"
    assert vendor_default.rate_limit_type is None
    assert vendor_default.headers is None
    assert vendor_default.detail == vendor_default.message
    assert str(vendor_default) == "litellm.RateLimitError: vendor 429"
    assert repr(vendor_default) == "litellm.RateLimitError: vendor 429"

    tpm_err = RequestOverDeploymentTpmError(message="over tpm", llm_provider="openai", model="gpt-4o-mini")
    assert logged_class_name(tpm_err) == "RateLimitError"
    assert logged_class_name(vendor_default) == "RateLimitError"
    assert logged_class_name(ValueError("x")) == "ValueError"

    sync_tpm_err = SyncRequestOverDeploymentTpmError(message="sync over tpm", llm_provider="openai", model="gpt-4o-mini")
    assert isinstance(sync_tpm_err, ValueError)
    assert isinstance(sync_tpm_err, RateLimitError)
    assert logged_class_name(sync_tpm_err) == "RateLimitError"


def test_rate_limit_category_and_type_validators() -> None:
    assert validate_rate_limit_category(RateLimitErrorCategory.VENDOR_BATCH_RATE_LIMIT) == "vendor_batch_rate_limit"
    assert validate_rate_limit_category("litellm_batch_rate_limit") == "litellm_batch_rate_limit"
    assert validate_rate_limit_category("unknown_category") is None
    assert validate_rate_limit_category(123) is None

    assert validate_rate_limit_type(RateLimitType.CONCURRENT_REQUESTS) == "concurrent_requests"
    assert validate_rate_limit_type("max_iterations") == "max_iterations"
    assert validate_rate_limit_type("not_a_type") is None
    assert validate_rate_limit_type(None) is None


def test_specialized_bad_request_subclasses() -> None:
    ctx_err = ContextWindowExceededError(
        message="too many tokens",
        model="gpt-4o-mini",
        llm_provider="openai",
        litellm_debug_info="dbg-ctx",
    )
    assert ctx_err.status_code == 400
    assert "litellm.ContextWindowExceededError:" in ctx_err.message
    assert str(ctx_err) == ctx_err.message
    assert repr(ctx_err) == ctx_err.message
    ctx_err.num_retries = 1
    ctx_err.max_retries = 2
    assert "LiteLLM Retried: 1 times, LiteLLM Max Retries: 2" in str(ctx_err)
    assert repr(ctx_err) == str(ctx_err)

    pay_err = PaymentRequiredError(message="add credits", model="gpt-4o-mini", llm_provider="openai")
    assert pay_err.status_code == 402
    assert pay_err.message == "litellm.PaymentRequiredError: add credits"
    assert str(pay_err) == pay_err.message
    assert repr(pay_err) == pay_err.message
    pay_err.num_retries = 1
    pay_err.max_retries = 3
    assert "LiteLLM Retried: 1 times, LiteLLM Max Retries: 3" in str(pay_err)
    assert repr(pay_err) == str(pay_err)

    pay_with_resp = PaymentRequiredError(
        message="add credits",
        model="gpt-4o-mini",
        llm_provider="openai",
        response=_httpx_response(402),
    )
    assert pay_with_resp.response.status_code == 402

    rej_err = RejectedRequestError(
        message="blocked by guardrail",
        model="gpt-4o-mini",
        llm_provider="openai",
        request_data={"messages": []},
        litellm_debug_info="dbg-rej",
    )
    assert rej_err.status_code == 400
    assert rej_err.request_data == {"messages": []}
    assert str(rej_err) == rej_err.message
    assert repr(rej_err) == rej_err.message
    rej_err.num_retries = 1
    rej_err.max_retries = 2
    assert "LiteLLM Retried: 1 times, LiteLLM Max Retries: 2" in str(rej_err)
    assert repr(rej_err) == str(rej_err)

    cpv_err = ContentPolicyViolationError(
        message="safety violation",
        model="gpt-4o-mini",
        llm_provider="openai",
        provider_specific_fields={"category": "violence"},
    )
    assert cpv_err.status_code == 400
    assert cpv_err.provider_specific_fields == {"category": "violence"}
    assert str(cpv_err) == cpv_err.message
    assert repr(cpv_err) == cpv_err.message
    cpv_err.num_retries = 1
    cpv_err.max_retries = 2
    assert "LiteLLM Retried: 1 times, LiteLLM Max Retries: 2" in str(cpv_err)
    assert repr(cpv_err) == str(cpv_err)

    img_err = ImageFetchError(message="cannot fetch image", model="gpt-4o-mini", llm_provider="openai")
    assert isinstance(img_err, BadRequestError)
    assert img_err.status_code == 400

    vs_err = VectorStoreSearchError(
        failures=[{"vector_store_id": "vs_1", "error": "timeout"}],
        model="gpt-4o-mini",
        llm_provider="openai",
    )
    assert vs_err.status_code == 400
    assert vs_err.failures == ({"vector_store_id": "vs_1", "error": "timeout"},)
    assert vs_err.body == {"type": "invalid_request_error", "code": VECTOR_STORE_SEARCH_FAILED_CODE}
    assert "vs_1: timeout" in vs_err.message

    ep_err = EndpointNotSupportedByModelError(message="embeddings unsupported", model="gpt-4o-mini", llm_provider="openai")
    assert ep_err.message == "embeddings unsupported"
    assert ep_err.type == "invalid_request_error"
    assert ep_err.param == "model"
    assert ep_err.code == "400"

    unsup_err = UnsupportedParamsError(
        message="temperature unsupported",
        llm_provider="openai",
        model="o1",
        max_retries=1,
        num_retries=1,
    )
    assert unsup_err.message == "litellm.UnsupportedParamsError: temperature unsupported"
    assert unsup_err.args == (unsup_err.message,)

    unknown_prov = LiteLLMUnknownProvider(model="mystery-model", custom_llm_provider=None)
    assert "mystery-model" in str(unknown_prov)
    assert str(unknown_prov) == unknown_prov.message


def test_api_connection_validation_json_schema_and_misc_errors() -> None:
    resp = _httpx_response(500)
    api_err = APIError(
        status_code=520,
        message="unknown upstream error",
        llm_provider="openai",
        model="gpt-4o-mini",
        response=resp,
        max_retries=2,
        num_retries=1,
        body={"detail": "x"},
    )
    assert api_err.status_code == 520
    assert api_err.response is resp
    assert "LiteLLM Retried: 1 times, LiteLLM Max Retries: 2" in str(api_err)
    assert repr(api_err) == str(api_err)
    assert str(APIError(status_code=500, message="plain", llm_provider="p", model="m")) == "litellm.APIError: plain"

    conn_err = APIConnectionError(
        message="connection reset",
        llm_provider="openai",
        model="gpt-4o-mini",
        max_retries=3,
        num_retries=2,
    )
    assert conn_err.status_code == 500
    assert "LiteLLM Retried: 2 times, LiteLLM Max Retries: 3" in str(conn_err)
    assert repr(conn_err) == str(conn_err)
    assert str(APIConnectionError(message="plain", llm_provider="p", model="m")) == "litellm.APIConnectionError: plain"

    val_err = APIResponseValidationError(
        message="bad payload",
        llm_provider="openai",
        model="gpt-4o-mini",
        max_retries=2,
        num_retries=1,
    )
    assert "LiteLLM Retried: 1 times, LiteLLM Max Retries: 2" in str(val_err)
    assert repr(val_err) == str(val_err)
    assert str(APIResponseValidationError(message="plain", llm_provider="p", model="m")) == "plain"

    schema_err = JSONSchemaValidationError(
        model="gpt-4o-mini",
        llm_provider="openai",
        raw_response='{"wrong": 1}',
        schema='{"type": "object", "required": ["answer"]}',
    )
    assert schema_err.raw_response == '{"wrong": 1}'
    assert schema_err.schema == '{"type": "object", "required": ["answer"]}'
    assert "e.raw_response" in schema_err.message

    oai_err = OpenAIError(original_exception=RuntimeError("boom"))
    assert oai_err.llm_provider == "openai"

    inv_err = InvalidRequestError(message="deprecated error", model="gpt-4o-mini", llm_provider="openai")
    assert inv_err.status_code == 400
    assert inv_err.message == "deprecated error"

    mock_err = MockException(status_code=418, message="teapot", llm_provider="openai", model="gpt-4o-mini")
    assert mock_err.status_code == 418
    assert mock_err.message == "litellm.MockException: teapot"

    internal_err = InternalServerError(
        message="upstream 500",
        llm_provider="openai",
        model="gpt-4o-mini",
        provider_status_code=529,
    )
    assert internal_err.status_code == 500
    assert internal_err.provider_status_code == 529
    assert internal_err.type == "internal_server_error"


def test_budget_guardrail_and_routing_exceptions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "budget_exceeded_status_code", 400)
    budget_err = BudgetExceededError(
        current_cost=12.5,
        max_budget=10.0,
        llm_provider="openai",
        entity_type="team",
        entity_id="team-1",
    )
    assert budget_err.status_code == 400
    assert budget_err.current_cost == 12.5
    assert budget_err.max_budget == 10.0
    assert budget_err.entity_type == "team"
    assert budget_err.entity_id == "team-1"
    assert budget_err.category == "litellm_rate_limit"
    assert budget_err.rate_limit_type == "budget"
    assert "12.5" in budget_err.message and "10.0" in budget_err.message

    custom_budget_err = BudgetExceededError(current_cost=5.0, max_budget=4.0, message="custom cap")
    assert custom_budget_err.message == "custom cap"
    assert custom_budget_err.llm_provider == ""

    guard_wrapped = GuardrailRaisedException(guardrail_name="pii", message="ssn detected", blocked_content=True)
    assert guard_wrapped.status_code == 400
    assert guard_wrapped.blocked_content is True
    assert "Guardrail: pii" in guard_wrapped.message

    guard_raw = GuardrailRaisedException(
        guardrail_name="pii",
        message="raw msg",
        should_wrap_with_default_message=False,
        status_code=422,
    )
    assert guard_raw.message == "raw msg"
    assert guard_raw.status_code == 422

    pii_err = BlockedPiiEntityError(entity_type="CREDIT_CARD", guardrail_name="presidio", status_code=403)
    assert pii_err.entity_type == "CREDIT_CARD"
    assert pii_err.guardrail_name == "presidio"
    assert pii_err.status_code == 403
    assert "CREDIT_CARD" in pii_err.message

    mod_err = ModifyResponseException(
        message="replaced",
        model="gpt-4o-mini",
        request_data={"model": "gpt-4o-mini"},
        guardrail_name="policy",
        detection_info={"matched": True},
        original_response={"id": "resp-1"},
        log_as_failure=True,
    )
    assert mod_err.message == "replaced"
    assert mod_err.detection_info == {"matched": True}
    assert mod_err.original_response == {"id": "resp-1"}
    assert mod_err.log_as_failure is True

    route_err = SensitiveDataRouteException(
        route_to_model="local/llama",
        session_id="sess-1",
        guardrail_name="dlp",
        sticky_session_routing=False,
    )
    assert route_err.route_to_model == "local/llama"
    assert route_err.session_id == "sess-1"
    assert route_err.sticky_session_routing is False
    assert "local/llama" in route_err.message


def test_mid_stream_fallback_error_and_ttft_expiry() -> None:
    original = RateLimitError(
        message="mid-stream 429",
        llm_provider="openai",
        model="gpt-4o-mini",
        litellm_debug_info="orig-debug",
    )
    original.litellm_response_headers = {"x-req-id": "abc"}
    original.stream_ttft_expired = True

    err = MidStreamFallbackError(
        message="stream failed mid-flight",
        model="gpt-4o-mini",
        llm_provider="openai",
        original_exception=original,
        max_retries=2,
        num_retries=1,
        generated_content="partial text",
        is_pre_first_chunk=True,
        emitted_disqualifying_content=False,
    )
    assert err.status_code == 429
    assert err.litellm_debug_info == "orig-debug"
    assert err.litellm_response_headers == {"x-req-id": "abc"}
    assert err.generated_content == "partial text"
    assert err.is_pre_first_chunk is True
    assert err.emitted_disqualifying_content is False
    assert "LiteLLM Retried: 1 times, LiteLLM Max Retries: 2" in str(err)
    assert "Original exception: RateLimitError:" in str(err)
    assert repr(err) == str(err)
    assert is_stream_ttft_expiry(original) is True
    assert is_stream_ttft_expiry(err) is True

    plain_err = MidStreamFallbackError(
        message="stream ended",
        model="gpt-4o-mini",
        llm_provider="openai",
        response=_httpx_response(503),
    )
    assert plain_err.status_code == 503
    assert str(plain_err) == "litellm.MidStreamFallbackError: stream ended"
    assert is_stream_ttft_expiry(plain_err) is False
    assert is_stream_ttft_expiry(None) is False

    bad_status_orig = RuntimeError("bad status")
    bad_status_orig.status_code = object()  # pyright: ignore[reportAttributeAccessIssue]  # test non-int status_code
    with pytest.raises(TypeError):
        MidStreamFallbackError(
            message="invalid status",
            model="gpt-4o-mini",
            llm_provider="openai",
            original_exception=bad_status_orig,
        )


def test_error_response_without_credentials_and_with_provider_reply() -> None:
    secret_url = "https://" + "alice" + ":" + "redacted" + "@api.example.com/v1/chat?" + "token=value#frag"
    upstream = httpx.Response(
        status_code=429,
        content=b'{"error": "quota"}',
        headers={"x-trace": "t1"},
        request=httpx.Request("POST", secret_url),
    )
    upstream.elapsed = datetime.timedelta(milliseconds=250)

    sanitized = error_response_without_credentials(429, upstream, "https://fallback.example/v1")
    assert sanitized.status_code == 429
    assert sanitized.content == b'{"error": "quota"}'
    assert sanitized.headers["x-trace"] == "t1"
    assert sanitized.elapsed == datetime.timedelta(milliseconds=250)
    assert str(sanitized.request.url) == "https://api.example.com/v1/chat"
    assert "token" not in str(sanitized.request.url)
    assert "redacted" not in str(sanitized.request.url)

    from_non_response = error_response_without_credentials(500, "not-a-response", "https://fallback.example/v1")
    assert from_non_response.content == b""
    assert str(from_non_response.request.url) == "https://fallback.example/v1"

    unread = httpx.Response(502, stream=httpx.ByteStream(b"unread body"))
    from_unread = error_response_without_credentials(502, unread, "https://fallback.example/v1")
    assert from_unread.content == b""
    assert str(from_unread.request.url) == "https://fallback.example/v1"

    failure_without_body = ServiceUnavailableError(
        message="down",
        llm_provider="openai",
        model="gpt-4o-mini",
        response=None,
    )
    provider_reply = _httpx_response(503, body=b'{"detail": "overloaded"}')
    enriched = with_provider_reply(failure_without_body, provider_reply)
    assert enriched is failure_without_body
    assert failure_without_body.response.content == b'{"detail": "overloaded"}'
    assert failure_without_body.response.status_code == 503

    already_has_body = with_provider_reply(failure_without_body, _httpx_response(503, body=b"different"))
    assert already_has_body.response.content == b'{"detail": "overloaded"}'

    bare_exc = RuntimeError("no response attr")
    with_provider_reply(bare_exc, _httpx_response(502, body=b"gateway"))
    assert getattr(bare_exc, "response").status_code == 502

    untouched = RuntimeError("ignore non-error")
    with_provider_reply(untouched, _httpx_response(200, body=b"ok"))
    assert not hasattr(untouched, "response")

    untouched_empty = RuntimeError("ignore empty body")
    with_provider_reply(untouched_empty, _httpx_response(500, body=b""))
    assert not hasattr(untouched_empty, "response")


@pytest.mark.parametrize(
    ("status_code", "payload", "expected_cls", "expected_status"),
    [
        (400, {"error": {"message": "bad request", "type": "invalid_request_error"}}, BadRequestError, 400),
        (401, {"error": {"message": "invalid api key", "type": "authentication_error"}}, AuthenticationError, 401),
        (402, {"error": {"message": "payment required", "type": "payment_error"}}, APIError, 402),
        (403, {"error": {"message": "permission denied", "type": "permission_error"}}, PermissionDeniedError, 403),
        (404, {"error": {"message": "model not found", "type": "not_found_error"}}, NotFoundError, 404),
        (408, {"error": {"message": "request timeout", "type": "timeout_error"}}, Timeout, 408),
        (413, {"error": {"message": "payload too large", "type": "invalid_request_error"}}, BadRequestError, 413),
        (422, {"error": {"message": "unprocessable entity", "type": "invalid_request_error"}}, BadRequestError, 422),
        (429, {"error": {"message": "rate limit exceeded", "type": "rate_limit_error"}}, RateLimitError, 429),
        (500, {"error": {"message": "internal server error", "type": "server_error"}}, InternalServerError, 500),
        (502, {"error": {"message": "bad gateway", "type": "server_error"}}, BadGatewayError, 502),
        (503, {"error": {"message": "service unavailable", "type": "server_error"}}, ServiceUnavailableError, 503),
        (504, {"error": {"message": "gateway timeout", "type": "server_error"}}, Timeout, 504),
        (
            400,
            {
                "error": {
                    "message": (
                        "This model's maximum context length is 8192 tokens. "
                        "However, your messages resulted in 9000 tokens."
                    ),
                    "type": "invalid_request_error",
                    "code": "context_length_exceeded",
                }
            },
            ContextWindowExceededError,
            400,
        ),
        (
            400,
            {
                "error": {
                    "message": "Your request was rejected as a result of our safety system.",
                    "type": "invalid_request_error",
                    "code": "content_policy_violation",
                }
            },
            ContentPolicyViolationError,
            400,
        ),
    ],
)
def test_completion_maps_http_status_and_error_body_to_sdk_exception(
    status_code: int,
    payload: dict[str, object],
    expected_cls: type[Exception],
    expected_status: int,
) -> None:
    with respx.mock(assert_all_called=True) as mock:
        mock.post(OPENAI_CHAT_URL).mock(return_value=httpx.Response(status_code, json=payload))
        with pytest.raises(expected_cls) as exc_info:
            litellm.completion(
                model="openai/gpt-4o-mini",
                messages=[{"role": "user", "content": "hi"}],
                api_key="test-api-key",
                num_retries=0,
            )

    err = exc_info.value
    assert type(err) is expected_cls
    assert err.status_code == expected_status
    assert err.llm_provider == "openai"
    assert err.model == "gpt-4o-mini"


@pytest.mark.parametrize(
    ("transport_error", "expected_cls", "expected_status"),
    [
        (httpx.ReadTimeout("timed out reading"), Timeout, 408),
        (httpx.ConnectError("connection refused"), InternalServerError, 500),
    ],
)
def test_completion_maps_transport_errors_to_sdk_exception(
    transport_error: Exception,
    expected_cls: type[Exception],
    expected_status: int,
) -> None:
    with respx.mock(assert_all_called=True) as mock:
        mock.post(OPENAI_CHAT_URL).mock(side_effect=transport_error)
        with pytest.raises(expected_cls) as exc_info:
            litellm.completion(
                model="openai/gpt-4o-mini",
                messages=[{"role": "user", "content": "hi"}],
                api_key="test-api-key",
                num_retries=0,
            )

    err = exc_info.value
    assert type(err) is expected_cls
    assert err.status_code == expected_status
    assert err.llm_provider == "openai"
    assert err.model == "gpt-4o-mini"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "payload", "expected_cls", "expected_status"),
    [
        (400, {"error": {"message": "bad request", "type": "invalid_request_error"}}, BadRequestError, 400),
        (401, {"error": {"message": "invalid api key", "type": "authentication_error"}}, AuthenticationError, 401),
        (403, {"error": {"message": "permission denied", "type": "permission_error"}}, PermissionDeniedError, 403),
        (404, {"error": {"message": "model not found", "type": "not_found_error"}}, NotFoundError, 404),
        (429, {"error": {"message": "rate limit exceeded", "type": "rate_limit_error"}}, RateLimitError, 429),
        (500, {"error": {"message": "internal server error", "type": "server_error"}}, InternalServerError, 500),
        (502, {"error": {"message": "bad gateway", "type": "server_error"}}, BadGatewayError, 502),
        (503, {"error": {"message": "service unavailable", "type": "server_error"}}, ServiceUnavailableError, 503),
        (504, {"error": {"message": "gateway timeout", "type": "server_error"}}, Timeout, 504),
        (
            400,
            {
                "error": {
                    "message": "This model's maximum context length is 8192 tokens.",
                    "type": "invalid_request_error",
                    "code": "context_length_exceeded",
                }
            },
            ContextWindowExceededError,
            400,
        ),
        (
            400,
            {
                "error": {
                    "message": "Your request was rejected as a result of our safety system.",
                    "type": "invalid_request_error",
                    "code": "content_policy_violation",
                }
            },
            ContentPolicyViolationError,
            400,
        ),
    ],
)
async def test_acompletion_maps_http_status_and_error_body_to_sdk_exception(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    payload: dict[str, object],
    expected_cls: type[Exception],
    expected_status: int,
) -> None:
    disable_aiohttp_transport(monkeypatch)
    with respx.mock(assert_all_called=True) as mock:
        mock.post(OPENAI_CHAT_URL).mock(return_value=httpx.Response(status_code, json=payload))
        with pytest.raises(expected_cls) as exc_info:
            await litellm.acompletion(
                model="openai/gpt-4o-mini",
                messages=[{"role": "user", "content": "hi"}],
                api_key="test-api-key",
                num_retries=0,
            )

    err = exc_info.value
    assert type(err) is expected_cls
    assert err.status_code == expected_status
    assert err.llm_provider == "openai"
    assert err.model == "openai/gpt-4o-mini"


@pytest.mark.asyncio
async def test_acompletion_maps_read_timeout_and_connect_error(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    with respx.mock(assert_all_called=True) as mock:
        mock.post(OPENAI_CHAT_URL).mock(side_effect=httpx.ReadTimeout("async timeout"))
        with pytest.raises(Timeout) as timeout_info:
            await litellm.acompletion(
                model="openai/gpt-4o-mini",
                messages=[{"role": "user", "content": "hi"}],
                api_key="test-api-key",
                num_retries=0,
            )
    assert timeout_info.value.status_code == 408
    assert timeout_info.value.llm_provider == "openai"

    with respx.mock(assert_all_called=True) as mock:
        mock.post(OPENAI_CHAT_URL).mock(side_effect=httpx.ConnectError("async connect refused"))
        with pytest.raises(InternalServerError) as conn_info:
            await litellm.acompletion(
                model="openai/gpt-4o-mini",
                messages=[{"role": "user", "content": "hi"}],
                api_key="test-api-key",
                num_retries=0,
            )
    assert conn_info.value.status_code == 500
    assert conn_info.value.llm_provider == "openai"
