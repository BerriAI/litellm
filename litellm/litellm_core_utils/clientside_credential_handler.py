"""
Utils for handling clientside credentials

Supported clientside credentials:
- api_key
- api_base
- base_url

If given, generate a unique model_id for the deployment.

Ensures cooldowns are applied correctly.
"""

import hashlib
from collections.abc import Iterable, Mapping, MutableMapping
from itertools import chain
from types import MappingProxyType
from typing import Final, cast  # noqa: TID251  # narrows the untyped request dict for mutation

from pydantic import ConfigDict, TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypedDict

from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.credential_accessor import CredentialAccessor, sends_api_key_secret_reference
from litellm.types.utils import LlmProviders, server_owned_wif_litellm_params

clientside_credential_keys: Final = ["api_key", "api_base", "base_url"]

# Set on a deployment whose api_base was client-redirected, so the Anthropic auth path refuses to
# mint a federation token there even when WIF is configured only through ANTHROPIC_* env vars (which
# cannot be cleared from litellm_params).
DISABLE_WORKLOAD_IDENTITY_PARAM: Final = "anthropic_disable_workload_identity_federation"
_SERVER_OWNED_IDENTITY_CLEAR_ON_BASE_OVERRIDE: Final = tuple(sorted(server_owned_wif_litellm_params))


def _admin_config_fields_to_clear_on_base_override() -> list[str]:
    """
    Provider-specific credential / endpoint-targeting fields that must NOT
    flow through to a client-redirected upstream.

    Built dynamically from ``CredentialLiteLLMParams.model_fields`` so any
    new provider field added there (Bedrock endpoint, Watsonx region, etc.)
    is gated automatically — plus a fixed list of kwargs-only fields that
    aren't declared on the typed model.
    """
    from litellm.types.router import CredentialLiteLLMParams

    typed_fields: Final = [f for f in CredentialLiteLLMParams.model_fields if f not in clientside_credential_keys]
    kwargs_only_fields: Final = [
        # Caller-supplied via **kwargs, not declared on CredentialLiteLLMParams.
        "organization",
        "extra_body",
        "extra_headers",
        "default_headers",
        "api_type",
        "azure_ad_token",
        "azure_ad_token_provider",
        "aws_session_token",
        "aws_sts_endpoint",
        "aws_web_identity_token",
        "aws_role_name",
        # OCI provider — consumed by litellm/llms/oci/* via optional_params
        # and not declared on CredentialLiteLLMParams. Without these here,
        # an admin's OCI signing key / tenancy / fingerprint would flow
        # through to an attacker-redirected upstream.
        "oci_signer",
        "oci_user",
        "oci_fingerprint",
        "oci_tenancy",
        "oci_key",
        "oci_key_file",
        # NVIDIA Riva fields — consumed by
        # ``litellm/llms/nvidia_riva/audio_transcription/handler.py`` via
        # optional_params and not declared on CredentialLiteLLMParams.
        # Admin-pinned values must not flow through on a caller-redirected
        # ``api_base`` for the same reason as the OCI entries above.
        "nvcf_function_id",
        "use_ssl",
        # Server-owned federation and OAuth token-exchange fields, restated here from
        # server_owned_wif_litellm_params the same way azure_ad_token above is restated
        # despite also being declared on CredentialLiteLLMParams (hence covered by
        # typed_fields too): tokens minted for a client-redirected api_base could send an
        # assertion and bearer to the caller-chosen host, so this list must stay correct even
        # if a field is ever dropped from the typed model.
        *_SERVER_OWNED_IDENTITY_CLEAR_ON_BASE_OVERRIDE,
    ]
    return typed_fields + kwargs_only_fields


_ADMIN_CONFIG_FIELDS_TO_CLEAR_ON_BASE_OVERRIDE: Final = _admin_config_fields_to_clear_on_base_override()
UPSTREAM_BOUND_PARAMS: Final = frozenset((*clientside_credential_keys, *_ADMIN_CONFIG_FIELDS_TO_CLEAR_ON_BASE_OVERRIDE))


CALLER_ENDPOINTS: Final = "caller_endpoints"
CALLER_ENDPOINT_FIELDS: Final = ("api_base", "aws_bedrock_runtime_endpoint")


class CallerEndpoint(TypedDict):
    field: ReadOnly[str]
    endpoint: ReadOnly[str]
    aws_fields: ReadOnly[tuple[str, ...]]
    aws_key_pair_sha256: ReadOnly[str | None]
    aws_session_token_sha256: ReadOnly[str | None]


_CALLER_ENDPOINT_RECORDS: Final = TypeAdapter(tuple[CallerEndpoint, ...], config=ConfigDict(hide_input_in_errors=True))


def _sha256(*parts: str) -> str:
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


def _sent_str(level: Mapping[str, object], key: str) -> str | None:
    value: Final = level.get(key)
    return value if isinstance(value, str) and value.strip() else None


def _level_endpoints(level: Mapping[str, object]) -> tuple[CallerEndpoint, ...]:
    from litellm.types.llms.bedrock import AWS_AUTH_PARAM_KEYS

    aws_fields: Final = tuple(sorted(key for key in AWS_AUTH_PARAM_KEYS if not is_blank_credential(level.get(key))))
    key_id: Final = _sent_str(level, "aws_access_key_id")
    secret: Final = _sent_str(level, "aws_secret_access_key")
    token: Final = _sent_str(level, "aws_session_token")
    endpoints: Final = ((field, _sent_str(level, field)) for field in CALLER_ENDPOINT_FIELDS)
    return tuple(
        CallerEndpoint(
            field=field,
            endpoint=endpoint.strip(),
            aws_fields=aws_fields,
            aws_key_pair_sha256=_sha256(key_id, secret) if key_id and secret else None,
            aws_session_token_sha256=_sha256(token) if token else None,
        )
        for field, endpoint in endpoints
        if endpoint
    )


def caller_endpoints(levels: Iterable[Mapping[str, object]]) -> tuple[CallerEndpoint, ...]:
    """Every endpoint the caller itself sent, at each level of its request body that can carry one (the root and
    each fallback target), with the AWS credential fields it sent beside it and digests binding the exact key pair
    and session token, never the values."""
    return tuple(chain.from_iterable(_level_endpoints(level) for level in levels))


def _endpoint_key(url: str) -> str:
    scheme, separator, rest = url.strip().rstrip("/").partition("://")
    host, slash, path = rest.partition("/")
    return f"{scheme.lower()}{separator}{host.lower()}{slash}{path}"


def caller_endpoint_records(
    proxy_server_request: Mapping[str, object] | None, field: str, endpoint: str
) -> tuple[CallerEndpoint, ...]:
    """The records of ``endpoint`` that the caller itself sent in ``field``, empty for an endpoint the operator
    configured or a call that never came through the proxy."""
    try:
        records: Final = _CALLER_ENDPOINT_RECORDS.validate_python(
            (proxy_server_request or {}).get(CALLER_ENDPOINTS, ())
        )
    except ValidationError:
        return ()
    key: Final = _endpoint_key(endpoint)
    return tuple(record for record in records if record["field"] == field and _endpoint_key(record["endpoint"]) == key)


def sent_aws_key_pair(record: CallerEndpoint, key_id: str, secret: str) -> bool:
    return record["aws_key_pair_sha256"] == _sha256(key_id, secret)


def sent_aws_session_token(record: CallerEndpoint, token: str) -> bool:
    return record["aws_session_token_sha256"] == _sha256(token)


def is_clientside_credential(request_kwargs: Mapping[str, object]) -> bool:
    """
    Check if the credential is a clientside credential.
    """
    return any(not is_blank_credential(request_kwargs.get(key)) for key in clientside_credential_keys)


CONFIGURABLE_CREDENTIAL_KEYS: Final = (*clientside_credential_keys, "litellm_credential_name", "organization")
_ENDPOINT_KEYS: Final = ("api_base", "base_url")


def is_blank_credential(value: object) -> bool:
    return value is None or value == ""


def is_blank_configurable_credential(key: str, value: object) -> bool:
    return key in CONFIGURABLE_CREDENTIAL_KEYS and is_blank_credential(value)


def is_whitespace_only(value: object) -> bool:
    return isinstance(value, str) and value != "" and not value.strip()


def _named_credential_values(
    request: Mapping[str, object], configured: tuple[Mapping[str, object], ...]
) -> Mapping[str, object]:
    names: Final = (
        request.get("litellm_credential_name"),
        *(params.get("litellm_credential_name") for params in configured),
    )
    name: Final = next((name for name in names if isinstance(name, str) and not is_blank_credential(name)), None)
    credential: Final = CredentialAccessor.find_credential(name) if name is not None else None
    return credential.credential_values if credential is not None else MappingProxyType({})


def blank_request_credentials_over_configured(
    request: Mapping[str, object], *configured: Mapping[str, object]
) -> frozenset[str]:
    blank: Final = tuple(
        key for key in CONFIGURABLE_CREDENTIAL_KEYS if key in request and is_blank_credential(request[key])
    )
    if not blank:
        return frozenset()
    return frozenset(key for key in blank if configures_credential(key, request, *configured))


def configures_credential(key: str, request: Mapping[str, object], *configured: Mapping[str, object]) -> bool:
    sources: Final = (*configured, _named_credential_values(request, configured))
    return any(_sets(source, key) for source in sources)


def _sets(params: Mapping[str, object], key: str) -> bool:
    names: Final = _ENDPOINT_KEYS if key in _ENDPOINT_KEYS else (key,)
    return any(params.get(name) is not None for name in names)


def uses_claude_subscription(params: Mapping[str, object]) -> bool:
    if params.get("anthropic_auth_type") == "claude_subscription":
        return True
    name: Final = params.get("litellm_credential_name")
    stored: Final = CredentialAccessor.find_credential(name) if isinstance(name, str) and name else None
    return stored is not None and stored.credential_values.get("anthropic_auth_type") == "claude_subscription"


def _uses_provider_oauth(params: Mapping[str, object]) -> bool:
    if "oauth_client_credentials" in params:
        return params["oauth_client_credentials"] is True
    name: Final = params.get("litellm_credential_name")
    credential: Final = CredentialAccessor.find_credential(name) if isinstance(name, str) and name else None
    return credential is not None and credential.credential_values.get("oauth_client_credentials") is True


def get_dynamic_litellm_params(litellm_params: dict, request_kwargs: Mapping[str, object]) -> dict[str, object]:
    """
    Generate a unique model_id for the deployment.

    Returns
    - litellm_params: dict

    for generating a unique model_id.
    """
    from litellm.litellm_core_utils.get_llm_provider_logic import declared_provider
    from litellm.llms.github_copilot.app_auth import app_config

    app_params: Final = cast("dict[str, object]", litellm_params)  # cast-ok: the existing request boundary is untyped
    if "api_base" in request_kwargs or "base_url" in request_kwargs:
        model: Final = app_params.get("model")
        provider: Final = app_params.get("custom_llm_provider")
        if (
            declared_provider(
                model if isinstance(model, str) else None, provider if isinstance(provider, str) else None
            )
            == LlmProviders.ANTHROPIC_GOOGLE_CLOUD.value
        ):
            raise BadRequestError(
                message="Claude on Google Cloud deployments use the endpoint configured on the deployment.",
                llm_provider=LlmProviders.ANTHROPIC_GOOGLE_CLOUD.value,
                model=model if isinstance(model, str) else None,
            )
    if is_clientside_credential(request_kwargs) and uses_claude_subscription(app_params):
        raise BadRequestError(
            message="Claude subscriptions do not accept credential or endpoint overrides.",
            llm_provider="anthropic",
            model=None,
        )
    if is_clientside_credential(request_kwargs) and _uses_provider_oauth(app_params):
        raise BadRequestError(
            message="OAuth client credentials deployments do not accept client-side credential or endpoint overrides.",
            llm_provider=None,
            model=None,
        )
    if app_config(app_params) is not None and is_clientside_credential(request_kwargs):
        raise BadRequestError(
            message="GitHub App deployments do not accept client-side credential or endpoint overrides.",
            llm_provider="github_copilot",
            model=None,
        )

    # update litellm_params with clientside credentials
    for key in clientside_credential_keys:
        if key in request_kwargs:
            litellm_params[key] = request_kwargs[key]

    # If the caller redirected api_base/base_url to a client-controlled value,
    # don't forward the admin's organization / extra_body / region / token /
    # vertex / aws fields — those were meant for the original upstream.
    # Always drop the admin's value first, then write the caller's value back
    # if they resupplied the field. The naive
    # ``if field not in request_kwargs: pop`` shape lets a caller *echo* a
    # field name (with any value, including an empty string) to keep the
    # admin's value in ``litellm_params`` and have it forwarded to the
    # redirected upstream.
    if "api_base" in request_kwargs or "base_url" in request_kwargs:
        from litellm.llms.github_copilot.per_user_auth import github_copilot_auth_mode

        if sends_api_key_secret_reference(litellm_params):  # pyright: ignore[reportUnknownArgumentType]  # litellm_params is the untyped request dict
            raise BadRequestError(
                message=(
                    "Rejected Request: this deployment's api_key is an oidc/ secret reference, so a request cannot "
                    "send it to an api_base of its own. Send your own api_key with the api_base."
                ),
                model=None,
                llm_provider=None,
            )

        # A per-user OAuth credential must survive the clear: dropping
        # litellm_credential_name / github_copilot_auth_type would flip the call to
        # shared mode and send the admin's Copilot token to the redirected host.
        # Per-user mode ignores the caller's api_base anyway (the session's
        # validated host wins), so keeping the mode is fail-closed.
        credential_name_value: Final[object] = litellm_params.get(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # litellm_params is the untyped request dict
            "litellm_credential_name"
        )
        auth_type: Final[object] = litellm_params.get(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # litellm_params is the untyped request dict
            "github_copilot_auth_type"
        )
        per_user_credential_locked: Final = github_copilot_auth_mode(
            credential_name_value,  # pyright: ignore[reportUnknownArgumentType]  # value comes from the untyped request dict
            auth_type,  # pyright: ignore[reportUnknownArgumentType]  # value comes from the untyped request dict
        )
        for field in _ADMIN_CONFIG_FIELDS_TO_CLEAR_ON_BASE_OVERRIDE:
            if per_user_credential_locked and field in ("litellm_credential_name", "github_copilot_auth_type"):
                continue
            cast(  # cast-ok: litellm_params is a mutable request dict at runtime
                "MutableMapping[str, object]", litellm_params
            ).pop(field, None)
            if field in request_kwargs:
                litellm_params[field] = request_kwargs[field]
        litellm_params[DISABLE_WORKLOAD_IDENTITY_PARAM] = True

    return litellm_params
