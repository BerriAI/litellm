"""
Utils for handling clientside credentials

Supported clientside credentials:
- api_key
- api_base
- base_url

If given, generate a unique model_id for the deployment.

Ensures cooldowns are applied correctly.
"""

import re
from collections.abc import Mapping, MutableMapping
from types import MappingProxyType
from typing import Final, cast  # noqa: TID251  # narrows the untyped request dict for mutation

from pydantic import ConfigDict, TypeAdapter, ValidationError

from litellm.constants import INTERNAL_KWARG_PREFIX
from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.credential_accessor import CredentialAccessor, sends_api_key_secret_reference
from litellm.types.router import CredentialLiteLLMParams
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
        "token",
        "zen_api_key",
        "watsonx_credentials",
        "wx_credentials",
        "gigachat_access_token",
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
CREDENTIAL_AND_ENDPOINT_PARAMS: Final = UPSTREAM_BOUND_PARAMS | frozenset(
    (
        "custom_llm_provider",
        "deployment_url",
        "gemini_api_key",
        "gigachat_access_token",
        "gigachat_auth_url",
        "gigachat_scope",
        "headers",
        "litellm_credential_name",
        "provider_specific_header",
        "sagemaker_base_url",
        "secret_fields",
        "token",
        "use_xai_oauth",
        "vertex_ai_credentials",
        "watsonx_credentials",
        "wx_credentials",
        "zen_api_key",
    )
)
FALLBACK_ENTRY_CREDENTIALS_KWARG: Final = f"{INTERNAL_KWARG_PREFIX}fallback_entry_credentials"
_ENTRY_HOLDINGS: Final = TypeAdapter(dict[str, tuple[str, ...] | None])
_ABSENT: Final = object()


def without_credential_and_endpoint_params(params: Mapping[str, object]) -> Mapping[str, object]:
    return MappingProxyType({key: value for key, value in params.items() if key not in CREDENTIAL_AND_ENDPOINT_PARAMS})


def _entry_keys_still_held(
    entry_value: Mapping[str, object], current: Mapping[str, object], caller_value: object
) -> tuple[str, ...]:
    caller_keys: Final = as_str_mapping(caller_value) or MappingProxyType({})
    return tuple(
        sorted(
            key
            for key in entry_value
            if key in current and current[key] == entry_value[key] and caller_keys.get(key, _ABSENT) != entry_value[key]
        )
    )


def _entry_holding(
    name: str, entry_value: object, request: Mapping[str, object], caller: Mapping[str, object]
) -> tuple[str, tuple[str, ...] | None] | None:
    current: Final = request.get(name, _ABSENT)
    entry_keys: Final = as_str_mapping(entry_value)
    current_keys: Final = as_str_mapping(current)
    if entry_keys is not None and current_keys is not None:
        keys: Final = _entry_keys_still_held(entry_keys, current_keys, caller.get(name))
        return (name, keys) if keys else None
    if current != entry_value or caller.get(name, _ABSENT) == entry_value:
        return None
    return (name, None)


def with_fallback_entry_holdings(
    request: Mapping[str, object], entry: Mapping[str, object], caller: Mapping[str, object]
) -> Mapping[str, object]:
    held: Final = tuple(
        _entry_holding(name, entry[name], request, caller)
        for name in CREDENTIAL_AND_ENDPOINT_PARAMS.intersection(entry)
    )
    holdings: Final = dict(holding for holding in held if holding is not None)
    return {**request, FALLBACK_ENTRY_CREDENTIALS_KWARG: holdings} if holdings else request


def _without_held_keys(value: object, keys: tuple[str, ...]) -> object:
    mapping: Final = as_str_mapping(value)
    return value if mapping is None else {key: item for key, item in mapping.items() if key not in keys}


def without_fallback_entry_holdings(request: Mapping[str, object]) -> Mapping[str, object]:
    try:
        stamped: Final = _ENTRY_HOLDINGS.validate_python(request.get(FALLBACK_ENTRY_CREDENTIALS_KWARG, {}))
    except ValidationError:
        return request
    holdings: Final = {name: keys for name, keys in stamped.items() if name in CREDENTIAL_AND_ENDPOINT_PARAMS}
    trimmed: Final = {
        name: _without_held_keys(value, holdings[name] or ()) if name in holdings else value
        for name, value in request.items()
    }
    return MappingProxyType(
        {name: value for name, value in trimmed.items() if not _held_whole_or_emptied(name, value, holdings)}
    )


def _held_whole_or_emptied(name: str, value: object, holdings: Mapping[str, tuple[str, ...] | None]) -> bool:
    return name in holdings and (holdings[name] is None or value == {})


def is_clientside_credential(request_kwargs: Mapping[str, object]) -> bool:
    """
    Check if the credential is a clientside credential.
    """
    return any(not is_blank_credential(request_kwargs.get(key)) for key in clientside_credential_keys)


_CALLER_CREDENTIAL_PARAMS: Final = ("api_key", "token", "zen_api_key")
_DEPLOYMENT_CREDENTIALS_A_CALLER_REPLACES: Final = ("token", "zen_api_key")
_CREDENTIALS_PARAMS: Final = ("wx_credentials", "watsonx_credentials")
CREDENTIALS_PARAM_SECRETS: Final = ("apikey", "api_key", "token", "watsonx_token", "zen_api_key")
_CREDENTIALS_PARAM_FIELDS: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(hide_input_in_errors=True))


def credentials_param_fields(value: object) -> Mapping[str, object]:
    return _CREDENTIALS_PARAM_FIELDS.validate_python(value) if isinstance(value, Mapping) else MappingProxyType({})


def credentials_param_carries_secret(credentials: object) -> bool:
    fields: Final = credentials_param_fields(credentials)
    return any(not is_blank_credential(fields.get(secret)) for secret in CREDENTIALS_PARAM_SECRETS)


def _caller_brings_credential(request: Mapping[str, object]) -> bool:
    return any(not is_blank_credential(request.get(key)) for key in _CALLER_CREDENTIAL_PARAMS) or any(
        credentials_param_carries_secret(request.get(key)) for key in _CREDENTIALS_PARAMS
    )


def _credentials_blocks(params: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    return tuple(credentials_param_fields(params.get(key)) for key in _CREDENTIALS_PARAMS)


def _sends_block_without_secret(request: Mapping[str, object]) -> bool:
    return any(key in request and not credentials_param_carries_secret(request[key]) for key in _CREDENTIALS_PARAMS)


_NO_FIELDS: Final[Mapping[str, object]] = MappingProxyType({})


def _first_set(fields: Mapping[str, object], *names: str) -> object:
    return next((fields[name] for name in names if not is_blank_credential(fields.get(name))), None)


def _with_block_credentials_lifted(
    deployment_params: Mapping[str, object],
) -> dict[str, object]:  # mutable-ok: the attempt's own copy of the deployment params
    kept: Final = {key: value for key, value in deployment_params.items() if key not in _CREDENTIALS_PARAMS}
    block: Final = next(
        (fields for fields in _credentials_blocks(deployment_params) if credentials_param_carries_secret(fields)),
        _NO_FIELDS,
    )
    lifted: Final = {
        "api_key": _first_set(block, "apikey", "api_key"),
        "token": _first_set(block, "token", "watsonx_token"),
        "zen_api_key": _first_set(block, "zen_api_key"),
    }
    url: Final = _credentials_param_url(deployment_params)
    return {
        **kept,
        **{key: value for key, value in lifted.items() if value is not None and key not in kept},
        **({"api_base": url} if url is not None else {}),
    }


def without_credentials_the_caller_replaced(
    deployment_params: Mapping[str, object], request: Mapping[str, object]
) -> dict[str, object]:  # mutable-ok: the attempt's own copy of the deployment params
    if not _caller_brings_credential(request):
        if _sends_block_without_secret(request):
            return _with_block_credentials_lifted(deployment_params)
        return dict(deployment_params)
    replaced: Final = (*_DEPLOYMENT_CREDENTIALS_A_CALLER_REPLACES, *_CREDENTIALS_PARAMS)
    kept: Final = {key: value for key, value in deployment_params.items() if key not in replaced}
    url: Final = _credentials_param_url(deployment_params)
    if url is None or any(not is_blank_credential(request.get(key)) for key in _ENDPOINT_KEYS):
        return kept
    return {**kept, "api_base": url}


def _credentials_param_url(params: Mapping[str, object]) -> str | None:
    urls: Final = (credentials_param_fields(params.get(key)).get("url") for key in _CREDENTIALS_PARAMS)
    return next((url for url in urls if isinstance(url, str) and url), None)


AWS_CREDENTIAL_KEYS: Final = frozenset(
    field for field in CredentialLiteLLMParams.model_fields if field.startswith(("aws_", "s3_"))
)
CONFIGURABLE_CREDENTIAL_KEYS: Final = (
    *clientside_credential_keys,
    "litellm_credential_name",
    "organization",
    "token",
    "zen_api_key",
    *AWS_CREDENTIAL_KEYS,
)
_AWS_IDENTITY_KEYS_A_CALLER_KEY_PAIR_CLEARS: Final = frozenset(
    (
        "aws_session_token",
        "aws_session_name",
        "aws_profile_name",
        "aws_role_name",
        "aws_web_identity_token",
        "aws_external_id",
        "aws_session_tags",
    )
)
_ENDPOINT_KEYS: Final = ("api_base", "base_url")


def is_blank_credential(value: object) -> bool:
    return value is None or value == ""


def is_blank_configurable_credential(key: str, value: object) -> bool:
    return key in CONFIGURABLE_CREDENTIAL_KEYS and is_blank_credential(value)


def is_whitespace_only(value: object) -> bool:
    return isinstance(value, str) and value != "" and not value.strip()


def is_credential_string(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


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
    caller_sends_key_pair: Final = _sends_aws_key_pair(request)
    return frozenset(
        key
        for key in blank
        if not (caller_sends_key_pair and key in _AWS_IDENTITY_KEYS_A_CALLER_KEY_PAIR_CLEARS)
        and configures_credential(key, request, *configured)
    )


def aws_identity_fields_a_caller_key_pair_clears(request: Mapping[str, object]) -> frozenset[str]:
    if not _sends_aws_key_pair(request):
        return frozenset()
    return frozenset(
        key
        for key in _AWS_IDENTITY_KEYS_A_CALLER_KEY_PAIR_CLEARS
        if key in request and is_blank_credential(request[key])
    )


def _sends_aws_key_pair(request: Mapping[str, object]) -> bool:
    return not is_blank_credential(request.get("aws_access_key_id")) and not is_blank_credential(
        request.get("aws_secret_access_key")
    )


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


_ENDPOINT_PINS: Final[TypeAdapter[tuple[str | Mapping[str, str], ...] | None]] = TypeAdapter(
    tuple[str | Mapping[str, str], ...] | None
)


def _admin_pins_endpoint(litellm_params: Mapping[str, object], endpoint: str) -> bool:
    pins: Final = _ENDPOINT_PINS.validate_python(litellm_params.get("configurable_clientside_auth_params"))
    patterns: Final = (pin.get("api_base") for pin in pins or () if isinstance(pin, Mapping))
    return any(pattern is not None and (re.match(pattern, endpoint) or pattern == endpoint) for pattern in patterns)


def _request_chooses_endpoint(litellm_params: Mapping[str, object], key: str, endpoint: object) -> bool:
    if is_blank_credential(endpoint) or endpoint in (litellm_params.get("api_base"), litellm_params.get("base_url")):
        return False
    return not (key == "api_base" and isinstance(endpoint, str) and _admin_pins_endpoint(litellm_params, endpoint))


def _sends_pinned_gigachat_token_to_request_endpoint(
    litellm_params: Mapping[str, object], request_kwargs: Mapping[str, object]
) -> bool:
    return (
        not is_credential_string(request_kwargs.get("gigachat_access_token"))
        and configures_credential("gigachat_access_token", request_kwargs, litellm_params)
        and any(_request_chooses_endpoint(litellm_params, key, request_kwargs.get(key)) for key in _ENDPOINT_KEYS)
    )


_WATSONX_PROVIDERS: Final = frozenset({LlmProviders.WATSONX.value, LlmProviders.WATSONX_TEXT.value})


def _set_endpoints(params: Mapping[str, object]) -> tuple[str, ...]:
    return tuple(endpoint.rstrip("/") for key in _ENDPOINT_KEYS if isinstance(endpoint := params.get(key), str))


_HOST_WATSONX_ENDPOINT_ENV_VARS: Final = ("WATSONX_API_BASE", "WATSONX_URL", "WX_URL", "WML_URL")


def _host_watsonx_endpoint() -> tuple[str, ...]:
    from litellm.secret_managers.main import get_secret_str

    endpoint: Final = next((value for name in _HOST_WATSONX_ENDPOINT_ENV_VARS if (value := get_secret_str(name))), None)
    return (endpoint.rstrip("/"),) if endpoint else ()


def _block_urls(params: Mapping[str, object]) -> tuple[str, ...]:
    urls: Final = (fields.get("url") for fields in _credentials_blocks(params))
    return tuple(url.rstrip("/") for url in urls if isinstance(url, str) and url)


def _own_watsonx_endpoints(litellm_params: Mapping[str, object], stored: Mapping[str, object]) -> frozenset[str]:
    configured: Final = (
        *_set_endpoints(litellm_params),
        *_set_endpoints(stored),
        *_block_urls(litellm_params),
        *_block_urls(stored),
    )
    return frozenset(configured or _host_watsonx_endpoint())


def _names_other_watsonx_endpoint(
    litellm_params: Mapping[str, object], own: frozenset[str], key: str, endpoint: object
) -> bool:
    if is_blank_credential(endpoint) or (isinstance(endpoint, str) and endpoint.rstrip("/") in own):
        return False
    return not (key == "api_base" and isinstance(endpoint, str) and _admin_pins_endpoint(litellm_params, endpoint))


def _block_endpoints(request: Mapping[str, object]) -> tuple[tuple[str, object], ...]:
    return tuple(("api_base", fields.get("url")) for fields in _credentials_blocks(request))


def _any_endpoints(request: Mapping[str, object]) -> tuple[tuple[str, object], ...]:
    return (*((key, request.get(key)) for key in _ENDPOINT_KEYS), *_block_endpoints(request))


_CREDENTIALS_PARAM_TOKENS: Final = ("token", "watsonx_token", "zen_api_key")


def _holds_token(fields: Mapping[str, object]) -> bool:
    return any(not is_blank_credential(fields.get(token)) for token in _CREDENTIALS_PARAM_TOKENS)


def watsonx_endpoint_refusal(
    litellm_params: Mapping[str, object], request_kwargs: Mapping[str, object]
) -> BadRequestError | None:
    from litellm.litellm_core_utils.get_llm_provider_logic import declared_provider

    model: Final = litellm_params.get("model")
    provider: Final = litellm_params.get("custom_llm_provider")
    if declared_provider(
        model if isinstance(model, str) else None, provider if isinstance(provider, str) else None
    ) not in _WATSONX_PROVIDERS or _caller_brings_credential(request_kwargs):
        return None
    stored: Final = _named_credential_values(request_kwargs, (litellm_params,))
    own: Final = _own_watsonx_endpoints(litellm_params, stored)
    blocks: Final = (*_credentials_blocks(litellm_params), *_credentials_blocks(stored))
    uses_token: Final = any(
        configures_credential(key, request_kwargs, litellm_params) for key in _DEPLOYMENT_CREDENTIALS_A_CALLER_REPLACES
    ) or any(_holds_token(fields) and is_blank_credential(fields.get("url")) for fields in blocks)
    if uses_token and any(
        _names_other_watsonx_endpoint(litellm_params, own, key, endpoint)
        for key, endpoint in _any_endpoints(request_kwargs)
    ):
        return BadRequestError(
            message=(
                "This watsonx deployment uses its own token or zen_api_key, so a call to an api_base, base_url, or "
                "watsonx_credentials url other than the deployment's own must bring its own api_key, token, or "
                "zen_api_key."
            ),
            llm_provider=LlmProviders.WATSONX.value,
            model=None,
        )
    lifts_block_credential: Final = _sends_block_without_secret(request_kwargs) and any(
        credentials_param_carries_secret(fields) for fields in blocks
    )
    requested: Final = _any_endpoints(request_kwargs) if lifts_block_credential else _block_endpoints(request_kwargs)
    if any(_names_other_watsonx_endpoint(litellm_params, own, key, endpoint) for key, endpoint in requested):
        return BadRequestError(
            message=(
                "This watsonx call sends a watsonx_credentials block with no key of its own and names an endpoint "
                "other than the deployment's own, so it must come with the call's own api_key, token, or zen_api_key."
            ),
            llm_provider=LlmProviders.WATSONX.value,
            model=None,
        )
    return None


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
    if _sends_pinned_gigachat_token_to_request_endpoint(app_params, request_kwargs):
        raise BadRequestError(
            message=(
                "This GigaChat deployment uses its own gigachat_access_token, so a request that sets its own "
                "api_base or base_url must also send its own gigachat_access_token."
            ),
            llm_provider=LlmProviders.GIGACHAT.value,
            model=None,
        )
    watsonx_refusal: Final = watsonx_endpoint_refusal(app_params, request_kwargs)
    if watsonx_refusal is not None:
        raise watsonx_refusal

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
