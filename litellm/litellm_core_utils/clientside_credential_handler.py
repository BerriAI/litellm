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
import sys
from collections.abc import Iterable, Iterator, Mapping, MutableMapping
from itertools import chain
from types import MappingProxyType
from typing import Final, cast  # noqa: TID251  # narrows the untyped request dict for mutation

from pydantic import JsonValue, TypeAdapter, ValidationError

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
_REQUEST_SHAPE_FIELDS: Final = frozenset(
    (
        "api_version",
        "api_type",
        "vertex_project",
        "vertex_location",
        "region_name",
        "aws_region_name",
        "s3_region_name",
        "watsonx_region_name",
        "workspace_id",
        "use_ssl",
        DISABLE_WORKLOAD_IDENTITY_PARAM,
    )
)
_PROVIDERS_PINNED_BY_A_RUNTIME_ENDPOINT: Final = frozenset(
    (LlmProviders.BEDROCK.value, LlmProviders.BEDROCK_MANTLE.value)
)
_DEPLOYMENT_CREDENTIAL_FIELDS: Final = tuple(
    field
    for field in ("api_key", "litellm_credential_name", *_ADMIN_CONFIG_FIELDS_TO_CLEAR_ON_BASE_OVERRIDE)
    if field not in _REQUEST_SHAPE_FIELDS
)
_PER_USER_COPILOT_FIELDS: Final = frozenset(("litellm_credential_name", "github_copilot_auth_type"))
CREDENTIAL_AND_ENDPOINT_PARAMS: Final = UPSTREAM_BOUND_PARAMS | frozenset(
    (
        "gemini_api_key",
        "gigachat_access_token",
        "headers",
        "litellm_credential_name",
        "provider_specific_header",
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


AWS_CREDENTIAL_KEYS: Final = frozenset(
    field for field in CredentialLiteLLMParams.model_fields if field.startswith(("aws_", "s3_"))
)
CONFIGURABLE_CREDENTIAL_KEYS: Final = (
    *clientside_credential_keys,
    "litellm_credential_name",
    "organization",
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
_FALLBACK_FIELDS: Final = ("fallbacks", "context_window_fallbacks", "content_policy_fallbacks")
_FALLBACK_TARGETS: Final[TypeAdapter[tuple[JsonValue, ...]]] = TypeAdapter(tuple[JsonValue, ...])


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


def _endpoint_key(endpoint: str) -> str:
    scheme, separator, rest = endpoint.strip().rstrip("/").partition("://")
    host, slash, path = rest.partition("/")
    return f"{scheme.lower()}{separator}{host.lower()}{slash}{path}"


def _configured_endpoints(litellm_params: Mapping[str, object]) -> frozenset[str]:
    sources: Final = (litellm_params, _named_credential_values(MappingProxyType({}), (litellm_params,)))
    values: Final = chain.from_iterable((source.get(key) for key in _ENDPOINT_KEYS) for source in sources)
    return frozenset(_endpoint_key(value) for value in values if isinstance(value, str))


def _request_chooses_endpoint(litellm_params: Mapping[str, object], key: str, endpoint: object) -> bool:
    if is_blank_credential(endpoint):
        return False
    if not isinstance(endpoint, str):
        return True
    if _endpoint_key(endpoint) in _configured_endpoints(litellm_params):
        return False
    return not (key == "api_base" and _admin_pins_endpoint(litellm_params, endpoint))


def _pins_its_runtime_endpoint(litellm_params: Mapping[str, object]) -> bool:
    from litellm.litellm_core_utils.get_llm_provider_logic import declared_provider

    model: Final = litellm_params.get("model")
    provider: Final = litellm_params.get("custom_llm_provider")
    return is_credential_string(litellm_params.get("aws_bedrock_runtime_endpoint")) and (
        declared_provider(model if isinstance(model, str) else None, provider if isinstance(provider, str) else None)
        in _PROVIDERS_PINNED_BY_A_RUNTIME_ENDPOINT
    )


def _endpoints_in(value: JsonValue) -> Iterator[str]:
    match value:
        case dict():
            yield from (
                endpoint for key, endpoint in value.items() if key in _ENDPOINT_KEYS and isinstance(endpoint, str)
            )
            yield from chain.from_iterable(_endpoints_in(item) for item in value.values())
        case list():
            yield from chain.from_iterable(_endpoints_in(item) for item in value)
        case _:
            return


def _caller_endpoints(caller_request: Mapping[str, object]) -> frozenset[str] | None:
    try:
        fallbacks: Final = _FALLBACK_TARGETS.validate_python(
            tuple(caller_request.get(field) for field in _FALLBACK_FIELDS)
        )
    except ValidationError:
        return None
    top_level: Final = (caller_request.get(key) for key in _ENDPOINT_KEYS)
    endpoints: Final = chain(
        (value for value in top_level if isinstance(value, str)),
        chain.from_iterable(_endpoints_in(field) for field in fallbacks),
    )
    return frozenset(_endpoint_key(endpoint) for endpoint in endpoints)


def _set_by_caller(endpoint: object, caller_endpoints: frozenset[str] | None) -> bool:
    return caller_endpoints is None or not isinstance(endpoint, str) or _endpoint_key(endpoint) in caller_endpoints


def request_chooses_endpoint(
    litellm_params: Mapping[str, object],
    request_kwargs: Mapping[str, object],
    caller_request: Mapping[str, object] | None = None,
) -> bool:
    caller_endpoints: Final = None if caller_request is None else _caller_endpoints(caller_request)
    return not _pins_its_runtime_endpoint(litellm_params) and any(
        _request_chooses_endpoint(litellm_params, key, request_kwargs.get(key))
        and _set_by_caller(request_kwargs.get(key), caller_endpoints)
        for key in _ENDPOINT_KEYS
    )


def _opens_an_endpoint(entry: str | Mapping[str, str]) -> bool:
    return entry in _ENDPOINT_KEYS if isinstance(entry, str) else any(key in _ENDPOINT_KEYS for key in entry)


def _proxy_allows_client_side_credentials() -> bool:
    proxy_server: Final = sys.modules.get("litellm.proxy.proxy_server")
    match getattr(proxy_server, "general_settings", None):
        case {"allow_client_side_credentials": True}:
            return True
        case _:
            return False


def _admin_opens_endpoints_to_callers(litellm_params: Mapping[str, object]) -> bool:
    opt_ins: Final = _ENDPOINT_PINS.validate_python(litellm_params.get("configurable_clientside_auth_params"))
    return any(_opens_an_endpoint(entry) for entry in opt_ins or ()) or _proxy_allows_client_side_credentials()


def caller_chooses_endpoint(
    litellm_params: Mapping[str, object],
    request_kwargs: Mapping[str, object],
    caller_request: Mapping[str, object] | None = None,
) -> bool:
    return _admin_opens_endpoints_to_callers(litellm_params) and request_chooses_endpoint(
        litellm_params, request_kwargs, caller_request
    )


def _fields_cleared_on_base_override(litellm_params: Mapping[str, object], fields: Iterable[str]) -> frozenset[str]:
    from litellm.llms.github_copilot.per_user_auth import github_copilot_auth_mode

    # A per-user OAuth credential must survive the clear: dropping
    # litellm_credential_name / github_copilot_auth_type would flip the call to
    # shared mode and send the admin's Copilot token to the redirected host.
    # Per-user mode ignores the caller's api_base anyway (the session's
    # validated host wins), so keeping the mode is fail-closed.
    per_user: Final = github_copilot_auth_mode(
        litellm_params.get("litellm_credential_name"), litellm_params.get("github_copilot_auth_type")
    )
    return frozenset(field for field in fields if not (per_user and field in _PER_USER_COPILOT_FIELDS))


def without_deployment_credentials(
    params: Mapping[str, object], litellm_params: Mapping[str, object]
) -> dict[str, object]:  # mutable-ok: the attempt's own copy of the deployment params
    cleared: Final = _fields_cleared_on_base_override(litellm_params, _DEPLOYMENT_CREDENTIAL_FIELDS)
    return {key: value for key, value in params.items() if key not in cleared}


def _configures(value: object) -> bool:
    match value:
        case Mapping() if value:
            return True
        case _:
            return is_credential_string(value)


def keyless_redirect_refusal(
    litellm_params: Mapping[str, object],
    request_kwargs: Mapping[str, object],
    caller_request: Mapping[str, object] | None = None,
) -> BadRequestError | None:
    if not caller_chooses_endpoint(litellm_params, request_kwargs, caller_request):
        return None
    if any(not is_blank_credential(request_kwargs.get(field)) for field in _DEPLOYMENT_CREDENTIAL_FIELDS):
        return None
    stripped: Final = _fields_cleared_on_base_override(litellm_params, _DEPLOYMENT_CREDENTIAL_FIELDS)
    if not any(_configures(litellm_params.get(field)) for field in stripped):
        return None
    return BadRequestError(
        message=(
            "Rejected Request: this model's own credentials are never sent to an api_base or base_url the request "
            "chose. Send your own api_key with it, or ask the admin to pin the endpoint in "
            "configurable_clientside_auth_params."
        ),
        model=None,
        llm_provider=None,
    )


def deployment_params_for_request(
    litellm_params: Mapping[str, object],
    request_kwargs: Mapping[str, object],
    caller_request: Mapping[str, object] | None = None,
) -> dict[str, object]:  # mutable-ok: the attempt's own copy of the deployment params
    if not caller_chooses_endpoint(litellm_params, request_kwargs, caller_request):
        return dict(litellm_params)
    return without_deployment_credentials(litellm_params, litellm_params)


def _sends_pinned_gigachat_token_to_request_endpoint(
    litellm_params: Mapping[str, object], request_kwargs: Mapping[str, object]
) -> bool:
    return (
        not is_credential_string(request_kwargs.get("gigachat_access_token"))
        and configures_credential("gigachat_access_token", request_kwargs, litellm_params)
        and request_chooses_endpoint(litellm_params, request_kwargs)
    )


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
        if sends_api_key_secret_reference(litellm_params):  # pyright: ignore[reportUnknownArgumentType]  # litellm_params is the untyped request dict
            raise BadRequestError(
                message=(
                    "Rejected Request: this deployment's api_key is an oidc/ secret reference, so a request cannot "
                    "send it to an api_base of its own. Send your own api_key with the api_base."
                ),
                model=None,
                llm_provider=None,
            )

        for field in _fields_cleared_on_base_override(app_params, _ADMIN_CONFIG_FIELDS_TO_CLEAR_ON_BASE_OVERRIDE):
            cast(  # cast-ok: litellm_params is a mutable request dict at runtime
                "MutableMapping[str, object]", litellm_params
            ).pop(field, None)
            if field in request_kwargs:
                litellm_params[field] = request_kwargs[field]
        litellm_params[DISABLE_WORKLOAD_IDENTITY_PARAM] = True

    return litellm_params
