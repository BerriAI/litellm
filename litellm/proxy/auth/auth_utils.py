import importlib.util
import json
import os
import re
import sys
from collections.abc import Callable, Collection, Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache, lru_cache, partial
from ipaddress import IPv4Address, IPv4Network, IPv6Address, IPv6Network, ip_address, ip_network
from itertools import accumulate, chain, repeat
from logging import Logger
from types import MappingProxyType
from typing import (
    Annotated,
    Any,
    Final,
    Literal,
    NoReturn,
    Protocol,
    TypeAlias,
    cast,  # noqa: TID251  # request_data is a legacy bare dict
)

from fastapi import HTTPException, Request, status
from pydantic import BaseModel, BeforeValidator, ConfigDict, PositiveInt, TypeAdapter, ValidationError

import litellm
from litellm import Router, constants, provider_list
from litellm._logging import verbose_proxy_logger
from litellm.constants import (
    ADMIN_ONLY_BATCH_LIMIT_METADATA_KEYS,
    AUTHENTICATION_FAILURE_MARKER,
    DEFAULT_MAX_RECURSE_DEPTH,
    EMPTY_MAPPING,
    INVALID_VIRTUAL_KEY_ERROR_MARKER,
    MINIMUM_CUSTOM_KEY_LENGTH,
    MODEL_BATCH_ENQUEUED_TOKEN_LIMIT_METADATA_KEY,
    MODEL_LIMIT_MAX_BORROW_MULTIPLE_METADATA_KEY,
    STANDARD_CUSTOMER_ID_HEADERS,
)
from litellm.litellm_core_utils.clientside_credential_handler import (
    _ADMIN_CONFIG_FIELDS_TO_CLEAR_ON_BASE_OVERRIDE,  # pyright: ignore[reportPrivateUsage]  # one canonical list of deployment credential fields
    clientside_credential_keys,
    is_blank_credential,
    is_credential_string,
)
from litellm.litellm_core_utils.cloud_storage_security import REQUEST_S3_BUCKET_PARAMS, STORED_S3_BUCKET_PARAM
from litellm.litellm_core_utils.core_helpers import as_str_mapping, prompt_management_callback_names
from litellm.litellm_core_utils.credential_accessor import CredentialAccessor, reject_api_key_secret_reference
from litellm.litellm_core_utils.get_llm_provider_logic import inferred_provider
from litellm.litellm_core_utils.safe_json_loads import safe_json_loads
from litellm.litellm_core_utils.url_utils import (
    SSRFError,
    is_url_destination_allowed_by_host,
    provider_url_destination_candidates,
    validate_url,
)
from litellm.llms.azure.passthrough.transformation import AZURE_DEPLOYMENT_SEGMENT, azure_router_model_in_endpoint
from litellm.llms.nvidia_nim.passthrough.transformation import nvidia_nim_model_group_in_path
from litellm.llms.sap.credentials import (
    credential_document_names_server_files,
    reject_credential_document_naming_server_files,
)
from litellm.llms.watsonx.passthrough.transformation import (
    select_watsonx_pass_through_deployment,
    watsonx_pass_through_equal_model_groups,
    watsonx_pass_through_model_group,
)
from litellm.proxy._types import *
from litellm.proxy.auth.route_checks import GEMINI_V1_ACTION_ROUTE, RouteChecks
from litellm.proxy.common_utils.http_parsing_utils import (
    ResolvedModelTarget,
    dispatched_url_model,
    extract_nested_form_metadata,
    handler_url_model,
    read_request_path_params,
    resolve_inference_model,
    safe_get_request_parsed_body,
)
from litellm.proxy.pricing_currency import PRICING_CURRENCY_FIELD
from litellm.secret_managers.main import (
    async_get_secret_str_with_env_fallback,
    get_secret_str_with_env_fallback,
)
from litellm.types.passthrough_endpoints.pass_through_endpoints import (
    LITELLM_PASS_THROUGH_ENDPOINT_MARKER,
    LITELLM_URL_PASS_THROUGH_ENDPOINT_MARKER,
)
from litellm.types.router import (
    CONFIGURABLE_CLIENTSIDE_AUTH_PARAMS,
    ConfigurableClientsideParamsCustomAuth,
    Deployment,
    DeploymentTypedDict,
    LiteLLMParamsTypedDict,
    reject_server_owned_wif_fields,
    server_owned_wif_fields_present,
)
from litellm.types.router import reject_server_owned_wif_params as _reject_server_owned_wif_params
from litellm.types.utils import (
    OIDC_SECRET_REFERENCE_PREFIX,
    CustomPricingLiteLLMParams,
    LlmProviders,
    oauth_token_exchange_litellm_params,
)
from litellm.types.videos.main import DecodedVideoId
from litellm.utils import with_named_credential

_PASS_THROUGH_AUTH_FLAG: Final = TypeAdapter(bool)


# interface-ok: registration and request checks must agree on explicit auth values
def pass_through_auth_enabled(endpoint: Mapping[str, object], *, default: bool) -> bool:
    try:
        return _PASS_THROUGH_AUTH_FLAG.validate_python(endpoint.get("auth", default))
    except ValidationError:
        # Legacy raw YAML treats unrecognized values as public.
        return False


def pass_through_entry_serves(endpoint: Mapping[str, object], route: str, request: Request) -> bool:
    if endpoint.get("path", "") != route:
        return False
    methods: Final = endpoint.get("methods")
    if not isinstance(methods, (list, tuple)) or not methods:
        return True
    method: Final = request.scope.get("method")
    return isinstance(method, str) and method.upper() in (
        str(m).upper() for m in _LIST_ENTRIES.validate_python(methods)
    )


def pass_through_serving_entries(
    endpoints: Sequence[object], route: str, request: Request
) -> tuple[Mapping[str, object], ...]:
    """The proxy falls back to GET when no route handles HEAD directly."""
    entries: Final = tuple(
        cast(Mapping[str, object], endpoint)  # cast-ok: pass-through config keys are field names
        for endpoint in endpoints
        if isinstance(endpoint, dict)
    )
    serving: Final = tuple(endpoint for endpoint in entries if pass_through_entry_serves(endpoint, route, request))
    if not entries or serving:
        return serving
    method: Final[object] = request.scope.get("method")
    if not isinstance(method, str) or method.upper() != "HEAD":
        return serving
    as_get: Final = Request(scope={**request.scope, "method": "GET"})
    return tuple(endpoint for endpoint in entries if pass_through_entry_serves(endpoint, route, as_get))


def _forwarded_by_a_closed_entry(
    endpoints: Sequence[object], route: str, request: Request, *, default_auth: bool
) -> bool:
    """The handler forwards with the first registered entry for the path. When that is a broader include_subpath
    entry, its own auth setting decides, since the registry stores a missing auth and auth: false alike."""
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import InitPassThroughEndpointHelpers

    method: Final[object] = request.scope.get("method")
    forwarding: Final = InitPassThroughEndpointHelpers.get_registered_pass_through_route(
        route=route, method=method if isinstance(method, str) else None
    )
    if forwarding is None or forwarding.get("type") == "exact":
        return forwarding is not None and forwarding.get("auth") is True
    parent_path: Final = forwarding.get("path")
    at_parent_path: Final = pass_through_serving_entries(
        endpoints, parent_path if isinstance(parent_path, str) else "", request
    )
    parents: Final = tuple(entry for entry in at_parent_path if entry.get("include_subpath") is True)
    if parents:
        return any(pass_through_auth_enabled(entry, default=default_auth) for entry in parents)
    # the entry was saved again without include_subpath while its route still forwards: the route is open only
    # when it was registered with an explicit auth: false and nothing now at its path asks for a key
    return (
        forwarding.get("auth") is True
        or forwarding.get("auth_opt_out") is not True
        or any(pass_through_auth_enabled(entry, default=default_auth) for entry in at_parent_path)
    )


def pass_through_request_is_open(
    endpoints: Sequence[object], route: str, request: Request, *, default_auth: bool
) -> bool:
    if not request_dispatched_to_pass_through_endpoint(request) or _forwarded_by_a_closed_entry(
        endpoints, route, request, default_auth=default_auth
    ):
        return False
    serving: Final = pass_through_serving_entries(endpoints, route, request)
    return bool(serving) and not any(pass_through_auth_enabled(endpoint, default=default_auth) for endpoint in serving)


def is_unauthorized_error(exception: BaseException | None) -> bool:
    """True when the proxy itself rejected the caller's credentials with a 401."""
    if not isinstance(exception, (HTTPException, ProxyException)):
        return False

    code: Final[object] = getattr(exception, "code", None)
    status_code: Final[object] = code if code is not None else getattr(exception, "status_code", None)
    return str(status_code) == str(status.HTTP_401_UNAUTHORIZED)


def is_invalid_virtual_key_error(exception: BaseException | None) -> bool:
    """True when an authentication error rejects a malformed virtual key.

    Classifies only by the marker stamped where that 401 is raised. Message
    content is never inspected: other 401s interpolate caller-supplied values
    (vector store ids, organization ids) into their messages, so a phrase
    match would let a request body demote an authorization failure to the
    quiet log path.
    """
    return is_unauthorized_error(exception) and getattr(exception, INVALID_VIRTUAL_KEY_ERROR_MARKER, False) is True


def mark_authentication_failure(exception: BaseException) -> None:
    """Stamp a refusal made before the caller's credential authenticated, so it leaves no spend log row."""
    setattr(exception, AUTHENTICATION_FAILURE_MARKER, True)


def is_authentication_failure(exception: BaseException) -> bool:
    return getattr(exception, AUTHENTICATION_FAILURE_MARKER, False) is True


@contextmanager
def refusals_fail_authentication() -> Generator[None, None, None]:
    """Marks whatever the block raises, for code that runs before the caller's credential authenticates."""
    try:
        yield
    except Exception as e:
        mark_authentication_failure(e)
        raise


def log_model_access_denial(exc: BaseException) -> None:
    if not isinstance(exc, ModelAccessDeniedProxyException):
        return
    verbose_proxy_logger.warning(exc.sanitized_internal_message())


def mark_invalid_virtual_key_error(exception: ProxyException, is_invalid_virtual_key: bool) -> ProxyException:
    """Return an independently marked malformed-key exception after callback transformations."""
    if not is_invalid_virtual_key or str(exception.code) != str(status.HTTP_401_UNAUTHORIZED):
        return exception
    marked_exception: Final = ProxyException(
        message=exception.message,
        type=exception.type,
        param=exception.param,
        code=exception.code,
        headers=exception.headers.copy(),
        openai_code=None if exception.openai_code is None else str(exception.openai_code),
        provider_specific_fields=exception.provider_specific_fields,
    )
    setattr(marked_exception, INVALID_VIRTUAL_KEY_ERROR_MARKER, True)
    return marked_exception


def bearer_credential(authorization: str) -> str | None:
    scheme, _, credential = authorization.partition(" ")
    token: Final = credential.strip()
    return token if scheme.lower() in ("bearer", "dpop") and token else None


def get_request_ip_address(request: Request, use_x_forwarded_for: bool | None = False) -> str | None:
    client_ip = None
    if use_x_forwarded_for is True and "x-forwarded-for" in request.headers:
        client_ip = request.headers["x-forwarded-for"]
    elif request.client is not None:
        client_ip = request.client.host
    else:
        client_ip = ""

    return client_ip


_get_request_ip_address: Final = get_request_ip_address


def parse_key_ip_network(entry: str) -> IPv4Network | IPv6Network:
    network: Final = ip_network(entry, strict=False)
    if isinstance(network, IPv6Network) and network.prefixlen >= 96:
        mapped: Final = network.network_address.ipv4_mapped
        if mapped is not None:
            return IPv4Network((mapped, network.prefixlen - 96))
    return network


def _parse_client_address(client_ip: str | None) -> IPv4Address | IPv6Address:
    address: Final = ip_address(client_ip or "")
    mapped: Final = address.ipv4_mapped if isinstance(address, IPv6Address) else None
    return mapped if mapped is not None else address


@lru_cache(maxsize=4096)
def _parse_general_allowed_entry(entry: str) -> IPv4Network | IPv6Network | None:
    """The range a `general_settings.allowed_ips` entry names; None for a zoned, netmask or malformed entry."""
    _, slash, prefix = entry.partition("/")
    if "%" in entry or (slash and not (prefix.isascii() and prefix.isdigit())):
        return None
    try:
        return parse_key_ip_network(entry)
    except ValueError:
        return None


def _is_address_in_entry(client_address: IPv4Address | IPv6Address, entry: object) -> bool:
    network: Final = _parse_general_allowed_entry(entry) if isinstance(entry, str) else None
    return network is not None and client_address in network


@cache
def _forwarded_allow_ips_at_server_start() -> str | None:
    return os.environ.get("FORWARDED_ALLOW_IPS")


def record_forwarded_allow_ips_at_server_start() -> None:
    """Remember the FORWARDED_ALLOW_IPS the server is about to resolve the forwarders it trusts from.

    Runs at import and again once the CLI has decrypted KMS environment variables, both before the config file or the
    database can add environment_variables to os.environ. A value set after that changes nothing in the server.
    """
    _forwarded_allow_ips_at_server_start.cache_clear()
    _forwarded_allow_ips_at_server_start()


record_forwarded_allow_ips_at_server_start()


@cache
def _warn_ip_allowlist_trusts_loopback_forwarders() -> None:
    verbose_proxy_logger.warning(
        "allowed_ips is set and FORWARDED_ALLOW_IPS is not, so uvicorn and gunicorn take the client address from "
        "X-Forwarded-For on connections from 127.0.0.1, and anything that connects from this host can pick the "
        "address allowed_ips sees. Set FORWARDED_ALLOW_IPS=127.0.0.1,::1 if a reverse proxy on this host fronts "
        "LiteLLM, or set it to an empty value to trust no forwarder. Set it in the environment LiteLLM starts with: "
        "under environment_variables in the config file it is applied after the server has started and changes nothing."
    )


@cache
def _warn_ip_allowlist_trusts_every_forwarder() -> None:
    verbose_proxy_logger.warning(
        "allowed_ips is set and FORWARDED_ALLOW_IPS is *, so uvicorn and gunicorn take the client address from "
        "X-Forwarded-For on every connection, and anything that can send LiteLLM a request can pick the address "
        "allowed_ips sees. Set FORWARDED_ALLOW_IPS to the addresses of the reverse proxies that front LiteLLM."
    )


def warn_if_ip_allowlist_trusts_forwarders_it_should_not(
    forwarded_allow_ips: str | None, use_x_forwarded_for: bool | None
) -> None:
    if use_x_forwarded_for is True:
        return
    if forwarded_allow_ips is None:
        _warn_ip_allowlist_trusts_loopback_forwarders()
    elif "*" in (entry.strip() for entry in forwarded_allow_ips.split(",")):
        _warn_ip_allowlist_trusts_every_forwarder()


def enforce_key_ip_allowlist(
    allowed_ips: Sequence[str] | None,
    request: Request,
    use_x_forwarded_for: bool | None = False,
) -> None:
    if not allowed_ips:
        return

    warn_if_ip_allowlist_trusts_forwarders_it_should_not(_forwarded_allow_ips_at_server_start(), use_x_forwarded_for)
    client_ip: Final = get_request_ip_address(request, use_x_forwarded_for)
    try:
        client_address: Final = _parse_client_address(client_ip)
        networks: Final = tuple(parse_key_ip_network(entry) for entry in allowed_ips)
        if any(client_address in network for network in networks):
            return
    except ValueError:
        pass
    raise HTTPException(status.HTTP_403_FORBIDDEN, "Client IP is not allowed for this virtual key")


def enforce_request_key_ip_allowlist(allowed_ips: Sequence[str] | None, request: Request) -> None:
    if allowed_ips:
        from litellm.proxy.proxy_server import general_settings_view

        enforce_key_ip_allowlist(
            allowed_ips, request, use_x_forwarded_for=general_settings_view().get("use_x_forwarded_for") is True
        )


def _check_valid_ip(
    allowed_ips: list[str] | None,
    request: Request,
    use_x_forwarded_for: bool | None = False,
) -> tuple[bool, str | None]:
    """
    Returns if ip is allowed or not
    """
    if allowed_ips is None:  # if not set, assume true
        return True, None

    warn_if_ip_allowlist_trusts_forwarders_it_should_not(_forwarded_allow_ips_at_server_start(), use_x_forwarded_for)
    # if general_settings.get("use_x_forwarded_for") is True then use x-forwarded-for
    client_ip: Final = get_request_ip_address(request=request, use_x_forwarded_for=use_x_forwarded_for)

    if client_ip in allowed_ips:
        return True, client_ip
    if client_ip is None or "%" in client_ip:
        return False, client_ip
    try:
        client_address: Final = _parse_client_address(client_ip)
    except ValueError:
        return False, client_ip
    return any(_is_address_in_entry(client_address, entry) for entry in allowed_ips), client_ip


def check_complete_credentials(request_body: dict) -> bool:
    """
    if 'api_base' in request body. Check if complete credentials given. Prevent malicious attacks.

    Supplying an ``api_key`` is necessary but not sufficient: even with
    credentials supplied, an ``api_base`` / ``base_url`` that resolves to a
    private/internal/cloud-metadata address would still allow the proxy to
    be used as an SSRF pivot. Validate any URL fields here so the gate
    can't be bypassed with ``api_key=anything`` plus a malicious target.
    """
    given_model: str | None = None

    given_model = request_body.get("model")
    if given_model is None:
        return False

    if (
        "sagemaker" in given_model
        or "bedrock" in given_model
        or "vertex_ai" in given_model
        or "vertex_ai_beta" in given_model
    ):
        # complex credentials - easier to make a malicious request
        return False

    api_key_value: Final = request_body.get("api_key")
    if not (api_key_value and isinstance(api_key_value, str) and api_key_value.strip()):
        return False

    # ``validate_url`` itself doesn't consult the toggle; ``safe_get`` /
    # ``async_safe_get`` do. Mirror that here so admins who explicitly
    # disabled URL validation (e.g. for an internal Ollama endpoint they
    # accept the SSRF risk for) aren't blocked at the proxy boundary.
    if getattr(litellm, "user_url_validation", False):
        for url_field in ("api_base", "base_url"):
            url_value = request_body.get(url_field)
            if not url_value or not isinstance(url_value, str):
                continue
            try:
                validate_url(url_value)
            except SSRFError as e:
                raise ValueError(
                    f"Rejected request: client-side {url_field}={url_value!r} is rejected by the SSRF guard ({e})."
                )

    return True


def check_regex_or_str_match(request_body_value: Any, regex_str: str) -> bool:
    """
    Check if request_body_value matches the regex_str or is equal to param
    """
    if re.match(regex_str, request_body_value) or regex_str == request_body_value:
        return True
    return False


def _is_param_allowed(
    param: str,
    request_body_value: object,
    configurable_clientside_auth_params: CONFIGURABLE_CLIENTSIDE_AUTH_PARAMS,
) -> bool:
    """
    Check if param is a str or dict and if request_body_value is in the list of allowed values
    """
    if configurable_clientside_auth_params is None:
        return False

    for item in configurable_clientside_auth_params:
        if isinstance(item, str) and param == item:
            return True
        elif isinstance(item, dict):
            if param == "api_base" and check_regex_or_str_match(
                request_body_value=request_body_value,
                regex_str=item["api_base"],
            ):  # assume param is a regex
                return True

    return False


def deployment_clientside_auth_params(litellm_params: LiteLLMParamsTypedDict) -> CONFIGURABLE_CLIENTSIDE_AUTH_PARAMS:
    if "configurable_clientside_auth_params" not in litellm_params:
        return None
    return litellm_params["configurable_clientside_auth_params"]


_DEPLOYMENT_LIST: Final = TypeAdapter(tuple[DeploymentTypedDict, ...], config=ConfigDict(arbitrary_types_allowed=True))


def _model_group_deployments(
    model: str, llm_router: Router, team_id: str | None = None
) -> Sequence[DeploymentTypedDict]:
    return _routed_group_deployments(model, llm_router, team_id) or _deployments_serving_litellm_model(
        model, llm_router, team_id
    )


def _routed_group_deployments(
    model: str, llm_router: Router, team_id: str | None = None
) -> Sequence[DeploymentTypedDict]:
    registry: Final = llm_router.registry()
    provider_group: Final = model.split("/", 1)[0]
    if team_id is not None and registry.routing_group(model) is None:
        team_deployments: Final = registry.deployments(
            model, source="all", team_id=team_id
        ) or _DEPLOYMENT_LIST.validate_python(registry.deployments(model, source="wildcard", team_id=team_id))
        if team_deployments:
            return team_deployments
    return (
        registry.deployments(model, source="routed_group", team_id=team_id)
        or (registry.deployments(provider_group, team_id=team_id) if provider_group in provider_list else None)
        or ()
    )


def _deployments_serving_litellm_model(
    model: str, llm_router: Router, team_id: str | None
) -> Sequence[DeploymentTypedDict]:
    """The deployments the proxy serves a provider model name with when no group or wildcard has that name."""
    return tuple(
        deployment
        for deployment in llm_router.registry().deployments(team_id=team_id) or ()
        if _configured_model(deployment["litellm_params"]) == model
    )


def _configured_model(litellm_params: Mapping[str, object]) -> object:
    return litellm_params.get("model")


_VERTEX_TARGET_READING_PROVIDERS: Final[frozenset[str]] = frozenset(
    (
        LlmProviders.VERTEX_AI.value,
        LlmProviders.VERTEX_AI_BETA.value,
        LlmProviders.GEMINI.value,
        LlmProviders.GDC.value,
        LlmProviders.ANTHROPIC_GOOGLE_CLOUD.value,
    )
)
_AWS_CREDENTIAL_READING_PROVIDERS: Final[frozenset[str]] = frozenset(
    (
        LlmProviders.BEDROCK.value,
        LlmProviders.BEDROCK_MANTLE.value,
        LlmProviders.SAGEMAKER.value,
        LlmProviders.SAGEMAKER_CHAT.value,
        LlmProviders.SAGEMAKER_NOVA.value,
        LlmProviders.AWS_POLLY.value,
        LlmProviders.AWS_TEXTRACT.value,
        LlmProviders.STRANDS_DECIDER.value,
    )
)
_AWS_CREDENTIAL_READING_OR_FORWARDING_PROVIDERS: Final = _AWS_CREDENTIAL_READING_PROVIDERS | frozenset(
    (LlmProviders.AUTO_ROUTER.value,)
)


def _is_prompt_management_prefix(prefix: str) -> bool:
    known: Final = litellm._known_custom_logger_compatible_callbacks  # pyright: ignore[reportPrivateUsage]  # the router picks prompt-management deployments from this same list
    return prefix in prompt_management_callback_names(known)


def _wrapped_model(model: str) -> str:
    prefix, separator, wrapped = model.partition("/")
    return wrapped if separator and _is_prompt_management_prefix(prefix) else model


def _deployment_provider(litellm_params: Mapping[str, object]) -> str | None:
    match litellm_params:
        case {"custom_llm_provider": str(declared)} if declared and not _is_prompt_management_prefix(declared):
            return declared
        case {"model": str(model)}:
            return inferred_provider(_wrapped_model(model))
        case _:
            return None


def _model_group_reads(
    reading_providers: frozenset[str], model: str, llm_router: Router | None, team_id: str | None = None
) -> bool:
    if llm_router is None:
        return True
    deployments: Final = _model_group_deployments(model, llm_router, team_id)
    providers: Final = frozenset(_deployment_provider(deployment["litellm_params"]) for deployment in deployments)
    return not deployments or None in providers or bool(providers & reading_providers)


def _leaves_aws_region_to_caller(litellm_params: Mapping[str, object]) -> bool:
    return (
        _deployment_provider(litellm_params) in _AWS_CREDENTIAL_READING_PROVIDERS
        and litellm_params.get("aws_region_name") is None
        and litellm_params.get("litellm_credential_name") is None
    )


def _never_reads_aws_fields(litellm_params: Mapping[str, object]) -> bool:
    provider: Final = _deployment_provider(litellm_params)
    return provider is not None and provider not in _AWS_CREDENTIAL_READING_OR_FORWARDING_PROVIDERS


def _deployment_allows(param: str, request_body_value: object, litellm_params: LiteLLMParamsTypedDict) -> bool:
    return (
        param == "aws_region_name"
        and (_leaves_aws_region_to_caller(litellm_params) or _never_reads_aws_fields(litellm_params))
    ) or _is_param_allowed(
        param=param,
        request_body_value=request_body_value,
        configurable_clientside_auth_params=deployment_clientside_auth_params(litellm_params),
    )


UnresolvedModel: TypeAlias = Literal["reads", "deferred"]


def _model_group_reads_aws(
    model: str, llm_router: Router | None, team_id: str | None, unresolved: UnresolvedModel
) -> bool:
    deployments: Final = _model_group_deployments(model, llm_router, team_id) if llm_router is not None else ()
    if deployments:
        providers: Final = frozenset(_deployment_provider(deployment["litellm_params"]) for deployment in deployments)
        return None in providers or bool(providers & _AWS_CREDENTIAL_READING_OR_FORWARDING_PROVIDERS)
    provider: Final = inferred_provider(model)
    if provider is not None:
        return provider in _AWS_CREDENTIAL_READING_OR_FORWARDING_PROVIDERS
    return llm_router is None or not model or unresolved == "reads"


def _allow_model_level_clientside_configurable_parameters(
    model: str, param: str, request_body_value: object, llm_router: Router | None, team_id: str | None = None
) -> bool:
    """
    The router, not the caller, picks which deployment serves the request, so an
    opt-in counts only when every deployment of the model group, already alias
    resolved, carries it
    """
    if llm_router is None:
        return False
    deployments: Final = (
        _model_group_deployments(model, llm_router, team_id)
        if param == "aws_region_name"
        else _routed_group_deployments(model, llm_router, team_id)
    )
    return bool(deployments) and all(
        _deployment_allows(param, request_body_value, deployment["litellm_params"]) for deployment in deployments
    )


def _pins_api_base(api_base: str, configurable_clientside_auth_params: CONFIGURABLE_CLIENTSIDE_AUTH_PARAMS) -> bool:
    return any(
        isinstance(item, dict) and check_regex_or_str_match(request_body_value=api_base, regex_str=item["api_base"])
        for item in configurable_clientside_auth_params or ()
    )


def _endpoint_key(url: str) -> str:
    scheme, separator, rest = url.strip().rstrip("/").partition("://")
    host, slash, path = rest.partition("/")
    return f"{scheme.lower()}{separator}{host.lower() if host.isascii() else host}{slash}{path}"


def _named_credential_endpoints(params: Mapping[str, object]) -> Mapping[str, object]:
    match params:
        case {"litellm_credential_name": str(name)} if name:
            credential: Final = CredentialAccessor.find_credential(name)
            return credential.credential_values if credential is not None else MappingProxyType({})
        case _:
            return MappingProxyType({})


def _configured_endpoints(params: Mapping[str, object]) -> frozenset[str]:
    sources: Final = (params, _named_credential_endpoints(params))
    values: Final = chain.from_iterable((source.get(param) for param in _CALLER_ENDPOINT_PARAMS) for source in sources)
    return frozenset(_endpoint_key(value) for value in values if isinstance(value, str) and value.strip())


def _deployment_chose_endpoint(litellm_params: LiteLLMParamsTypedDict, param: str, endpoint: str) -> bool:
    return _endpoint_key(endpoint) in _configured_endpoints(litellm_params) or (
        param == "api_base" and _pins_api_base(endpoint, deployment_clientside_auth_params(litellm_params))
    )


def _model_group_chose_endpoint(model: str, param: str, endpoint: str, llm_router: Router, team_id: str | None) -> bool:
    deployments: Final = _model_group_deployments(model, llm_router, team_id)
    return bool(deployments) and all(
        _deployment_chose_endpoint(deployment["litellm_params"], param, endpoint) for deployment in deployments
    )


# Config dicts whose entries are spread as ``**dict`` into outbound LLM
# API calls. ``litellm_embedding_config`` is consumed by the Milvus
# vector store transformer. ``extra_body`` is the OpenAI-SDK passthrough
# container: provider modules pull provider-auth fields out of it
# (e.g. Azure's ``extra_body.azure_ad_token``, Bedrock's
# ``extra_body.aws_web_identity_token``) without re-validating, so the
# banned-key check has to descend into it the same way it descends into
# ``litellm_embedding_config``.
# Re-exported from litellm.types.router, where it lives so the router can call it on a
# post-authentication merge without core importing from the proxy package.
reject_server_owned_wif_params = _reject_server_owned_wif_params

_CREDENTIAL_VALUES: Final = TypeAdapter(dict[str, object])
_DECODED_JSON: Final = TypeAdapter(object)
_REQUEST_BODY: Final = TypeAdapter(Mapping[str, object])
_LIST_ENTRIES: Final = TypeAdapter(tuple[object, ...])


def reject_federated_credential_reference(body: Mapping[str, object]) -> None:
    """Raise ``ValueError`` if a request body picks a server-owned identity by credential name.

    ``load_credentials_from_list`` merges a named credential's values into the call, so a body
    naming a federated credential moves the token exchange onto that credential's federation rule
    and organization exactly as sending the federation fields inline would, which
    ``reject_server_owned_wif_params`` already refuses, and a body naming one whose ``api_key`` is
    an ``oidc/`` secret reference gets the proxy to read that secret for a call it shapes. Attaching
    either is a deployment decision, so it is refused with no client-side opt-in to relax it, the
    same as the inline form.

    Only credentials already loaded into memory can be resolved here, which is every credential the
    proxy would resolve for the call itself: ``load_credentials_from_list`` reads the same list.
    ``route_manages_deployments`` names the routes this is not applied to, where choosing the
    credential a deployment federates through is the point of the call.
    """
    named: Final = body.get("litellm_credential_name")
    if not isinstance(named, str) or not named:
        return
    wif_fields: Final = server_owned_wif_fields_present(
        _CREDENTIAL_VALUES.validate_python(CredentialAccessor.get_credential_values(named))
    )
    if wif_fields:
        raise ValueError(
            f"Rejected Request: litellm_credential_name={named!r} names a credential configured for "
            f"workload identity federation or OAuth token exchange, or holding an oidc/ api_key secret "
            f"reference ({wif_fields[0]}), which a request body cannot choose. "
            "A proxy admin attaches it to a deployment."
        )


_DEPLOYMENT_MANAGEMENT_ROUTES: Final[frozenset[str]] = frozenset(
    ("/model/new", "/model/update", "/model/delete", "/health/test_connection")
)
_DEPLOYMENT_ID_UPDATE_ROUTE: Final = re.compile(r"^/model/[^/]+/update$")
_MCP_SERVER_MANAGEMENT_ROUTE: Final = re.compile(r"^/v1/mcp/server(?:/.*)?$")


def route_manages_deployments(route: str | None) -> bool:
    """Whether ``route`` configures a deployment instead of calling one.

    These are the routes that reach ``ModelManagementAuthChecks.can_user_make_model_call``, where
    a federated write is judged by ``_reject_non_admin_wif_write`` against what the write sets and
    what the deployment already stores: a proxy admin goes through, anyone else is refused with a
    403 naming the field. ``reject_federated_credential_reference`` runs ahead of that gate on
    every route, so without this exemption a proxy admin could not attach a federated credential
    to a deployment over the API or the Admin UI at all, leaving a static ``config.yaml`` entry as
    the only way to configure the feature the rejection tells the caller to go configure.
    """
    return route is not None and (
        route in _DEPLOYMENT_MANAGEMENT_ROUTES or _DEPLOYMENT_ID_UPDATE_ROUTE.fullmatch(route) is not None
    )


def route_manages_mcp_servers(route: str | None) -> bool:
    return route is not None and _MCP_SERVER_MANAGEMENT_ROUTE.fullmatch(route) is not None


VERTEX_TARGET_PARAMS: Final[frozenset[str]] = frozenset(
    ("vertex_project", "vertex_location", "vertex_ai_project", "vertex_ai_location")
)
AWS_CREDENTIAL_AND_REGION_PARAMS: Final[tuple[str, ...]] = (
    "aws_access_key_id",
    "aws_secret_access_key",
    "aws_session_token",
    "aws_region_name",
)
_ROUTES_THAT_NAME_THEIR_VERTEX_TARGET: Final[frozenset[str]] = frozenset(
    ("/vertex_ai/live", "/rag/ingest", "/v1/rag/ingest")
)


def _without_route_named_vertex_target(request_body: Mapping[str, object], route: str | None) -> Mapping[str, object]:
    if route not in _ROUTES_THAT_NAME_THEIR_VERTEX_TARGET:
        return request_body
    return MappingProxyType({key: value for key, value in request_body.items() if key not in VERTEX_TARGET_PARAMS})


_AZURE_ENTRA_CREDENTIAL_PARAMS: Final[tuple[str, ...]] = (
    "tenant_id",
    "client_id",
    "client_secret",
    "azure_username",
    "azure_password",
    "azure_scope",
)
_MCP_OAUTH_CLIENT_FORM_FIELDS: Final[frozenset[str]] = frozenset(("client_id", "client_secret"))
_TRANSCRIPTION_SESSION_ROUTES: Final[frozenset[str]] = frozenset(
    (
        "/v1/realtime/transcription_sessions",
        "/realtime/transcription_sessions",
        "/openai/v1/realtime/transcription_sessions",
    )
)
_TRANSCRIPTION_SESSION_FIELDS: Final[frozenset[str]] = frozenset(("client_secret",))
_TOKEN_INTROSPECTION_ROUTE: Final = "/introspect"
_RAG_INGEST_ROUTES: Final[frozenset[str]] = frozenset(("/v1/rag/ingest", "/rag/ingest"))
_AWS_CREDENTIAL_AND_REGION_FIELDS: Final = frozenset(AWS_CREDENTIAL_AND_REGION_PARAMS)
_RAG_INGEST_VECTOR_STORE_FIELDS: Final[frozenset[str]] = frozenset(("aws_region_name",))
STORED_CREDENTIAL_PARAM: Final = "litellm_credential_name"
_BANNED_PARAMS_ALLOWED_IN_METADATA: Final[frozenset[str]] = VERTEX_TARGET_PARAMS | frozenset(
    (*_AZURE_ENTRA_CREDENTIAL_PARAMS, *AWS_CREDENTIAL_AND_REGION_PARAMS, STORED_CREDENTIAL_PARAM)
)
_VECTOR_STORE_REGISTRATION_ROUTES: Final[frozenset[str]] = frozenset(("/vector_store/new", "/vector_store/update"))


def _params_owned_by_route(route: str | None) -> frozenset[str]:
    if route in _TRANSCRIPTION_SESSION_ROUTES:
        return _TRANSCRIPTION_SESSION_FIELDS
    if route in _RAG_INGEST_ROUTES:
        return _RAG_INGEST_VECTOR_STORE_FIELDS
    if route_manages_mcp_servers(route) or route == _TOKEN_INTROSPECTION_ROUTE:
        return _MCP_OAUTH_CLIENT_FORM_FIELDS
    if route_manages_deployments(route) or route in _VECTOR_STORE_REGISTRATION_ROUTES:
        return frozenset((STORED_CREDENTIAL_PARAM,))
    return frozenset()


_NESTED_CONFIG_KEYS: Final[tuple[str, ...]] = ("litellm_embedding_config", "extra_body")

# Metadata containers that carry per-request configuration consumed by the
# observability callbacks. The same banned-param list applies — a value
# under ``metadata.langfuse_host`` redirects the same Langfuse client and
# leaks the same credentials as the root-level ``langfuse_host``, but the
# original check only walked the request-body root, so the metadata path
# was an unintentional bypass.
_NESTED_METADATA_KEYS: Final[tuple[str, ...]] = ("metadata", "litellm_metadata")

# Banned request-body params. The same list applies to every entry in
# ``_NESTED_CONFIG_KEYS`` (dicts spread as ``**kwargs`` into outbound
# calls) and ``_NESTED_METADATA_KEYS`` (dicts read directly by integration
# callbacks), so a single banned name is enforced wherever the field can
# reach the call path from.
# Per-request observability params that are SAFE to accept from clients.
# These describe the request being logged (prompt version, sampling rate)
# without choosing the destination or the credentials, so they don't
# contribute to the data-exfil primitive that the rest of
# ``_supported_callback_params`` does.
_SAFE_CLIENT_CALLBACK_PARAMS: Final[frozenset[str]] = frozenset(
    {
        "langfuse_prompt_version",
        "langsmith_sampling_rate",
    }
)

# Observability fields that integrations read from the request body or
# metadata but that are not (yet) listed in ``_supported_callback_params``.
# Listed here so the proxy bans them today; the long-term cleanup is to
# fold these into the canonical allowlist so they share one source of
# truth with the rest.
_EXTRA_BANNED_OBSERVABILITY_PARAMS: Final[frozenset[str]] = frozenset(
    {
        "posthog_api_url",
        # ``phoenix_project_name`` / ``phoenix_project_name_override`` are NOT
        # banned: on the proxy the Phoenix integrations only read them from
        # ``user_api_key_auth_metadata`` (key/team config), so the bare request
        # fields are inert and rejecting them just breaks SDK-style callers.
        # Server-reserved: written exclusively by add_user_api_key_auth_to_request_metadata
        # from the authenticated key's database record.  A caller-supplied value
        # would survive the server merge and let an authenticated user redirect
        # their Arize/Phoenix telemetry into arbitrary projects.
        "user_api_key_auth_metadata",
        "wandb_api_key",
        "weave_project_id",
    }
)


def _build_banned_observability_params() -> frozenset[str]:
    """Derive the observability ban list from the canonical allowlist.

    ``_supported_callback_params`` and ``_request_blocked_callback_params`` in
    ``litellm/litellm_core_utils/initialize_dynamic_callback_params.py`` is
    the single place that enumerates every observability field integrations
    resolve from kwargs/metadata, plus fields that integration code explicitly
    blocks from request-supplied callback params. Subtract the small set of
    informational fields (``_SAFE_CLIENT_CALLBACK_PARAMS``) and union with the
    extras the canonical allowlist hasn't caught up to yet. New integrations
    added to the canonical allowlist are banned by default, which is the safe
    failure mode.
    """
    from litellm.litellm_core_utils.initialize_dynamic_callback_params import (
        _request_blocked_callback_params,
        _supported_callback_params,
    )

    return (
        (frozenset(_supported_callback_params) - _SAFE_CLIENT_CALLBACK_PARAMS)
        | frozenset(_request_blocked_callback_params)
        | _EXTRA_BANNED_OBSERVABILITY_PARAMS
    )


_BANNED_REQUEST_BODY_PARAMS: Final[tuple[str, ...]] = (
    "api_base",
    "base_url",
    "user_config",
    "aws_sts_endpoint",
    "aws_web_identity_token",
    "aws_role_name",
    # Remaining AWS identity selectors. ``get_credentials`` prefers a named
    # profile over the deployment's static keys, so a caller-supplied
    # ``aws_profile_name`` signs Bedrock and S3 requests as any profile
    # present on the proxy host; the two AssumeRole knobs are banned with it
    # so the whole identity-selection family lives behind the same opt-in.
    "aws_profile_name",
    "aws_session_name",
    "aws_external_id",
    "aws_session_tags",
    *AWS_CREDENTIAL_AND_REGION_PARAMS,
    "vertex_credentials",
    "vertex_location",
    "vertex_project",
    "vertex_ai_location",
    "vertex_ai_project",
    # Azure managed-identity / federated-auth token. The Azure provider
    # transformer reads ``azure_ad_token`` (top-level or via
    # ``extra_body``) and resolves it through ``get_secret`` before
    # passing it as the bearer token to the Azure endpoint, so a
    # caller-supplied value is the same exfil shape as
    # ``aws_web_identity_token`` on the Bedrock path.
    "azure_ad_token",
    *_AZURE_ENTRA_CREDENTIAL_PARAMS,
    # Endpoint-targeting fields that retarget the outbound request or
    # an observability callback. An attacker-controlled value either
    # exfiltrates the request payload (incl. messages + admin-set
    # tokens) to the attacker's host, or coerces the proxy into
    # authenticating against the attacker's host with admin secrets.
    "aws_bedrock_runtime_endpoint",
    "aws_bedrock_control_plane_endpoint",
    # Bedrock project/workspace association. Deployments pin this to
    # enforce a data-retention policy, so a caller-supplied value would
    # re-route the request's retention and accounting to any project
    # reachable with the deployment's shared AWS credentials.
    "aws_bedrock_project_id",
    "workspace_id",
    "aws_workspace_id",
    "anthropic_workspace_id",
    "anthropic-workspace-id",
    "bedrock_tags",
    # Deployment-pinned AgentCore session: every new caller-chosen value provisions another microVM.
    "agentcore_runtime_session_id",
    # Provider-specific endpoint overrides that flow into the outbound
    # request via ``optional_params``. Same threat as ``api_base``:
    # ``s3_endpoint_url`` redirects Bedrock file uploads to attacker
    # S3; ``sagemaker_base_url`` redirects all SageMaker traffic;
    # ``deployment_url`` redirects SAP deployments.
    "s3_endpoint_url",
    "s3_bucket_name",
    "s3_output_bucket_name",
    STORED_S3_BUCKET_PARAM,
    "allow_legacy_cloud_file_ids",
    "sagemaker_base_url",
    "deployment_url",
    "gigachat_auth_url",
    # NVIDIA Riva fields consumed by the audio-transcription handler
    # via ``optional_params``. Banned for the same reason as the
    # provider-specific entries above: a caller-supplied value retargets
    # the request away from the admin's pinned configuration.
    "nvcf_function_id",
    "use_ssl",
    "riva_offline",
    # Per-deployment opt-in that hands the whole call to the Rust core. It is a
    # deployment decision, not a request one: the Rust path uses its own client
    # rather than the one the deployment configured, and reports no post_call,
    # so a caller-supplied value picks a transport and a callback surface the
    # admin did not choose.
    "rust",
    # Deployment opt-in: a caller-supplied false would switch off identity
    # forwarding and let the caller choose the `user` Fireworks sees.
    "fireworks_forward_user_id",
    # SDK-only field; also rejected outright in is_request_body_safe.
    "model_list",
    "vertex_ai_credentials",
    # The deployment or saved credential determines subscription billing.
    "anthropic_auth_type",
    # Stored credentials are proxy-wide, so a caller naming one would run the call on any team's provider key.
    STORED_CREDENTIAL_PARAM,
    # Per-user GitHub Copilot connection slots: the mode is decided by the
    # stored credential's values and the caller's connection by the proxy's own
    # secret_fields, so a body-supplied value could only spoof either.
    "github_copilot_auth_type",
    "github_copilot_host",
    "user_provider_credentials",
    "github_copilot_user_session",
    # Observability credentials, hosts, and project identifiers: derived
    # from the canonical ``_supported_callback_params`` allowlist so new
    # integrations are covered automatically. Sorted for stable iteration
    # order and reviewable diffs.
    *sorted(_build_banned_observability_params()),
    *sorted(CustomPricingLiteLLMParams.model_fields.keys()),
    PRICING_CURRENCY_FIELD,
)

_SECRET_REFERENCE_PREFIXES: Final[tuple[str, ...]] = ("os.environ/", OIDC_SECRET_REFERENCE_PREFIX)
_SECRET_RESOLVING_PARAMS: Final[frozenset[str]] = frozenset(
    (*_BANNED_REQUEST_BODY_PARAMS, *_ADMIN_CONFIG_FIELDS_TO_CLEAR_ON_BASE_OVERRIDE, *clientside_credential_keys)
) - {STORED_CREDENTIAL_PARAM}


def _reject_secret_references(body: Mapping[str, object]) -> None:
    _reject_secret_reference_in(MappingProxyType({k: v for k, v in body.items() if k in _SECRET_RESOLVING_PARAMS}))


def _reject_secret_reference_in(params: Mapping[str, object]) -> None:
    referencing: Final = next(
        (
            param
            for param, value in params.items()
            if isinstance(value, str) and value.startswith(_SECRET_REFERENCE_PREFIXES)
        ),
        None,
    )
    if referencing is not None:
        raise ValueError(
            f"Rejected Request: {referencing} holds a secret reference, which only a deployment or credential a "
            "proxy admin configures can carry."
        )


_BANNED_EXTRA_BODY_PARAMS: Final[tuple[str, ...]] = (*_BANNED_REQUEST_BODY_PARAMS, "fallbacks")
_BANNED_METADATA_PARAMS: Final[tuple[str, ...]] = tuple(
    param for param in _BANNED_REQUEST_BODY_PARAMS if param not in _BANNED_PARAMS_ALLOWED_IN_METADATA
)


def _routed_opt_in_hop(
    frontier_and_reached: tuple[frozenset[str], frozenset[str]], router_and_team: tuple[Router, str | None]
) -> tuple[frozenset[str], frozenset[str]]:
    frontier, reached = frontier_and_reached
    llm_router, team_id = router_and_team
    deployments: Final = chain.from_iterable(
        _routed_group_deployments(model, llm_router, team_id) for model in frontier
    )
    routed_groups: Final = frozenset(deployment["model_name"] for deployment in deployments) - reached
    fallbacks: Final = frozenset[str]().union(
        *(router_fallback_model_names(name, llm_router, _EVERY_FALLBACK_TYPE) for name in routed_groups)
    )
    registry: Final = llm_router.registry()
    next_hop: Final = (
        routed_groups | frozenset(registry.resolve(name, kind="alias") or name for name in fallbacks)
    ) - reached
    return next_hop, reached | next_hop


def _opt_in_model_groups(
    requested_models: tuple[str, ...], llm_router: Router | None, team_id: str | None = None
) -> frozenset[str]:
    requested: Final = frozenset(requested_models)
    if llm_router is None:
        return requested
    registry: Final = llm_router.registry()
    routed: Final = frozenset(registry.resolve(name, kind="alias") or name for name in requested)
    fallbacks: Final = frozenset[str]().union(
        *(router_fallback_model_names(name, llm_router, _EVERY_FALLBACK_TYPE) for name in requested | routed)
    )
    groups: Final = routed | frozenset(registry.resolve(name, kind="alias") or name for name in fallbacks)
    hops: Final = accumulate(repeat((llm_router, team_id)), _routed_opt_in_hop, initial=(groups, groups))
    _, reached = next(hop for hop in hops if not hop[0])
    return reached


_MAX_OPT_IN_FALLBACK_MODELS: Final = 100


def runs_as_comma_batch(route: str | None, body_skips_batch: bool) -> bool:
    return not body_skips_batch and (
        route is None or (route.endswith("/chat/completions") and not route.startswith("/queue/"))
    )


def body_skips_comma_batch(route: str | None, request_fields: Mapping[str, object]) -> bool:
    from litellm.proxy.litellm_pre_call_utils import is_cursor_responses_request

    return (
        not is_blank_credential(request_fields.get("api_key"))
        or not is_blank_credential(request_fields.get("api_base"))
        or (route is not None and is_cursor_responses_request(route, request_fields))
    )


def parsed_body_skips_comma_batch(request: Request) -> bool:
    body: Final = safe_get_request_parsed_body(request)
    return body is not None and body_skips_comma_batch(get_request_route(request), body)


def _batch_members(models: tuple[str, ...], runs_as_batch: bool) -> tuple[str, ...]:
    if not runs_as_batch:
        return models
    return tuple(
        chain.from_iterable(
            tuple(member.strip() for member in model.split(",")) if "," in model else (model,) for model in models
        )
    )


@dataclass(frozen=True, slots=True)
class _OptInGroups:
    every: tuple[str, ...]
    vertex_target: tuple[str, ...]
    aws: tuple[str, ...]
    team_id: str | None = None
    reachable: tuple[str, ...] = ()

    def checked_for(self, param: str) -> tuple[str, ...]:
        if param in VERTEX_TARGET_PARAMS:
            return self.vertex_target
        if param in AWS_CREDENTIAL_AND_REGION_PARAMS:
            return self.aws
        return self.every


_OptInKey = tuple[str | tuple[str, str | None], ...]


def _opt_in_key(litellm_params: LiteLLMParamsTypedDict) -> _OptInKey:
    declared: Final = tuple(
        item if isinstance(item, str) else ("api_base", item.get("api_base"))
        for item in deployment_clientside_auth_params(litellm_params) or ()
    )
    return (*declared, "aws_region_name") if _leaves_aws_region_to_caller(litellm_params) else declared


def _same_answer_key(
    model_group: str, llm_router: Router, team_id: str | None
) -> frozenset[tuple[str | None, _OptInKey]] | str:
    deployments: Final = _routed_group_deployments(model_group, llm_router, team_id)
    key: Final = frozenset(
        (_deployment_provider(deployment["litellm_params"]), _opt_in_key(deployment["litellm_params"]))
        for deployment in deployments
    )
    return key or model_group


def _distinct_opt_in_groups(
    model_groups: frozenset[str], llm_router: Router | None, team_id: str | None
) -> tuple[str, ...]:
    if llm_router is None:
        return tuple(sorted(model_groups))
    return tuple(
        {
            _same_answer_key(model_group, llm_router, team_id): model_group for model_group in sorted(model_groups)
        }.values()
    )


def _resolve_opt_in_groups(
    models: tuple[str, ...],
    fallback_models: tuple[str, ...],
    llm_router: Router | None,
    team_id: str | None = None,
    *,
    served_models: tuple[str, ...] | None = None,
    served_fallback_models: tuple[str, ...] = (),
    unresolved: UnresolvedModel = "reads",
    aws_fields_reach_provider: bool = True,
    runs_as_batch: bool = True,
) -> _OptInGroups:
    requested: Final = (*_batch_members(models, runs_as_batch), *fallback_models)
    if len(frozenset(requested[1:])) > _MAX_OPT_IN_FALLBACK_MODELS:
        raise ValueError(
            f"Rejected Request: the request names more than {_MAX_OPT_IN_FALLBACK_MODELS} fallback models, "
            "too many to check against configurable_clientside_auth_params."
        )
    reachable: Final = _opt_in_model_groups(requested, llm_router, team_id)
    every: Final = _distinct_opt_in_groups(reachable, llm_router, team_id)
    served: Final = (
        every
        if served_models is None
        else _distinct_opt_in_groups(
            _opt_in_model_groups(
                (*_batch_members(served_models, runs_as_batch), *served_fallback_models) or ("",), llm_router, team_id
            ),
            llm_router,
            team_id,
        )
    )
    return _OptInGroups(
        every=every,
        vertex_target=tuple(
            group for group in every if _model_group_reads(_VERTEX_TARGET_READING_PROVIDERS, group, llm_router, team_id)
        ),
        aws=tuple(group for group in served if _model_group_reads_aws(group, llm_router, team_id, unresolved))
        if aws_fields_reach_provider
        else (),
        team_id=team_id,
        reachable=_reachable_with_shadow_fallbacks(reachable, llm_router, team_id),
    )


def _deployment_silent_models(litellm_params: Mapping[str, object]) -> tuple[str, ...]:
    match litellm_params:
        case {"silent_model": str(name)}:
            return (name,)
        case {"silent_model": list() | tuple()}:
            names: Final = _LIST_ENTRIES.validate_python(litellm_params["silent_model"])
            return tuple(name for name in names if isinstance(name, str))
        case _:
            return ()


def _silent_model_groups(
    model_groups: frozenset[str], llm_router: Router | None, team_id: str | None
) -> frozenset[str]:
    if llm_router is None:
        return frozenset()
    registry: Final = llm_router.registry()
    deployments: Final = chain.from_iterable(
        _model_group_deployments(group, llm_router, team_id) for group in model_groups
    )
    silent_models: Final = chain.from_iterable(
        _deployment_silent_models(deployment["litellm_params"]) for deployment in deployments
    )
    return frozenset(registry.resolve(name, kind="alias") or name for name in silent_models)


def _reachable_with_shadow_fallbacks(
    model_groups: frozenset[str], llm_router: Router | None, team_id: str | None
) -> tuple[str, ...]:
    shadows: Final = _silent_model_groups(model_groups, llm_router, team_id)
    shadow_reach: Final = (
        _opt_in_model_groups(tuple(sorted(shadows)), llm_router, team_id) if shadows else frozenset[str]()
    )
    return tuple(sorted(model_groups | shadow_reach))


_ClientSideAllowlistSetting: TypeAlias = Literal[
    "allowed_client_side_s3_buckets", "allowed_client_side_s3_endpoint_urls"
]

_PROXY_ALLOWLIST_SETTING_BY_PARAM: Final[Mapping[str, _ClientSideAllowlistSetting]] = MappingProxyType(
    {
        "s3_bucket_name": "allowed_client_side_s3_buckets",
        "s3_output_bucket_name": "allowed_client_side_s3_buckets",
        "s3_endpoint_url": "allowed_client_side_s3_endpoint_urls",
    }
)

TEAM_S3_BUCKET_ALLOWLIST_METADATA_KEY: Final = "allowed_s3_buckets"
_BUCKET_NAMES: Final = TypeAdapter(tuple[str, ...])


class _ClientSideStorageAllowlist(BaseModel):
    model_config = ConfigDict(frozen=True)

    allowed_client_side_s3_buckets: tuple[str, ...] | None = None
    allowed_client_side_s3_endpoint_urls: tuple[str, ...] | None = None

    def admits(self, setting: _ClientSideAllowlistSetting, value: object) -> bool:
        match setting:
            case "allowed_client_side_s3_buckets":
                return value in (self.allowed_client_side_s3_buckets or ())
            case "allowed_client_side_s3_endpoint_urls":
                return value in (self.allowed_client_side_s3_endpoint_urls or ())


def client_side_s3_bucket_check(general_settings: Mapping[str, object]) -> Callable[[str], bool]:
    return partial(
        _ClientSideStorageAllowlist.model_validate(general_settings).admits, "allowed_client_side_s3_buckets"
    )


class StoredCredentialNameRejected(ValueError):
    pass


def _banned_param_error(param: str) -> ValueError:
    if param == STORED_CREDENTIAL_PARAM:
        return StoredCredentialNameRejected(
            f"Rejected Request: {param} is not allowed in request body. Clientside passthrough of a stored "
            "credential requires `general_settings.allow_client_side_credentials = true` in your proxy config.yaml. "
            "This proxy-wide setting also permits other credential and endpoint overrides."
        )
    setting: Final = _PROXY_ALLOWLIST_SETTING_BY_PARAM.get(param)
    team_hint: Final = (
        f" or in the team's `metadata.{TEAM_S3_BUCKET_ALLOWLIST_METADATA_KEY}`"
        if param in REQUEST_S3_BUCKET_PARAMS
        else ""
    )
    allowlist_hint: Final = (
        ""
        if setting is None
        else f" To allow specific values only, list them in `general_settings.{setting}`{team_hint}."
    )
    return ValueError(
        f"Rejected Request: {param} is not allowed in request body. "
        "Clientside passthrough requires explicit admin opt-in via "
        "either `general_settings.allow_client_side_credentials = true` "
        "(proxy-wide) or `configurable_clientside_auth_params` on the "
        "deployment in your proxy config.yaml. "
        f"Relevant Issue: https://huntr.com/bounties/4001e1a2-7b7a-4776-a3ae-e6692ec3d997{allowlist_hint}",
    )


def _is_credential_document(api_key: object) -> bool:
    """Recognize objects, including the two JSON layers accepted by SAP service keys."""
    if isinstance(api_key, str) and not api_key.lstrip().startswith(("{", '"')):
        return False
    if not isinstance(api_key, (str, bytes, bytearray)):
        return isinstance(api_key, Mapping)
    try:
        decoded: Final = _DECODED_JSON.validate_python(json.loads(api_key))
        return isinstance(decoded, dict) or (isinstance(decoded, str) and isinstance(json.loads(decoded), dict))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return False
    except (RecursionError, ValueError):
        # Fail closed when the JSON decoder hits its nesting or integer limit.
        return True


def reject_non_admin_server_file_key(values: Mapping[str, object] | None, user_api_key_dict: UserAPIKeyAuth) -> None:
    if values is None or user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN:
        return
    embedding_config: Final = as_str_mapping(values.get("litellm_embedding_config")) or {}
    if any(credential_document_names_server_files(saved.get("api_key")) for saved in (values, embedding_config)):
        raise ProxyException(
            message=(
                "Only proxy admins can save an api_key credential document that names certificate or key files on "
                "the server. Put the PEM inline in the document's certificate and key fields instead."
            ),
            type=ProxyErrorTypes.auth_error.value,
            code=status.HTTP_403_FORBIDDEN,
            param="api_key",
        )


def reject_unopted_credential_document(api_key: object, general_settings: Mapping[str, object]) -> None:
    """A fallback may use a different provider, so a model group's permission cannot authorize a document."""
    if general_settings.get("allow_client_side_credentials") is not True and _is_credential_document(api_key):
        raise ValueError(
            "Rejected Request: api_key is not allowed in request body or forwarded x-api-key headers as a JSON object. "
            "Set `general_settings.allow_client_side_credentials: true` in config.yaml to allow credential documents. "
            "This proxy-wide setting also permits other credential and endpoint overrides."
        )


_CALLER_ENDPOINT_PARAMS: Final[tuple[str, ...]] = ("api_base", "base_url")
_CALLER_ENDPOINT_CONFIG_KEYS: Final[tuple[str, ...]] = ("litellm_embedding_config",)
_ROUTES_OWNING_BASE_URL: Final = frozenset({"/vantage/init", "/vantage/settings"})
_PIN_EXAMPLE: Final = '{"api_base": "^https://your-host\\.example/v1$"}'


def _caller_endpoint_without_own_key_error(param: str) -> ValueError:
    as_api_base: Final = "" if param == "api_base" else "send it as api_base and "
    return ValueError(
        f"Rejected Request: a request that sets {param} must also send its own api_key, so the model's own key is "
        f"never sent to an endpoint the request chose. Send api_key with {param}, or {as_api_base}ask the admin to "
        f"pin the endpoint with {_PIN_EXAMPLE} in configurable_clientside_auth_params on every model the request "
        "can reach, fallbacks included."
    )


def _sends_caller_key(params: Mapping[str, object]) -> bool:
    api_key: Final = params.get("api_key")
    match api_key:
        case str():
            return bool(api_key.strip())
        case Mapping() if api_key:
            return True
        case _:
            return False


def _admin_chose_endpoint(
    param: str, value: object, *, llm_router: Router | None, opt_in_groups: Callable[[], _OptInGroups]
) -> bool:
    if llm_router is None or not isinstance(value, str):
        return False
    groups: Final = opt_in_groups()
    return bool(groups.reachable) and all(
        _model_group_chose_endpoint(group, param, value, llm_router, groups.team_id) for group in groups.reachable
    )


def _sets_caller_endpoint(params: Mapping[str, object]) -> bool:
    return any(not is_blank_credential(params.get(param)) for param in _CALLER_ENDPOINT_PARAMS)


def _needs_inherited_judgment(target: Mapping[str, object]) -> bool:
    return not _sends_caller_key(target) and ("api_key" in target or _sets_caller_endpoint(target))


def _endpoint_pairs(params: Mapping[str, object]) -> Iterator[tuple[str, object]]:
    return ((param, params[param]) for param in _CALLER_ENDPOINT_PARAMS if not is_blank_credential(params.get(param)))


def _fallback_attempt_levels(
    root_body: Mapping[str, object], targets: tuple[Mapping[str, object], ...]
) -> Iterator[tuple[Mapping[str, object], bool]]:
    last_judged: Final = max(
        (index for index, target in enumerate(targets) if _needs_inherited_judgment(target)), default=-1
    )
    if last_judged < 0:
        return
    pairs: Final = chain.from_iterable(_endpoint_pairs(source) for source in (root_body, *targets[: last_judged + 1]))
    distinct: Final = MappingProxyType(
        {(param, value if isinstance(value, str) else repr(value)): (param, value) for param, value in pairs}
    )
    yield from ((MappingProxyType({param: value}), False) for param, value in distinct.values())


def _caller_endpoint_levels(
    request_body: Mapping[str, object], root_body: Mapping[str, object], query_only_fields: frozenset[str]
) -> Iterator[tuple[Mapping[str, object], bool]]:
    root_key: Final = "api_key" not in query_only_fields and _sends_caller_key(request_body)
    root_endpoints: Final = MappingProxyType({param: root_body.get(param) for param in _CALLER_ENDPOINT_PARAMS})
    yield root_endpoints, root_key
    nested_levels: Final = (_coerce_metadata_to_dict(request_body.get(key)) for key in _CALLER_ENDPOINT_CONFIG_KEYS)
    yield from ((level, _sends_caller_key(level)) for level in nested_levels if level is not None)
    targets: Final = tuple(
        target for target in iter_request_fallback_targets(request_body) if isinstance(target, Mapping)
    )
    yield from _fallback_attempt_levels(root_endpoints, targets)


def _unkeyed_caller_endpoints(
    request_body: Mapping[str, object],
    root_body: Mapping[str, object],
    admin_chose: Callable[[str, object], bool],
    query_only_fields: frozenset[str],
) -> Iterator[str]:
    for params, has_caller_key in _caller_endpoint_levels(request_body, root_body, query_only_fields):
        if has_caller_key:
            continue
        yield from (
            param
            for param in _CALLER_ENDPOINT_PARAMS
            if not is_blank_credential(params.get(param)) and not admin_chose(param, params[param])
        )


def _reject_caller_endpoints_without_own_key(
    request_body: Mapping[str, object],
    root_body: Mapping[str, object],
    *,
    admin_chose: Callable[[str, object], bool],
    defer_model_checks: bool,
    query_only_fields: frozenset[str],
    reaches_a_model: bool,
) -> None:
    if defer_model_checks or not reaches_a_model:
        return
    unkeyed: Final = next(_unkeyed_caller_endpoints(request_body, root_body, admin_chose, query_only_fields), None)
    if unkeyed is not None:
        raise _caller_endpoint_without_own_key_error(unkeyed)


def _check_banned_params(
    body: Mapping[str, object],
    general_settings: Mapping[str, object],
    llm_router: Router | None,
    *,
    manages_deployments: bool = False,
    mcp_server_fields_allowed: bool = False,
    route_owned_params: frozenset[str] = frozenset(),
    rejects_secret_references: bool = True,
    banned_params: tuple[str, ...] = _BANNED_REQUEST_BODY_PARAMS,
    opt_in_groups: Callable[[], _OptInGroups],
    defer_model_checks: bool = False,
    defer_s3_buckets: bool = False,
    admits_stored_credential_name: bool = False,
) -> None:
    """Raise ``ValueError`` if ``body`` carries a banned param without admin opt-in.

    Shared between the root-level check and the nested-config check so a
    new banned param only needs to be added in one place. ``defer_s3_buckets`` lets
    bucket params through for handlers that check them against the caller team's allowlist.
    """
    wif_body: Final[Mapping[str, object]] = (
        MappingProxyType({key: value for key, value in body.items() if key not in oauth_token_exchange_litellm_params})
        if mcp_server_fields_allowed
        else body
    )
    reject_server_owned_wif_params(wif_body)
    if not manages_deployments:
        reject_federated_credential_reference(body)
        if rejects_secret_references:
            _reject_secret_references(body)
    if "api_key" in body:
        reject_unopted_credential_document(body["api_key"], general_settings)
        reject_credential_document_naming_server_files(body["api_key"])
    for param in banned_params:
        if param not in body:
            continue
        if param in route_owned_params:
            continue
        if general_settings.get("allow_client_side_credentials") is True:
            # Proxy-wide opt-in: every banned param is permitted, exit
            # entirely so the rest of the loop doesn't waste work.
            return
        if param == STORED_CREDENTIAL_PARAM:
            if admits_stored_credential_name:
                continue
            raise _banned_param_error(param)
        if (
            setting := _PROXY_ALLOWLIST_SETTING_BY_PARAM.get(param)
        ) is not None and _ClientSideStorageAllowlist.model_validate(general_settings).admits(setting, body[param]):
            continue
        if defer_s3_buckets and param in REQUEST_S3_BUCKET_PARAMS:
            continue
        if defer_model_checks:
            continue
        if all(
            _allow_model_level_clientside_configurable_parameters(
                model=model_group,
                param=param,
                request_body_value=body[param],
                llm_router=llm_router,
                team_id=opt_in_groups().team_id,
            )
            is True
            for model_group in opt_in_groups().checked_for(param)
        ):
            # Per-param opt-in: only THIS param is permitted by the
            # deployment's ``configurable_clientside_auth_params``. Skip
            # to the next banned param so a body that pairs an allowed
            # ``api_base`` with an unallowed ``langfuse_host`` is still
            # rejected for the second field.
            continue
        raise _banned_param_error(param)


_FALLBACK_FIELDS: Final[tuple[str, ...]] = (
    "fallbacks",
    "context_window_fallbacks",
    "content_policy_fallbacks",
)
_USER_CONFIG_FALLBACK_FIELDS: Final[tuple[str, ...]] = (*_FALLBACK_FIELDS, "default_fallbacks")


def _iter_fallback_field_values(request_body: Mapping[str, object]) -> Iterator[object]:
    override: Final = request_body.get("router_settings_override")
    for source in (request_body, override):
        if isinstance(source, Mapping):
            for field in _FALLBACK_FIELDS:
                yield source.get(field)


def _iter_fallback_targets(value: object, depth: int) -> Iterator[str | Mapping[str, object]]:
    if depth > 2 * litellm.ROUTER_MAX_FALLBACKS:
        raise ValueError("Rejected Request: fallback nesting exceeds the allowed validation depth.")
    if not isinstance(value, list):
        return
    for item in value:
        if isinstance(item, str):
            yield item
        elif isinstance(item, Mapping):
            values = tuple(item.values())
            if not (values and all(isinstance(v, list) for v in values)):
                yield item
            if isinstance(item.get("model"), str):
                for field in _FALLBACK_FIELDS:
                    yield from _iter_fallback_targets(item.get(field), depth + 1)
            else:
                for target_list in values:
                    yield from _iter_fallback_targets(target_list, depth + 1)


def _reject_client_chosen_federation(litellm_params: Mapping[str, object], *, manages_deployments: bool) -> None:
    reject_server_owned_wif_params(litellm_params)
    if not manages_deployments:
        reject_federated_credential_reference(litellm_params)


def _iter_user_config_fallback_targets(user_config: Mapping[str, object]) -> Iterator[Mapping[str, object]]:
    for field in _USER_CONFIG_FALLBACK_FIELDS:
        for target in _iter_fallback_targets(user_config.get(field), 0):
            if isinstance(target, Mapping):
                yield target


def _iter_user_config_litellm_params(user_config: object) -> Iterator[Mapping[str, object]]:
    config: Final = _coerce_metadata_to_dict(user_config)
    if config is None:
        return
    yield from _iter_user_config_fallback_targets(config)
    if (defaults := _coerce_metadata_to_dict(config.get("default_litellm_params"))) is not None:
        yield defaults
    model_list: Final = config.get("model_list")
    if not isinstance(model_list, list):
        return
    for deployment in model_list:
        if (
            isinstance(deployment, Mapping)
            and (params := _coerce_metadata_to_dict(deployment.get("litellm_params"))) is not None
        ):
            yield params


def iter_request_fallback_targets(request_body: Mapping[str, object]) -> Iterator[str | Mapping[str, object]]:
    for value in _iter_fallback_field_values(request_body):
        yield from _iter_fallback_targets(value, 0)


def fallback_target_model_name(target: object) -> str | None:
    if isinstance(target, str):
        return target
    if isinstance(target, Mapping):
        model: Final = target.get("model")
        if isinstance(model, str):
            return model
    return None


_EVERY_FALLBACK_TYPE: Final[tuple[str, ...]] = ("general", "context_window", "content_policy")


def _direct_fallback_model_names(model: str, llm_router: Router, fallback_types: tuple[str, ...]) -> frozenset[str]:
    from litellm.proxy.auth.model_checks import get_all_fallbacks

    targets: Final = chain.from_iterable(
        get_all_fallbacks(model, llm_router, fallback_type) for fallback_type in fallback_types
    )
    return frozenset(name for target in targets if (name := fallback_target_model_name(target)))


def _fallback_hop(
    frontier_and_reached: tuple[frozenset[str], frozenset[str]], router_and_types: tuple[Router, tuple[str, ...]]
) -> tuple[frozenset[str], frozenset[str]]:
    frontier, reached = frontier_and_reached
    llm_router, fallback_types = router_and_types
    next_hop: Final = (
        frozenset(
            chain.from_iterable(_direct_fallback_model_names(model, llm_router, fallback_types) for model in frontier)
        )
        - reached
    )
    return next_hop, reached | next_hop


def router_fallback_model_names(
    model: str, llm_router: Router, fallback_types: tuple[str, ...] = ("general",)
) -> frozenset[str]:
    """The groups a failure on `model` can reach through the router's fallbacks, chained and generic (`*`) ones."""
    hops: Final = accumulate(
        repeat((llm_router, fallback_types)), _fallback_hop, initial=(frozenset({model}), frozenset({model}))
    )
    _, reached = next(hop for hop in hops if not hop[0])
    return reached - {model}


def model_name_holds_a_newline(name: object) -> bool:
    return isinstance(name, str) and "\n" in name


def request_fallback_model_names(request_body: Mapping[str, object]) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            name
            for target in iter_request_fallback_targets(request_body)
            if (name := fallback_target_model_name(target)) is not None
        )
    )


def _reject_url_valued_fallback_target(value: str) -> None:
    allowed_hosts: Final = getattr(litellm, "provider_url_destination_allowed_hosts", []) or []
    for candidate in provider_url_destination_candidates(value):
        if not candidate.lower().startswith(("http://", "https://")):
            continue
        if is_url_destination_allowed_by_host(candidate, allowed_hosts):
            continue
        raise ValueError(
            f"Rejected Request: URL-valued fallback destination '{value}' is not allowed. "
            "Configure custom endpoints with api_base instead, or add the destination host to "
            "`provider_url_destination_allowed_hosts` in litellm_settings."
        )


_OWN_GIGACHAT_CREDENTIALS: Final[tuple[str, ...]] = ("api_key", "gigachat_access_token")


def _sends_own_gigachat_credential(params: Mapping[str, object]) -> bool:
    return any(is_credential_string(params.get(key)) for key in _OWN_GIGACHAT_CREDENTIALS)


def _sets_unusable_gigachat_credential(params: Mapping[str, object]) -> bool:
    return any(key in params and not is_credential_string(params.get(key)) for key in _OWN_GIGACHAT_CREDENTIALS)


_GigachatLevel: TypeAlias = tuple[Mapping[str, object], tuple[Mapping[str, object], ...]]


def _with_nested_gigachat_levels(
    level: Mapping[str, object], inherited: tuple[Mapping[str, object], ...]
) -> Iterator[_GigachatLevel]:
    sources: Final = (level, *inherited)
    yield level, sources
    yield from ((nested, (nested, *sources)) for nested in _nested_configs(level))


def _user_config_gigachat_levels(request_body: Mapping[str, object]) -> Iterator[_GigachatLevel]:
    user_config: Final = _coerce_metadata_to_dict(request_body.get("user_config"))
    if user_config is None:
        return
    defaults: Final = _coerce_metadata_to_dict(user_config.get("default_litellm_params"))
    if defaults is not None:
        yield from _with_nested_gigachat_levels(defaults, ())
    inherited: Final = () if defaults is None else (defaults,)
    for target in _iter_user_config_fallback_targets(user_config):
        yield from _with_nested_gigachat_levels(target, inherited)
    entries: Final = _mappings_in(user_config.get("model_list"))
    deployments: Final = (_coerce_metadata_to_dict(entry.get("litellm_params")) for entry in entries)
    for params in (deployment for deployment in deployments if deployment is not None):
        yield from _with_nested_gigachat_levels(params, inherited)


def _gigachat_levels(request_body: Mapping[str, object]) -> Iterator[_GigachatLevel]:
    yield from _with_nested_gigachat_levels(request_body, ())
    fallback_targets: Final = iter_request_fallback_targets(request_body)
    for target in (target for target in fallback_targets if isinstance(target, Mapping)):
        yield from _with_nested_gigachat_levels(target, ())
    yield from _user_config_gigachat_levels(request_body)


def _sets_gigachat_auth_url(params: Mapping[str, object]) -> bool:
    return not is_blank_credential(params.get("gigachat_auth_url"))


def _leaves_gigachat_auth_url_without_own_credential(level: _GigachatLevel) -> bool:
    params, sources = level
    return _sets_gigachat_auth_url(params) and not any(map(_sends_own_gigachat_credential, sources))


def _reject_gigachat_auth_url_without_own_credential(request_body: Mapping[str, object]) -> None:
    levels: Final = tuple(_gigachat_levels(request_body))
    if not any(_sets_gigachat_auth_url(params) for params, _ in levels):
        return
    if any(_sets_unusable_gigachat_credential(params) for params, _ in levels) or any(
        map(_leaves_gigachat_auth_url_without_own_credential, levels)
    ):
        raise ValueError(
            "Rejected Request: a request that sets gigachat_auth_url must also send its own api_key or "
            "gigachat_access_token, and every api_key or gigachat_access_token it sets must be a non-empty string, "
            "so the model's own GigaChat credentials are never sent to a token URL the request chose."
        )


def is_request_body_safe(
    request_body: Mapping[str, object],
    general_settings: Mapping[str, object],
    llm_router: Router | None,
    model: str,
    *,
    route: str | None = None,
    team_id: str | None = None,
    defer_model_checks: bool = False,
    defer_s3_buckets: bool = False,
    served_models: tuple[str, ...] | None = None,
    served_fallback_models: tuple[str, ...] = (),
    unresolved: UnresolvedModel = "reads",
    aws_fields_reach_provider: bool = True,
    body_skips_batch: bool = False,
    url_model: str | None = None,
    admits_stored_credential_name: bool = False,
    query_only_fields: frozenset[str] = frozenset(),
    forwards_body_verbatim: bool = False,
) -> bool:
    """
    Check if the request body is safe.

    A malicious user can set the ﻿api_base to their own domain and invoke POST /chat/completions to intercept and steal the OpenAI API key.
    Relevant issue: https://huntr.com/bounties/4001e1a2-7b7a-4776-a3ae-e6692ec3d997

    The blocklist is enforced unconditionally. Legitimate clientside
    credential / endpoint passthrough goes through one of the two
    explicit admin opt-ins (``general_settings.allow_client_side_credentials``
    proxy-wide or ``configurable_clientside_auth_params`` per deployment).
    Historically there was a third, *implicit*, *caller-controlled* path:
    ``check_complete_credentials`` returned True when the caller supplied
    any non-empty ``api_key``, which made the entire blocklist a no-op.
    That bypass turned every missing entry on the blocklist into an
    exploitable SSRF / credential-exfil hole — see GHSA-jh89-88fc-qrfp,
    GHSA-3frq-6r6h-7j64, and the chain of veria-admin findings (Dv_m860l,
    b_yRJeQ5, stN90yjP, LBlyOAc8, U2TD78kg). Removed: the blocklist now
    has a single, predictable failure mode for missing entries (a 400),
    not a credential leak.

    Iterative single-level descent into ``_NESTED_CONFIG_KEYS`` (rather
    than recursion) covers nested-config attacks like Milvus's
    ``litellm_embedding_config.api_base`` (VERIA-6) without exposing a
    recursion-depth DoS surface.
    """
    if "model_list" in request_body:
        raise ValueError("Rejected Request: model_list is not allowed in the request body.")
    manages_deployments: Final = route_manages_deployments(route)
    root_body: Final = _without_route_named_vertex_target(request_body, route)
    route_model: Final = url_model or (_model_from_route_path(route) if route is not None else None)
    route_models: Final = (route_model,) if route_model else ()
    opt_in_groups: Final = cache(
        lambda: _resolve_opt_in_groups(
            (model or route_model or "", *route_models),
            request_fallback_model_names(root_body),
            llm_router,
            team_id,
            served_models=None if served_models is None else (*served_models, *(() if url_model else route_models)),
            served_fallback_models=served_fallback_models,
            unresolved=unresolved,
            aws_fields_reach_provider=aws_fields_reach_provider,
            runs_as_batch=runs_as_comma_batch(route, body_skips_batch),
        )
    )
    _check_banned_params(
        root_body,
        general_settings,
        llm_router,
        manages_deployments=manages_deployments,
        mcp_server_fields_allowed=route_manages_mcp_servers(route),
        route_owned_params=_params_owned_by_route(route),
        opt_in_groups=opt_in_groups,
        defer_model_checks=defer_model_checks,
        defer_s3_buckets=defer_s3_buckets,
        admits_stored_credential_name=admits_stored_credential_name,
    )
    for nested_key in _NESTED_CONFIG_KEYS:
        nested = _coerce_metadata_to_dict(request_body.get(nested_key))
        if nested is not None:
            _check_banned_params(
                nested,
                general_settings,
                llm_router,
                manages_deployments=manages_deployments,
                banned_params=_BANNED_EXTRA_BODY_PARAMS if nested_key == "extra_body" else _BANNED_REQUEST_BODY_PARAMS,
                opt_in_groups=opt_in_groups,
                defer_model_checks=defer_model_checks,
                defer_s3_buckets=defer_s3_buckets,
                admits_stored_credential_name=admits_stored_credential_name,
            )
    for metadata_key in _NESTED_METADATA_KEYS:
        metadata = _coerce_metadata_to_dict(request_body.get(metadata_key))
        if metadata is not None:
            _check_banned_params(
                metadata,
                general_settings,
                llm_router,
                manages_deployments=manages_deployments,
                banned_params=_BANNED_METADATA_PARAMS,
                rejects_secret_references=False,
                opt_in_groups=opt_in_groups,
                defer_model_checks=defer_model_checks,
                defer_s3_buckets=defer_s3_buckets,
            )
        if any(key.startswith(f"{metadata_key}[") for key in request_body):
            _check_banned_params(
                extract_nested_form_metadata(form_data=request_body, prefix=f"{metadata_key}["),
                general_settings,
                llm_router,
                manages_deployments=manages_deployments,
                banned_params=_BANNED_METADATA_PARAMS,
                rejects_secret_references=False,
                opt_in_groups=opt_in_groups,
                defer_model_checks=defer_model_checks,
                defer_s3_buckets=defer_s3_buckets,
            )
    for target in iter_request_fallback_targets(request_body):
        if isinstance(target, dict):
            _check_banned_params(
                target,
                general_settings,
                llm_router,
                manages_deployments=manages_deployments,
                opt_in_groups=opt_in_groups,
                defer_model_checks=defer_model_checks,
                defer_s3_buckets=defer_s3_buckets,
                admits_stored_credential_name=admits_stored_credential_name,
            )
            _check_banned_params(
                _fallbacks_only(_coerce_metadata_to_dict(target.get("extra_body")) or {}),
                general_settings,
                llm_router,
                manages_deployments=manages_deployments,
                banned_params=("fallbacks",),
                opt_in_groups=opt_in_groups,
                defer_model_checks=defer_model_checks,
                defer_s3_buckets=defer_s3_buckets,
            )
            target_model = target.get("model")
            if isinstance(target_model, str):
                _reject_url_valued_fallback_target(target_model)
        elif isinstance(target, str):
            _reject_url_valued_fallback_target(target)
    for user_config_params in _iter_user_config_litellm_params(request_body.get("user_config")):
        _reject_client_chosen_federation(user_config_params, manages_deployments=manages_deployments)
    _reject_user_config_credential_names(
        {} if admits_stored_credential_name else request_body,
        general_settings,
        llm_router,
        manages_deployments=manages_deployments,
        opt_in_groups=opt_in_groups,
        defer_model_checks=defer_model_checks,
    )
    _reject_user_config_redis(request_body.get("user_config"))
    litellm_params: Final = _coerce_metadata_to_dict(request_body.get("litellm_params"))
    if litellm_params is not None:
        _reject_request_credential_params(litellm_params, manages_deployments=manages_deployments)
        litellm_params_metadata: Final = _coerce_metadata_to_dict(litellm_params.get("metadata"))
        if litellm_params_metadata is not None:
            _check_banned_params(
                litellm_params_metadata,
                general_settings,
                llm_router,
                manages_deployments=manages_deployments,
                banned_params=_BANNED_METADATA_PARAMS,
                rejects_secret_references=False,
                opt_in_groups=opt_in_groups,
                defer_model_checks=defer_model_checks,
                defer_s3_buckets=defer_s3_buckets,
            )
    for user_config_params in _user_config_litellm_params(request_body):
        reject_api_key_secret_reference(user_config_params)
        reject_credential_document_naming_server_files(user_config_params.get("api_key"))
        _reject_user_config_secret_references(user_config_params)
    _reject_caller_endpoints_without_own_key(
        request_body,
        root_body,
        admin_chose=partial(_admin_chose_endpoint, llm_router=llm_router, opt_in_groups=opt_in_groups),
        defer_model_checks=defer_model_checks,
        query_only_fields=query_only_fields,
        reaches_a_model=not forwards_body_verbatim and route not in _ROUTES_OWNING_BASE_URL,
    )
    _reject_gigachat_auth_url_without_own_credential(request_body)
    return True


def _reject_user_config_credential_names(
    request_body: Mapping[str, object],
    general_settings: Mapping[str, object],
    llm_router: Router | None,
    *,
    manages_deployments: bool,
    opt_in_groups: Callable[[], _OptInGroups],
    defer_model_checks: bool,
) -> None:
    for user_config_params in _mappings_within(_coerce_metadata_to_dict(request_body.get("user_config")), 0):
        _check_banned_params(
            _stored_credential_name_only(user_config_params),
            general_settings,
            llm_router,
            manages_deployments=manages_deployments,
            banned_params=(STORED_CREDENTIAL_PARAM,),
            opt_in_groups=opt_in_groups,
            defer_model_checks=defer_model_checks,
        )


def _mappings_within(value: object, depth: int) -> Iterator[Mapping[str, object]]:
    if depth > DEFAULT_MAX_RECURSE_DEPTH:
        raise ValueError("Rejected Request: user_config nesting exceeds the allowed validation depth.")
    if isinstance(value, dict):
        mapping: Final = _REQUEST_BODY.validate_python(value)
        yield mapping
        for nested in mapping.values():
            yield from _mappings_within(nested, depth + 1)
    elif isinstance(value, list):
        for item in _LIST_ENTRIES.validate_python(value):
            yield from _mappings_within(item, depth + 1)


def _fallbacks_only(extra_body: Mapping[str, object]) -> Mapping[str, object]:
    return MappingProxyType({key: value for key, value in extra_body.items() if key == "fallbacks"})


_USER_CONFIG_REDIS_SETTINGS: Final = ("redis_url", "redis_host", "redis_port", "redis_password", "redis_db")


def _reject_user_config_redis(user_config: object) -> None:
    """The router a request's ``user_config`` builds fills any Redis setting it leaves out from the proxy's own
    ``REDIS_*`` environment, so a Redis the request names would receive the proxy's Redis credentials."""
    config: Final = _coerce_metadata_to_dict(user_config) or {}
    named: Final = next((setting for setting in _USER_CONFIG_REDIS_SETTINGS if config.get(setting) is not None), None)
    if named is not None:
        raise ValueError(
            f"Rejected Request: user_config.{named} is not allowed in the request body, since the proxy connects "
            "only to a Redis its admin configures."
        )


def _stored_credential_name_only(params: Mapping[str, object]) -> Mapping[str, object]:
    return MappingProxyType({key: value for key, value in params.items() if key == STORED_CREDENTIAL_PARAM})


def _without_stored_credential_name(params: Mapping[str, object]) -> Mapping[str, object]:
    return {key: value for key, value in params.items() if key != STORED_CREDENTIAL_PARAM}


def without_stored_credential_names(params: Mapping[str, object]) -> Mapping[str, object]:
    return MappingProxyType(
        {
            key: _without_stored_credential_name(nested)
            if key in _NESTED_CONFIG_KEYS and (nested := _coerce_metadata_to_dict(value)) is not None
            else value
            for key, value in params.items()
            if key != STORED_CREDENTIAL_PARAM
        }
    )


def names_a_stored_credential(params: Mapping[str, object]) -> bool:
    return any(
        not _names_no_credential(place.get(STORED_CREDENTIAL_PARAM)) for place in (params, *_nested_configs(params))
    )


def _names_no_credential(credential_name: object) -> bool:
    return credential_name is None or (isinstance(credential_name, str) and not credential_name.strip())


def _reject_user_config_secret_references(litellm_params: Mapping[str, object]) -> None:
    for params in (litellm_params, *_nested_configs(litellm_params), *_data_source_parameters(litellm_params)):
        _reject_secret_reference_in(params)


def _data_source_parameters(litellm_params: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    return tuple(
        parameters
        for source in _mappings_in(litellm_params.get("dataSources"))
        if (parameters := _coerce_metadata_to_dict(source.get("parameters"))) is not None
    )


def _reject_request_credential_params(litellm_params: Mapping[str, object], *, manages_deployments: bool) -> None:
    if manages_deployments:
        reject_server_owned_wif_fields(
            MappingProxyType({key: value for key, value in litellm_params.items() if key != "chatgpt_auth_file"})
        )
    else:
        reject_server_owned_wif_params(litellm_params)
        reject_federated_credential_reference(litellm_params)
    for nested_params in _nested_configs(litellm_params):
        reject_api_key_secret_reference(nested_params)


def _user_config_litellm_params(request_body: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    user_config: Final = _coerce_metadata_to_dict(request_body.get("user_config"))
    if user_config is None:
        return ()
    entries: Final = _mappings_in(user_config.get("model_list")) + _mappings_in(user_config.get("search_tools"))
    nested: Final = tuple(
        litellm_params
        for entry in entries
        if (litellm_params := _coerce_metadata_to_dict(entry.get("litellm_params"))) is not None
    )
    defaults: Final = _coerce_metadata_to_dict(user_config.get("default_litellm_params"))
    fallback_targets: Final = tuple(_iter_user_config_fallback_targets(user_config))
    return (*nested, *fallback_targets) if defaults is None else (*nested, *fallback_targets, defaults)


def _nested_configs(params: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    return tuple(
        nested for key in _NESTED_CONFIG_KEYS if (nested := _coerce_metadata_to_dict(params.get(key))) is not None
    )


def _mappings_in(value: object) -> tuple[Mapping[str, object], ...]:
    entries: Final = _LIST_ENTRIES.validate_python(value) if isinstance(value, list) else ()
    return tuple(mapping for entry in entries if (mapping := _coerce_metadata_to_dict(entry)) is not None)


def carries_aws_credential_or_region(request_body: Mapping[str, object]) -> bool:
    fallback_targets: Final = tuple(
        target for target in iter_request_fallback_targets(request_body) if isinstance(target, Mapping)
    )
    bodies: Final = (request_body, *_nested_configs(request_body), *fallback_targets)
    return any(not _AWS_CREDENTIAL_AND_REGION_FIELDS.isdisjoint(body) for body in bodies)


def _iter_carried_aws_fields(request_body: Mapping[str, object]) -> Iterator[tuple[str, object]]:
    for body in (request_body, *_nested_configs(request_body)):
        for param in AWS_CREDENTIAL_AND_REGION_PARAMS:
            if param in body:
                yield param, body[param]


def carried_aws_fields(request_body: Mapping[str, object]) -> tuple[tuple[str, object], ...]:
    return tuple(_iter_carried_aws_fields(request_body))


def unopted_aws_field_error(
    fields: tuple[tuple[str, object], ...],
    served_model: str,
    general_settings: Mapping[str, object],
    llm_router: Router | None,
    team_id: str | None,
    *,
    runs_as_batch: bool,
) -> ValueError | None:
    if not fields or general_settings.get("allow_client_side_credentials") is True:
        return None
    aws_groups: Final = _resolve_opt_in_groups(
        (served_model,), (), llm_router, team_id, runs_as_batch=runs_as_batch
    ).aws
    unopted: Final = next(
        (
            param
            for param, value in fields
            if not all(
                _allow_model_level_clientside_configurable_parameters(group, param, value, llm_router, team_id)
                for group in aws_groups
            )
        ),
        None,
    )
    return _banned_param_error(unopted) if unopted is not None else None


_ClientsideAuthParams: TypeAlias = list[str | ConfigurableClientsideParamsCustomAuth] | None
_CLIENTSIDE_AUTH_PARAMS: Final[TypeAdapter[_ClientsideAuthParams]] = TypeAdapter(_ClientsideAuthParams)


def _deployment_opt_ins(deployment_params: Mapping[str, object]) -> _ClientsideAuthParams:
    try:
        return _CLIENTSIDE_AUTH_PARAMS.validate_python(deployment_params.get("configurable_clientside_auth_params"))
    except ValidationError:
        return None


def _unopted_aws_fields(body: Mapping[str, object], opt_ins: CONFIGURABLE_CLIENTSIDE_AUTH_PARAMS) -> frozenset[str]:
    return frozenset(
        param
        for param in AWS_CREDENTIAL_AND_REGION_PARAMS
        if param in body and not _is_param_allowed(param, body[param], opt_ins)
    )


def _iter_aws_field_paths(request_body: Mapping[str, object]) -> Iterator[str]:
    yield from (param for param in AWS_CREDENTIAL_AND_REGION_PARAMS if param in request_body)
    for key in _NESTED_CONFIG_KEYS:
        nested = _coerce_metadata_to_dict(request_body.get(key))
        if nested is not None:
            yield from (f"{key}.{param}" for param in AWS_CREDENTIAL_AND_REGION_PARAMS if param in nested)


def caller_aws_field_paths(request_body: Mapping[str, object]) -> tuple[str, ...]:
    return tuple(_iter_aws_field_paths(request_body))


def _caller_sent(path: str, caller_paths: frozenset[str] | None) -> bool:
    return caller_paths is None or path in caller_paths


def _nested_without_unopted_aws_fields(
    key: str, value: object, opt_ins: CONFIGURABLE_CLIENTSIDE_AUTH_PARAMS, caller_paths: frozenset[str] | None
) -> Mapping[str, object] | None:
    body: Final = _coerce_metadata_to_dict(value)
    unopted: Final = (
        frozenset(param for param in _unopted_aws_fields(body, opt_ins) if _caller_sent(f"{key}.{param}", caller_paths))
        if body is not None
        else frozenset[str]()
    )
    if body is None or not unopted:
        return None
    return MappingProxyType({name: item for name, item in body.items() if name not in unopted})


def without_unopted_aws_fields(
    request: Mapping[str, object],
    deployment_params: Mapping[str, object],
    general_settings: Mapping[str, object],
    caller_paths: frozenset[str] | None,
) -> Mapping[str, object]:
    provider: Final = _deployment_provider(deployment_params)
    if general_settings.get("allow_client_side_credentials") is True or (
        provider is not None and provider not in _AWS_CREDENTIAL_READING_OR_FORWARDING_PROVIDERS
    ):
        return request
    declared: Final = _deployment_opt_ins(deployment_params)
    opt_ins: Final = (
        [*(declared or ()), "aws_region_name"] if _leaves_aws_region_to_caller(deployment_params) else declared
    )
    unopted: Final = frozenset(
        param for param in _unopted_aws_fields(request, opt_ins) if _caller_sent(param, caller_paths)
    )
    nested: Final = {
        key: stripped
        for key in _NESTED_CONFIG_KEYS
        if (stripped := _nested_without_unopted_aws_fields(key, request.get(key), opt_ins, caller_paths)) is not None
    }
    if not unopted and not nested:
        return request
    return MappingProxyType(
        {
            **{key: value for key, value in request.items() if key not in unopted},
            **{k: dict(v) for k, v in nested.items()},
        }
    )


def deployment_reads_aws_fields(deployment: Deployment | None) -> bool:
    if deployment is None:
        return True
    provider: Final = _deployment_provider(
        {"custom_llm_provider": deployment.litellm_params.custom_llm_provider, "model": deployment.litellm_params.model}
    )
    return provider is None or provider in _AWS_CREDENTIAL_READING_OR_FORWARDING_PROVIDERS


def carries_client_side_overrides(request_body: object, *, serving_deployment: Deployment | None) -> bool:
    if not isinstance(request_body, dict):
        return False
    try:
        return not is_request_body_safe(
            request_body=without_stored_credential_names(_REQUEST_BODY.validate_python(request_body)),
            general_settings={},
            llm_router=None,
            model="",
            aws_fields_reach_provider=deployment_reads_aws_fields(serving_deployment),
        )
    except ValueError:
        return True


def _coerce_metadata_to_dict(value: object) -> dict[str, object] | None:
    """Return ``value`` as a dict, parsing it from JSON if delivered as a string.

    Multipart/form-data and ``extra_body`` callers send ``litellm_metadata``
    as a JSON-encoded string; the proxy parses it into a dict later in
    ``add_litellm_data_to_request``, but the auth-time bouncer runs first
    and would otherwise miss the banned-param check on a still-stringified
    metadata blob.
    """
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        from litellm.litellm_core_utils.safe_json_loads import safe_json_loads

        parsed: Final = _DECODED_JSON.validate_python(safe_json_loads(value))
        if isinstance(parsed, dict):
            return parsed
    return None


def _team_s3_buckets(team_metadata: Mapping[str, object] | None) -> tuple[str, ...]:
    if team_metadata is None:
        return ()
    try:
        return _BUCKET_NAMES.validate_python(team_metadata.get(TEAM_S3_BUCKET_ALLOWLIST_METADATA_KEY) or ())
    except ValidationError:
        return ()


_TEAM_S3_BUCKET_ROUTE_TEMPLATES: Final = frozenset(
    {"/v1/files", "/files", "/{provider}/v1/files", "/v1/batches", "/batches", "/{provider}/v1/batches"}
)


def checks_team_s3_buckets_in_handler(request: Request) -> bool:
    """File upload and batch create check request buckets against the caller team's allowlist themselves."""
    return get_request_route_template(request) in _TEAM_S3_BUCKET_ROUTE_TEMPLATES and request.method == "POST"


def enforce_team_s3_bucket_allowlist(
    request_body: Mapping[str, object],
    general_settings: Mapping[str, object],
    llm_router: Router | None,
    team_metadata: Mapping[str, object] | None,
    *,
    team_id: str | None = None,
    admits_stored_credential_name: bool = False,
) -> None:
    """Re-run the request body check that auth relaxed for bucket params, now admitting the caller team's buckets."""
    proxy_buckets: Final = _ClientSideStorageAllowlist.model_validate(general_settings).allowed_client_side_s3_buckets
    model: Final = request_body.get("model")
    try:
        is_request_body_safe(
            request_body=dict(request_body),
            general_settings={
                **general_settings,
                "allowed_client_side_s3_buckets": (*(proxy_buckets or ()), *_team_s3_buckets(team_metadata)),
            },
            llm_router=llm_router,
            model=model if isinstance(model, str) else "",
            team_id=team_id,
            admits_stored_credential_name=admits_stored_credential_name,
        )
    except ValueError as rejection:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=f"Authentication Error, {rejection}")


def _query_keys(request: Request) -> frozenset[str]:
    try:
        return frozenset(request.query_params)
    except KeyError:
        return frozenset()


def query_only_fields(request: Request) -> frozenset[str]:
    body: Final[Mapping[str, object] | None] = safe_get_request_parsed_body(request)
    return frozenset(key for key in _query_keys(request) if body is None or key not in body)


def request_fields_for_body_check(request: Request, request_data: Mapping[str, object]) -> Mapping[str, object]:
    """A user-defined pass-through forwards its query string verbatim to the admin-set target, so query-only
    fields there are not client-side overrides. Without the parsed-body cache, provenance is unknown."""
    if not request_dispatched_to_pass_through_endpoint(request):
        return request_data
    body: Final[Mapping[str, object] | None] = safe_get_request_parsed_body(request)
    if body is None:
        return request_data
    return MappingProxyType(
        {key: value for key, value in request_data.items() if key in body or key not in request.query_params}
    )


async def pre_db_read_auth_checks(
    request: Request,
    request_data: dict,
    route: str,
    *,
    defer_team_checks: bool = False,
):
    """
    1. Checks if request size is under max_request_size_mb (if set)
    2. Check if request body is safe (example user has not set api_base in request body)
    3. Check if IP address is allowed (if set)
    4. Check if request route is an allowed route on the proxy (if set)

    Returns:
    - True

    Raises:
    - HTTPException if request fails initial auth checks
    """
    from litellm.proxy.proxy_server import general_settings, llm_router

    # Check 1. request size
    await check_if_request_size_is_safe(request=request)

    # Check 2. Request body is safe
    defer_model_checks: Final = (
        defer_team_checks and llm_router is not None and bool(llm_router.registry().index("team_model"))
    )
    request.state.deferred_model_body_check = defer_model_checks  # rebind-ok: hand state to auth
    request.state.stored_credential_name_rejection = None  # rebind-ok: hand state to auth
    check_body: Final = partial(
        is_request_body_safe,
        request_body=request_fields_for_body_check(request, request_data),
        general_settings=general_settings,
        llm_router=llm_router,
        model=request_data.get("model") or _model_from_route_path(route) or "",
        route=route,
        defer_model_checks=defer_model_checks,
        defer_s3_buckets=checks_team_s3_buckets_in_handler(request),
        unresolved="deferred" if defer_team_checks else "reads",
        body_skips_batch=parsed_body_skips_comma_batch(request),
        url_model=handler_url_model(request),
        query_only_fields=query_only_fields(request),
        forwards_body_verbatim=request_dispatched_to_url_pass_through_endpoint(request),
    )
    try:
        check_body()
    except StoredCredentialNameRejected as rejection:
        if not defer_team_checks:
            raise
        # Only a proxy admin may name a stored credential, and the caller's role is known after the key lookup.
        request.state.stored_credential_name_rejection = str(rejection)  # rebind-ok: hand state to auth
        check_body(admits_stored_credential_name=True)

    # Check 3. Check if IP address is allowed
    is_valid_ip, passed_in_ip = _check_valid_ip(
        allowed_ips=general_settings.get("allowed_ips", None),
        use_x_forwarded_for=general_settings.get("use_x_forwarded_for", False),
        request=request,
    )

    if not is_valid_ip:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Access forbidden: IP address {passed_in_ip} not allowed.",
        )

    require_proxy_allowed_route(route)


def require_proxy_allowed_route(route: str) -> None:
    if not RouteChecks.is_allowed_on_proxy(route):
        from litellm.proxy.proxy_server import general_settings

        verbose_proxy_logger.error("Route %s not in allowed_routes=%s", route, general_settings["allowed_routes"])
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Access forbidden: Route {route} not allowed",
        )


def _bytearray_to_none(entry: object) -> object:
    return None if isinstance(entry, bytearray) else entry


_PUBLIC_ROUTES: Final = TypeAdapter(tuple[Annotated[str, BeforeValidator(_bytearray_to_none)], ...])


@cache
def _warn_public_routes_ignored(configured: str) -> None:
    verbose_proxy_logger.warning(
        "general_settings.public_routes must be a list of route strings, so %s makes no route public",
        configured,
    )


def _is_route_collection(configured: object) -> bool:
    return isinstance(configured, (Sequence, set, frozenset)) and not isinstance(configured, (str, bytes, bytearray))


def _public_route_list(configured: object) -> tuple[str, ...] | None:
    if not _is_route_collection(configured):
        return None
    try:
        return _PUBLIC_ROUTES.validate_python(configured)
    except ValidationError:
        return None


def _configured_public_routes(configured: object) -> tuple[str, ...]:
    if not configured:
        return ()
    routes: Final = _public_route_list(configured)
    if routes is None:
        _warn_public_routes_ignored(repr(configured))
        return ()
    return routes


def route_in_additonal_public_routes(current_route: str):
    """
    Helper to check if the user defined public_routes on config.yaml

    Parameters:
    - current_route: str - the route the user is trying to call

    Returns:
    - bool - True if the route is defined in public_routes
    - bool - False if the route is not defined in public_routes

    Supports wildcard patterns (e.g., "/api/*" matches "/api/users", "/api/users/123")

    In order to use this the litellm config.yaml should have the following in general_settings:

    ```yaml
    general_settings:
        master_key: os.environ/LITELLM_MASTER_KEY
        public_routes: ["LiteLLMRoutes.public_routes", "/spend/calculate", "/api/*"]
    ```
    """
    from litellm.proxy.proxy_server import general_settings, premium_user

    try:
        if premium_user is not True:
            return False
        if general_settings is None:
            return False

        routes_defined: Final = RouteChecks.grants_reaching_route(
            current_route, _configured_public_routes(general_settings.get("public_routes"))
        )

        # Check exact match first
        if current_route in routes_defined:
            return True

        # Check wildcard patterns
        for route_pattern in routes_defined:
            if RouteChecks.route_matches_wildcard_pattern(route=current_route, pattern=route_pattern):
                return True

        return False
    except Exception as e:
        verbose_proxy_logger.error("route_in_additonal_public_routes: %s", e)
        return False


def route_without_root_path(path: str, root_path: str) -> str:
    # Starlette's get_route_path: auth must see the route the request is dispatched to, so root_path
    # comes off only as written and on a whole segment.
    if root_path and (path == root_path or path.startswith(root_path + "/")):
        return path[len(root_path) :] or "/"
    return path


def get_request_route(request: Request) -> str:
    """
    Resolve the request route from the ASGI scope, with ``root_path`` stripped.

    Prefer this over ``request.url.path`` for any auth, ACL, routing, or
    audit-log decision: Starlette reconstructs ``url.path`` by interpolating
    the Host header into a URL string and re-parsing with ``urlsplit``, so a
    malformed Host (e.g. ``localhost/?x=1``) collapses ``url.path`` to ``"/"``
    while FastAPI continues to dispatch on ``scope["path"]``. ``scope["path"]``
    is uvicorn's parse of the HTTP request line and matches the actual
    handler, so it's the authoritative route.

    Also normalizes sub-path deployments by stripping ``scope["root_path"]``
    e.g. ``/genai/chat/completions`` -> ``/chat/completions``.
    """
    try:
        scope: Final = request.scope
        if not isinstance(scope, dict):
            return str(request.url.path)
        scope_fields: Final[Mapping[str, object]] = MappingProxyType(scope)
        raw_path: Final = scope_fields.get("path")
        if not isinstance(raw_path, str):
            return str(request.url.path)
        return route_without_root_path(
            raw_path,
            str(scope_fields.get("app_root_path", scope_fields.get("root_path", ""))),
        )
    except Exception as e:
        verbose_proxy_logger.debug(
            "error on get_request_route: %s, defaulting to request.url.path=%s", e, request.url.path
        )
        return str(request.url.path)


def get_request_route_template(request: Request) -> str | None:
    """
    Return the low-cardinality route template, e.g.
    ``/v1/threads/{thread_id}/runs`` (vs. the literal path from
    ``get_request_route``). FastAPI sets ``scope["route"]`` before endpoint
    dependencies run. Returns None if unavailable (unmatched path, Mount).
    """
    try:
        scope: Final = request.scope
        if not isinstance(scope, dict):
            return None
        route: Final = scope.get("route")
        template: Final = getattr(route, "path", None)
        return template if isinstance(template, str) and template else None
    except Exception as e:
        verbose_proxy_logger.debug("error on get_request_route_template: %s", e)
        return None


@lru_cache(maxsize=256)
def normalize_request_route(route: str) -> str:
    """
    Normalize request routes by replacing dynamic path parameters with placeholders.

    This prevents high cardinality in Prometheus metrics by collapsing routes like:
    - /v1/responses/1234567890 -> /v1/responses/{response_id}
    - /v1/threads/thread_123 -> /v1/threads/{thread_id}

    Args:
        route: The request route path

    Returns:
        Normalized route with dynamic parameters replaced by placeholders

    Examples:
        >>> normalize_request_route("/v1/responses/abc123")
        '/v1/responses/{response_id}'
        >>> normalize_request_route("/v1/responses/abc123/cancel")
        '/v1/responses/{response_id}/cancel'
        >>> normalize_request_route("/chat/completions")
        '/chat/completions'
    """
    if GEMINI_V1_ACTION_ROUTE.match(route):
        return route

    # Define patterns for routes with dynamic IDs
    # Format: (regex_pattern, replacement_template)
    patterns: Final = [
        # Responses API - must come before generic patterns
        (r"^(/(?:openai/)?v1/responses)/([^/]+)(/input_items)$", r"\1/{response_id}\3"),
        (r"^(/(?:openai/)?v1/responses)/([^/]+)(/cancel)$", r"\1/{response_id}\3"),
        (r"^(/(?:openai/)?v1/responses)/([^/]+)$", r"\1/{response_id}"),
        (r"^(/responses)/([^/]+)(/input_items)$", r"\1/{response_id}\3"),
        (r"^(/responses)/([^/]+)(/cancel)$", r"\1/{response_id}\3"),
        (r"^(/responses)/([^/]+)$", r"\1/{response_id}"),
        # Threads API
        (
            r"^(/(?:openai/)?v1/threads)/([^/]+)(/runs)/([^/]+)(/steps)/([^/]+)$",
            r"\1/{thread_id}\3/{run_id}\5/{step_id}",
        ),
        (
            r"^(/(?:openai/)?v1/threads)/([^/]+)(/runs)/([^/]+)(/steps)$",
            r"\1/{thread_id}\3/{run_id}\5",
        ),
        (
            r"^(/(?:openai/)?v1/threads)/([^/]+)(/runs)/([^/]+)(/cancel)$",
            r"\1/{thread_id}\3/{run_id}\5",
        ),
        (
            r"^(/(?:openai/)?v1/threads)/([^/]+)(/runs)/([^/]+)(/submit_tool_outputs)$",
            r"\1/{thread_id}\3/{run_id}\5",
        ),
        (
            r"^(/(?:openai/)?v1/threads)/([^/]+)(/runs)/([^/]+)$",
            r"\1/{thread_id}\3/{run_id}",
        ),
        (r"^(/(?:openai/)?v1/threads)/([^/]+)(/runs)$", r"\1/{thread_id}\3"),
        (
            r"^(/(?:openai/)?v1/threads)/([^/]+)(/messages)/([^/]+)$",
            r"\1/{thread_id}\3/{message_id}",
        ),
        (r"^(/(?:openai/)?v1/threads)/([^/]+)(/messages)$", r"\1/{thread_id}\3"),
        (r"^(/(?:openai/)?v1/threads)/([^/]+)$", r"\1/{thread_id}"),
        # Vector Stores API
        (
            r"^(/(?:openai/)?v1/vector_stores)/([^/]+)(/files)/([^/]+)$",
            r"\1/{vector_store_id}\3/{file_id}",
        ),
        (
            r"^(/(?:openai/)?v1/vector_stores)/([^/]+)(/files)$",
            r"\1/{vector_store_id}\3",
        ),
        (
            r"^(/(?:openai/)?v1/vector_stores)/([^/]+)(/file_batches)/([^/]+)$",
            r"\1/{vector_store_id}\3/{batch_id}",
        ),
        (
            r"^(/(?:openai/)?v1/vector_stores)/([^/]+)(/file_batches)$",
            r"\1/{vector_store_id}\3",
        ),
        (r"^(/(?:openai/)?v1/vector_stores)/([^/]+)$", r"\1/{vector_store_id}"),
        # Assistants API
        (r"^(/(?:openai/)?v1/assistants)/([^/]+)$", r"\1/{assistant_id}"),
        # Files API
        (r"^(/(?:openai/)?v1/files)/([^/]+)(/content)$", r"\1/{file_id}\3"),
        (r"^(/(?:openai/)?v1/files)/([^/]+)$", r"\1/{file_id}"),
        # Batches API
        (r"^(/(?:openai/)?v1/batches)/([^/]+)(/cancel)$", r"\1/{batch_id}\3"),
        (r"^(/(?:openai/)?v1/batches)/([^/]+)$", r"\1/{batch_id}"),
        # Fine-tuning API
        (
            r"^(/(?:openai/)?v1/fine_tuning/jobs)/([^/]+)(/events)$",
            r"\1/{fine_tuning_job_id}\3",
        ),
        (
            r"^(/(?:openai/)?v1/fine_tuning/jobs)/([^/]+)(/cancel)$",
            r"\1/{fine_tuning_job_id}\3",
        ),
        (
            r"^(/(?:openai/)?v1/fine_tuning/jobs)/([^/]+)(/checkpoints)$",
            r"\1/{fine_tuning_job_id}\3",
        ),
        (r"^(/(?:openai/)?v1/fine_tuning/jobs)/([^/]+)$", r"\1/{fine_tuning_job_id}"),
        # Models API
        (r"^(/(?:openai/)?v1/models)/([^/]+)$", r"\1/{model}"),
    ]

    # Apply patterns in order
    for pattern, replacement in patterns:
        normalized = re.sub(pattern, replacement, route)
        if normalized != route:
            return normalized

    # Return original route if no pattern matched
    return route


MAX_REQUEST_SIZE_MB_SETTING: Final = TypeAdapter[int | float | None](int | float | None)


async def check_if_request_size_is_safe(request: Request) -> bool:
    """
    Enterprise Only:
        - Checks if the request size is within the limit

    Args:
        request (Request): The incoming request.

    Returns:
        bool: True if the request size is within the limit

    Raises:
        ProxyException: If the request size is too large

    """
    from litellm.proxy.proxy_server import configured_max_request_size_mb, general_settings, premium_user

    if premium_user is not True:
        if general_settings.get("max_request_size_mb") is not None:
            verbose_proxy_logger.warning(
                "using max_request_size_mb - not checking -  this is an enterprise only feature. %s",
                CommonProxyErrors.not_premium_user.value,
            )
        return True

    max_request_size_mb: Final = configured_max_request_size_mb()

    if max_request_size_mb is not None:
        # Get the request body
        content_length: Final = request.headers.get("content-length")

        if content_length:
            header_size: Final = int(content_length)
            header_size_mb: Final = bytes_to_mb(bytes_value=header_size)
            verbose_proxy_logger.debug("content_length request size in MB=%s", header_size_mb)

            if header_size_mb > max_request_size_mb:
                raise ProxyException(
                    message=f"Request size is too large. Request size is {header_size_mb} MB. Max size is {max_request_size_mb} MB",
                    type=ProxyErrorTypes.bad_request_error.value,
                    code=400,
                    param="content-length",
                )
        else:
            # If Content-Length is not available, read the body
            body: Final = await request.body()
            body_size: Final = len(body)
            request_size_mb: Final = bytes_to_mb(bytes_value=body_size)

            verbose_proxy_logger.debug("request body request size in MB=%s", request_size_mb)
            if request_size_mb > max_request_size_mb:
                raise ProxyException(
                    message=f"Request size is too large. Request size is {request_size_mb} MB. Max size is {max_request_size_mb} MB",
                    type=ProxyErrorTypes.bad_request_error.value,
                    code=400,
                    param="content-length",
                )

    return True


async def check_response_size_is_safe(response: object) -> bool:
    """
    Enterprise Only:
        - Checks if the response size is within the limit

    Args:
        response (Any): The response to check.

    Returns:
        bool: True if the response size is within the limit

    Raises:
        ProxyException: If the response size is too large

    """

    from litellm.proxy.proxy_server import general_settings, premium_user

    max_response_size_mb: Final = general_settings.get("max_response_size_mb", None)
    if max_response_size_mb is not None:
        # Check if premium user
        if premium_user is not True:
            verbose_proxy_logger.warning(
                "using max_response_size_mb - not checking -  this is an enterprise only feature. %s",
                CommonProxyErrors.not_premium_user.value,
            )
            return True

        response_size_mb: Final = bytes_to_mb(bytes_value=sys.getsizeof(response))
        verbose_proxy_logger.debug("response size in MB=%s", response_size_mb)
        if response_size_mb > max_response_size_mb:
            raise ProxyException(
                message=f"Response size is too large. Response size is {response_size_mb} MB. Max size is {max_response_size_mb} MB",
                type=ProxyErrorTypes.bad_request_error.value,
                code=400,
                param="content-length",
            )

    return True


def bytes_to_mb(bytes_value: int):
    """
    Helper to convert bytes to MB
    """
    return bytes_value / (1024 * 1024)


# helpers used by parallel request limiter to handle model rpm/tpm limits for a given api key
def _get_deployment_default_limit(model_name: str, field: str) -> int | None:
    """
    Return the minimum value of `field` across all deployments for model_name,
    or None if no deployment has the field set.

    When multiple deployments share the same model name, taking the minimum is
    the safest choice for load-balanced setups: it ensures no deployment is
    over-consumed regardless of which one actually serves a given request.
    """
    from litellm.proxy.proxy_server import llm_router

    if llm_router is None:
        return None
    deployments: Final = llm_router.registry().deployments(model_name)
    if not deployments:
        return None
    limits: Final[list[int]] = []
    for deployment in deployments:
        raw = deployment.get("litellm_params", {}).get(field)
        if raw is not None:
            try:
                if isinstance(raw, (int, float, str, bytes, bytearray)):
                    limits.append(int(raw))
            except (ValueError, TypeError):
                pass
    return min(limits) if limits else None


def _get_deployment_default_rpm_limit(model_name: str) -> int | None:
    return _get_deployment_default_limit(model_name, "default_api_key_rpm_limit")


def _get_deployment_default_tpm_limit(model_name: str) -> int | None:
    return _get_deployment_default_limit(model_name, "default_api_key_tpm_limit")


def get_key_own_model_rate_limit(
    user_api_key_dict: UserAPIKeyAuth,
    rate_limit_key: Literal["model_rpm_limit", "model_tpm_limit"],
) -> dict[str, int] | None:
    if user_api_key_dict.metadata:
        result: Final = user_api_key_dict.metadata.get(rate_limit_key)
        if result:
            return result

    if not user_api_key_dict.model_max_budget:
        return None
    budget_key: Final = "rpm_limit" if rate_limit_key == "model_rpm_limit" else "tpm_limit"
    model_limit: Final = {
        model: budget[budget_key]
        for model, budget in user_api_key_dict.model_max_budget.items()
        if isinstance(budget, dict) and budget.get(budget_key) is not None
    }
    return model_limit or None


def get_key_model_rpm_limit(
    user_api_key_dict: UserAPIKeyAuth,
    model_name: str | None = None,
) -> dict[str, int] | None:
    """
    Get the model rpm limit for a given api key.

    Priority order (returns first found):
    1. Key metadata (model_rpm_limit)
    2. Key model_max_budget (rpm_limit per model)
    3. Team metadata (model_rpm_limit)
    4. Deployment default_api_key_rpm_limit (when model_name is provided)
    """
    key_own_limit: Final = get_key_own_model_rate_limit(user_api_key_dict, "model_rpm_limit")
    if key_own_limit is not None:
        return key_own_limit

    # 3. Fallback to team metadata
    team_limit: Final = get_team_model_rpm_limit(user_api_key_dict)
    if team_limit is not None:
        return team_limit

    # 4. Fallback to deployment default_api_key_rpm_limit
    if model_name is not None:
        default_limit: Final = _get_deployment_default_rpm_limit(model_name)
        if default_limit is not None:
            return {model_name: default_limit}

    return None


def get_key_model_tpm_limit(
    user_api_key_dict: UserAPIKeyAuth,
    model_name: str | None = None,
) -> dict[str, int] | None:
    """
    Get the model tpm limit for a given api key.

    Priority order (returns first found):
    1. Key metadata (model_tpm_limit)
    2. Key model_max_budget (tpm_limit per model)
    3. Team metadata (model_tpm_limit)
    4. Deployment default_api_key_tpm_limit (when model_name is provided)
    """
    key_own_limit: Final = get_key_own_model_rate_limit(user_api_key_dict, "model_tpm_limit")
    if key_own_limit is not None:
        return key_own_limit

    # 3. Fallback to team metadata
    team_limit: Final = get_team_model_tpm_limit(user_api_key_dict)
    if team_limit is not None:
        return team_limit

    # 4. Fallback to deployment default_api_key_tpm_limit
    if model_name is not None:
        default_limit: Final = _get_deployment_default_tpm_limit(model_name)
        if default_limit is not None:
            return {model_name: default_limit}

    return None


ESTIMATED_OUTPUT_TOKENS_FIELD: Final = "default_estimated_output_tokens"
ESTIMATED_OUTPUT_TOKENS_PER_MODEL_FIELD: Final = "default_estimated_output_tokens_per_model"
ESTIMATED_OUTPUT_TOKENS_METADATA_FIELDS: Final = frozenset(
    {ESTIMATED_OUTPUT_TOKENS_FIELD, ESTIMATED_OUTPUT_TOKENS_PER_MODEL_FIELD}
)

_ESTIMATED_OUTPUT_TOKENS_ADAPTER: Final[TypeAdapter[int]] = TypeAdapter(PositiveInt)
_ESTIMATED_OUTPUT_TOKENS_PER_MODEL_ADAPTER: Final = TypeAdapter(Mapping[str, PositiveInt])


def _validated_output_token_estimate(raw: object) -> int | None:
    """Coerce one declared estimate to a positive int, or ignore it."""
    if raw is None:
        return None
    try:
        return _ESTIMATED_OUTPUT_TOKENS_ADAPTER.validate_python(raw)
    except ValidationError as validation_error:
        verbose_proxy_logger.warning(
            "Ignoring malformed %s in metadata: %s",
            ESTIMATED_OUTPUT_TOKENS_FIELD,
            validation_error,
        )
        return None


def _validated_output_token_estimates_per_model(raw: object) -> Mapping[str, int] | None:
    """Coerce a declared per-model estimate map, or ignore it."""
    if raw is None:
        return None
    try:
        return _ESTIMATED_OUTPUT_TOKENS_PER_MODEL_ADAPTER.validate_python(raw)
    except ValidationError as validation_error:
        verbose_proxy_logger.warning(
            "Ignoring malformed %s in metadata: %s",
            ESTIMATED_OUTPUT_TOKENS_PER_MODEL_FIELD,
            validation_error,
        )
        return None


def _estimated_output_tokens_from_metadata(
    metadata: Mapping[str, object] | None,
    model_name: str | None,
) -> int | None:
    """Resolve the per-model, then global, estimate out of one metadata blob.

    The two fields are validated independently so a malformed per-model map
    cannot discard a valid global estimate, or the other way round.
    """
    if not metadata or ESTIMATED_OUTPUT_TOKENS_METADATA_FIELDS.isdisjoint(metadata):
        return None

    if model_name is not None:
        per_model: Final = _validated_output_token_estimates_per_model(
            metadata.get(ESTIMATED_OUTPUT_TOKENS_PER_MODEL_FIELD)
        )
        per_model_estimate: Final = per_model.get(model_name) if per_model is not None else None
        if per_model_estimate is not None:
            return per_model_estimate

    return _validated_output_token_estimate(metadata.get(ESTIMATED_OUTPUT_TOKENS_FIELD))


def get_estimated_output_tokens(
    user_api_key_dict: UserAPIKeyAuth,
    model_name: str | None = None,
) -> int | None:
    """Resolve the operator-declared output-token estimate for TPM reservation.

    Priority order (returns first found):
    1. Key metadata ``default_estimated_output_tokens_per_model[model_name]``
    2. Key metadata ``default_estimated_output_tokens``
    3. Team metadata ``default_estimated_output_tokens_per_model[model_name]``
    4. Team metadata ``default_estimated_output_tokens``

    Returns ``None`` when nothing is configured, which leaves the static
    heuristic floor in place.
    """
    key_estimate: Final = _estimated_output_tokens_from_metadata(user_api_key_dict.metadata, model_name)
    if key_estimate is not None:
        return key_estimate
    return _estimated_output_tokens_from_metadata(user_api_key_dict.team_metadata, model_name)


class OutputTokenEstimateRequest(Protocol):
    """The shape of any management request that can carry an output-token estimate.

    Read-only members: the gate inspects a request, it never writes one back.
    """

    @property
    def metadata(self) -> Mapping[str, object] | None: ...

    @property
    def default_estimated_output_tokens(self) -> int | None: ...

    @property
    def default_estimated_output_tokens_per_model(self) -> Mapping[str, int] | None: ...

    @property
    def model_fields_set(self) -> Collection[str]: ...


def _requested_output_token_estimates(
    data: OutputTokenEstimateRequest,
    existing_metadata: Mapping[str, object],
) -> tuple[object, object]:
    """The output-token estimates this request would leave stored on the entity.

    Mirrors how the management endpoints merge metadata: a supplied ``metadata``
    replaces the stored blob wholesale, an omitted one preserves it, and the
    dedicated top-level fields overlay whatever survives. Both sources are read
    because the same declaration reaches the same stored field either way.
    """
    base: Final[Mapping[str, object]] = (
        (data.metadata or {}) if "metadata" in data.model_fields_set else existing_metadata
    )
    return (
        data.default_estimated_output_tokens
        if data.default_estimated_output_tokens is not None
        else base.get(ESTIMATED_OUTPUT_TOKENS_FIELD),
        data.default_estimated_output_tokens_per_model
        if data.default_estimated_output_tokens_per_model is not None
        else base.get(ESTIMATED_OUTPUT_TOKENS_PER_MODEL_FIELD),
    )


def enforce_output_token_estimates_are_admin_only(
    data: OutputTokenEstimateRequest,
    existing_metadata: Mapping[str, object] | None,
    user_api_key_dict: UserAPIKeyAuth,
    entity: Literal["key", "team"],
) -> None:
    """Only a proxy admin may change what a key or team declares its models emit.

    That declaration is what the TPM limiter reserves for a request omitting
    ``max_tokens``, so lowering or clearing it under-reserves against every
    window the request is charged against, including the team and organization
    ones the writer may not own. A key's metadata is writable by its holder and
    a team's by its team admin, so neither is a trustworthy source for a value
    that weakens a limit set above them. Gated on the resulting value rather
    than on presence, so a form resending the stored declaration stays a no-op.
    """
    if user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN.value:
        return
    stored: Final[Mapping[str, object]] = existing_metadata or {}
    if _requested_output_token_estimates(data, stored) == (
        stored.get(ESTIMATED_OUTPUT_TOKENS_FIELD),
        stored.get(ESTIMATED_OUTPUT_TOKENS_PER_MODEL_FIELD),
    ):
        return
    raise HTTPException(
        status_code=403,
        detail={
            "error": f"Only proxy admins can set {ESTIMATED_OUTPUT_TOKENS_FIELD} or "
            f"{ESTIMATED_OUTPUT_TOKENS_PER_MODEL_FIELD} on a {entity}. They decide how many output tokens "
            "the rate limiter reserves for a request that omits max_tokens."
        },
    )


class BatchLimitRequest(Protocol):
    """The shape of any management request that can carry an admin-only batch limit in its metadata."""

    @property
    def metadata(self) -> Mapping[str, object] | None: ...

    @property
    def model_fields_set(self) -> Collection[str]: ...


_ADMIN_ONLY_METADATA_KEYS: Final = (
    *ADMIN_ONLY_BATCH_LIMIT_METADATA_KEYS,
    TEAM_S3_BUCKET_ALLOWLIST_METADATA_KEY,
    MODEL_LIMIT_MAX_BORROW_MULTIPLE_METADATA_KEY,
    REQUIRED_CUSTOMER_HEADERS_SETTING,
)
_ADMIN_ONLY_METADATA_REASONS: Final[Mapping[str, str]] = MappingProxyType(
    {
        TEAM_S3_BUCKET_ALLOWLIST_METADATA_KEY: (
            "It lets the holder read and write those buckets with the proxy's AWS credentials."
        ),
        MODEL_LIMIT_MAX_BORROW_MULTIPLE_METADATA_KEY: (
            "It caps how far the holder borrows idle model capacity, so the holder cannot raise or remove it."
        ),
        REQUIRED_CUSTOMER_HEADERS_SETTING: (
            "It requires customer identity headers, so the holder cannot remove the policy."
        ),
    }
)


def _admin_only_metadata_keys(entity: Literal["key", "team", "project"]) -> tuple[str, ...]:
    match entity:
        case "project":
            return (MODEL_BATCH_ENQUEUED_TOKEN_LIMIT_METADATA_KEY,)
        case "team":
            return (*_ADMIN_ONLY_METADATA_KEYS, MODEL_BATCH_ENQUEUED_TOKEN_LIMIT_METADATA_KEY)
        case "key":
            return _ADMIN_ONLY_METADATA_KEYS


def enforce_batch_limits_are_admin_only(
    data: BatchLimitRequest,
    existing_metadata: Mapping[str, object] | None,
    user_api_key_dict: UserAPIKeyAuth,
    entity: Literal["key", "team", "project"],
) -> None:
    """Only a proxy admin may change a key, team, or project's batch limits.

    Every key in ``ADMIN_ONLY_BATCH_LIMIT_METADATA_KEYS`` caps what the holder
    may do with batches, so a holder-writable copy would let a caller lift their
    own quota, and the S3 bucket list grants access to buckets with the proxy's
    own credentials. A project only enforces ``model_batch_enqueued_token_limit``,
    so that is the one key gated there, and a team also gates it next to the rest.
    Gated on the resulting value rather than on presence, so a form resending the
    stored value stays a no-op.
    """
    if user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN.value:
        return
    stored: Final[Mapping[str, object]] = existing_metadata or EMPTY_MAPPING
    requested: Final[Mapping[str, object]] = (
        (data.metadata or EMPTY_MAPPING) if "metadata" in data.model_fields_set else stored
    )
    admin_only_keys: Final[tuple[str, ...]] = _admin_only_metadata_keys(entity)
    changed: Final = next(
        (key for key in admin_only_keys if requested.get(key) != stored.get(key)),
        None,
    )
    if changed is None:
        return
    reason: Final = _ADMIN_ONLY_METADATA_REASONS.get(
        changed, "It limits what the holder can do with batches, so the holder cannot raise it."
    )
    raise HTTPException(
        status_code=403,
        detail={"error": f"Only proxy admins can set {changed} on a {entity}. {reason}"},
    )


def _key_config_model_list(config: object) -> object:
    return (config.get("model_list") if isinstance(config, Mapping) else None) or None


def key_config_model_list_denial(
    requested_config: object,
    existing_config: object,
    user_api_key_dict: UserAPIKeyAuth,
) -> str | None:
    """Return why the caller may not set ``model_list`` in a key's ``config``, or None when allowed.

    A key-scoped deployment list is a proxy admin setting. Every other ``config`` entry stays
    writable by whoever can edit the key, and a request resending the stored list is allowed.
    """
    if user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN.value:
        return None
    requested_model_list: Final = _key_config_model_list(requested_config)
    if requested_model_list is None or requested_model_list == _key_config_model_list(existing_config):
        return None
    return "Only proxy admins can set config.model_list on a key."


class BudgetThrottleRequest(BatchLimitRequest, Protocol):
    @property
    def throttle_on_budget_exceeded(self) -> bool | None: ...


BUDGET_THROTTLE_METADATA_KEY: Final = "throttle_on_budget_exceeded"


def _is_budget_throttle_change_allowed(stored_throttle: object, user_api_key_dict: UserAPIKeyAuth) -> bool:
    return user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN.value or stored_throttle is True


def _requests_budget_throttle_in_metadata(data: BatchLimitRequest) -> bool:
    return (
        "metadata" in data.model_fields_set
        and (data.metadata or EMPTY_MAPPING).get(BUDGET_THROTTLE_METADATA_KEY) is True
    )


def _raise_budget_throttle_is_admin_only() -> NoReturn:
    raise HTTPException(
        status_code=403,
        detail={"error": "Only proxy admins can enable throttle_on_budget_exceeded on a key."},
    )


def enforce_budget_throttle_is_admin_only(
    data: BudgetThrottleRequest,
    stored_throttle: object,
    user_api_key_dict: UserAPIKeyAuth,
) -> None:
    """Only a proxy admin may turn on throttle_on_budget_exceeded, as a request field or inside metadata.

    The flag keeps an over-budget key serving at a reduced rate instead of blocking it, so a
    holder-writable copy would let a caller spend past the key's budget.
    """
    if _is_budget_throttle_change_allowed(stored_throttle, user_api_key_dict):
        return
    if data.throttle_on_budget_exceeded is True or _requests_budget_throttle_in_metadata(data):
        _raise_budget_throttle_is_admin_only()


def enforce_budget_throttle_metadata_is_admin_only(
    data: BatchLimitRequest,
    stored_throttle: object,
    user_api_key_dict: UserAPIKeyAuth,
) -> None:
    """The same rule for requests that can only carry the flag inside metadata, like /user/new."""
    if _is_budget_throttle_change_allowed(stored_throttle, user_api_key_dict):
        return
    if _requests_budget_throttle_in_metadata(data):
        _raise_budget_throttle_is_admin_only()


VECTOR_STORE_INDEX_GRANTS_METADATA_KEY: Final = "allowed_vector_store_indexes"


def _stored_vector_store_index_grants(existing_metadata: Mapping[str, object] | None) -> object:
    if existing_metadata is None:
        return None
    return existing_metadata.get(VECTOR_STORE_INDEX_GRANTS_METADATA_KEY) or None


def _requested_vector_store_index_grants(
    data: BatchLimitRequest,
    top_level_grants: Sequence[AllowedVectorStoreIndexItem] | None,
    stored_grants: object,
) -> object:
    if top_level_grants is not None:
        return [grant.model_dump() for grant in top_level_grants] or None
    if "metadata" in data.model_fields_set:
        return (data.metadata or EMPTY_MAPPING).get(VECTOR_STORE_INDEX_GRANTS_METADATA_KEY) or None
    return stored_grants


def enforce_vector_store_index_grants_are_admin_only(
    data: BatchLimitRequest,
    top_level_grants: Sequence[AllowedVectorStoreIndexItem] | None,
    existing_metadata: Mapping[str, object] | None,
    user_api_key_dict: UserAPIKeyAuth,
    entity: Literal["key", "team"],
) -> None:
    if user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN.value:
        return
    stored_grants: Final = _stored_vector_store_index_grants(existing_metadata)
    if _requested_vector_store_index_grants(data, top_level_grants, stored_grants) == stored_grants:
        return
    raise HTTPException(
        status_code=403,
        detail={
            "error": f"Only proxy admins can set {VECTOR_STORE_INDEX_GRANTS_METADATA_KEY} on a {entity}. "
            "It grants read and write access to vector store indexes, so the holder cannot widen it."
        },
    )


def get_model_rate_limit_from_metadata(
    user_api_key_dict: UserAPIKeyAuth,
    metadata_accessor_key: Literal["team_metadata", "organization_metadata", "project_metadata"],
    rate_limit_key: Literal["model_rpm_limit", "model_tpm_limit", "model_itpm_limit", "model_otpm_limit"],
) -> dict[str, int] | None:
    metadata: Final = (
        user_api_key_dict.team_metadata
        if metadata_accessor_key == "team_metadata"
        else user_api_key_dict.organization_metadata
        if metadata_accessor_key == "organization_metadata"
        else user_api_key_dict.project_metadata
    )
    if metadata:
        return metadata.get(rate_limit_key)
    return None


def get_team_model_rpm_limit(
    user_api_key_dict: UserAPIKeyAuth,
) -> dict[str, int] | None:
    if user_api_key_dict.team_metadata:
        return user_api_key_dict.team_metadata.get("model_rpm_limit")
    return None


def get_team_model_tpm_limit(
    user_api_key_dict: UserAPIKeyAuth,
) -> dict[str, int] | None:
    if user_api_key_dict.team_metadata:
        return user_api_key_dict.team_metadata.get("model_tpm_limit")
    return None


def get_team_mcp_rpm_limit(
    user_api_key_dict: UserAPIKeyAuth,
) -> dict[str, int] | None:
    if user_api_key_dict.team_metadata:
        return user_api_key_dict.team_metadata.get("mcp_rpm_limit")
    return None


def custom_auth_common_checks_warning(
    *,
    custom_auth_configured: bool,
    run_common_checks: bool,
) -> str | None:
    if not custom_auth_configured or run_common_checks:
        return None
    return (
        "custom_auth is configured but 'custom_auth_run_common_checks' is not set. "
        "Problem: budgets, model-access allowlists, and per-model rate limits configured "
        "on your DB team/project records will NOT be enforced for custom-auth requests "
        "(rate limits set directly on the returned UserAPIKeyAuth still apply). "
        "Fix: set 'general_settings.custom_auth_run_common_checks: true'. "
        "Docs: https://docs.litellm.ai/docs/proxy/custom_auth"
    )


_custom_auth_common_checks_warning_emitted = False


def warn_once_if_custom_auth_skips_common_checks(
    *,
    custom_auth_configured: bool,
    run_common_checks: bool,
    logger: Logger = verbose_proxy_logger,
) -> None:
    global _custom_auth_common_checks_warning_emitted
    if _custom_auth_common_checks_warning_emitted:
        return
    message: Final = custom_auth_common_checks_warning(
        custom_auth_configured=custom_auth_configured,
        run_common_checks=run_common_checks,
    )
    if message is None:
        return
    logger.warning(message)
    _custom_auth_common_checks_warning_emitted = True


def log_once_if_budget_reservation_disabled(
    *,
    disabled: bool,
    logger: Logger = verbose_proxy_logger,
) -> None:
    if constants.budget_reservation_disabled_info_emitted or not disabled:
        return
    logger.info(
        "disable_budget_reservation is enabled: skipping optimistic budget "
        "reservation. Budget enforcement is read-time only. Concurrent "
        "requests can each pass the spend check before their cost is recorded, "
        "so a configured budget may be briefly exceeded under high concurrency. "
        "Set disable_budget_reservation to False or remove it to restore "
        "hard per-request budget enforcement."
    )
    constants.budget_reservation_disabled_info_emitted = True


def has_user_setup_sso() -> bool:
    """
    Check if the user has set up single sign-on (SSO).

    Covers OAuth providers (Microsoft, Google, generic) and SAML IdP metadata.
    Used by UI discovery (``sso_configured``) so the login button enables when
    any supported SSO path is configured — including SAML-only setups.
    """
    microsoft_client_id: Final = os.getenv("MICROSOFT_CLIENT_ID", None)
    google_client_id: Final = os.getenv("GOOGLE_CLIENT_ID", None)
    generic_client_id: Final = os.getenv("GENERIC_CLIENT_ID", None)
    saml_idp_metadata_url: Final = os.getenv("SAML_IDP_METADATA_URL", None)
    saml_idp_metadata_xml: Final = os.getenv("SAML_IDP_METADATA_XML", None)

    return (
        microsoft_client_id is not None
        or google_client_id is not None
        or generic_client_id is not None
        or bool(saml_idp_metadata_url)
        or bool(saml_idp_metadata_xml)
    )


def _is_google_ready() -> bool:
    return bool(os.getenv("GOOGLE_CLIENT_ID")) and bool(os.getenv("GOOGLE_CLIENT_SECRET"))


def _is_microsoft_ready(*, allow_secret_manager: bool) -> bool:
    if not (os.getenv("MICROSOFT_CLIENT_ID") and os.getenv("MICROSOFT_TENANT")):
        return False
    if not allow_secret_manager:
        return bool(os.getenv("MICROSOFT_CLIENT_SECRET"))
    return bool(get_secret_str_with_env_fallback("MICROSOFT_CLIENT_SECRET"))


async def _async_is_microsoft_ready() -> bool:
    if not (bool(os.getenv("MICROSOFT_CLIENT_ID")) and bool(os.getenv("MICROSOFT_TENANT"))):
        return False
    return bool(await async_get_secret_str_with_env_fallback("MICROSOFT_CLIENT_SECRET"))


def _is_generic_oauth_ready() -> bool:
    return (
        bool(os.getenv("GENERIC_CLIENT_ID"))
        and bool(os.getenv("GENERIC_CLIENT_SECRET"))
        and bool(os.getenv("GENERIC_AUTHORIZATION_ENDPOINT"))
        and bool(os.getenv("GENERIC_TOKEN_ENDPOINT"))
        and bool(os.getenv("GENERIC_USERINFO_ENDPOINT"))
    )


def _is_saml_ready() -> bool:
    if not (os.getenv("SAML_IDP_METADATA_URL") or os.getenv("SAML_IDP_METADATA_XML")):
        return False
    # SAML's runtime (python3-saml) is an optional dependency; the SAML
    # handler itself fails closed on every request when it is missing
    # (SAMLAuthHandler raises before touching the IdP), so metadata alone
    # is not "ready" either. find_spec raises ModuleNotFoundError (rather
    # than returning None) when the top-level package is absent entirely,
    # so this must not be a bare boolean expression or every password
    # login would 500 on a deployment that configured SAML metadata
    # without installing the optional extra.
    try:
        return importlib.util.find_spec("onelogin.saml2.auth") is not None
    except ModuleNotFoundError:
        return False


def is_sso_provider_fully_configured(*, allow_secret_manager: bool = True) -> bool:
    """Whether ANY configured SSO provider has every companion setting it
    needs to actually authenticate a user, not merely a client id.

    A lone ``MICROSOFT_CLIENT_ID`` with no secret or tenant makes
    ``has_user_setup_sso()`` return True while every real sign-in attempt
    fails, so a gate that BLOCKS the password fallback (unlike the UI
    discovery use of ``has_user_setup_sso()``, where a dead login button is
    merely confusing) must check readiness here, or it can lock every admin
    out with no way to sign in at all. Checks every provider independently
    (mirroring ``/sso/readiness``'s per-provider requirements) rather than
    stopping at the first one with a client id set, so a stray leftover
    client id for an unused provider can never mask a different, fully
    configured provider that would otherwise satisfy this gate.
    """
    return (
        _is_google_ready()
        or _is_microsoft_ready(allow_secret_manager=allow_secret_manager)
        or _is_generic_oauth_ready()
        or _is_saml_ready()
    )


async def async_is_sso_provider_fully_configured() -> bool:
    """Async counterpart to ``is_sso_provider_fully_configured`` for request handlers."""
    return _is_google_ready() or await _async_is_microsoft_ready() or _is_generic_oauth_ready() or _is_saml_ready()


def get_customer_user_header_from_mapping(user_id_mapping: object) -> list | None:
    """Return the header_name mapped to CUSTOMER role, if any (dict-based)."""
    if not user_id_mapping:
        return None
    items: Final = user_id_mapping if isinstance(user_id_mapping, list) else [user_id_mapping]
    customer_headers_mappings: Final = []
    for item in items:
        if not isinstance(item, dict):
            continue
        role = item.get("litellm_user_role")
        header_name = item.get("header_name")
        if role is None or not header_name:
            continue
        if str(role).lower() == str(LitellmUserRoles.CUSTOMER).lower():
            customer_headers_mappings.append(header_name.lower())

    if customer_headers_mappings:
        return customer_headers_mappings

    return None


def _get_customer_id_from_standard_headers(
    request_headers: Mapping[str, object] | None,
) -> str | None:
    """
    Check standard customer ID headers for a customer/end-user ID.

    This enables tools like Claude Code to pass customer IDs via ANTHROPIC_CUSTOM_HEADERS.
    No configuration required - these headers are always checked.

    Args:
        request_headers: The request headers dict

    Returns:
        The customer ID if found in standard headers, None otherwise
    """
    if request_headers is None:
        return None

    for standard_header in STANDARD_CUSTOMER_ID_HEADERS:
        for header_name, header_value in request_headers.items():
            if header_name.lower() == standard_header.lower():
                user_id_str = coerce_user_id_to_str(header_value)
                if user_id_str:
                    return user_id_str
    return None


def coerce_user_id_to_str(value: object) -> str | None:
    """Return a usable end-user identifier string, or None if the value isn't one.

    Always drops non-string structured values (dict/list/tuple/set) because
    stringifying them produces garbage spend-log rows like
    ``"{'device_id': ...}"``. Strings that *decode* to a structured payload
    are only rejected when ``litellm.validate_end_user_id_in_db`` is enabled
    — operators who currently pass JSON-encoded identifiers keep their
    existing behavior until they opt in. See
    auth_utils.py:get_end_user_id_from_request_body for the extraction chain.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        # bool is an int subclass; handle explicitly to avoid "True"/"False".
        return None
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        stripped: Final = value.strip()
        if not stripped:
            return None
        # Reject strings that decode to a structured payload (JSON object/array)
        # only when the operator has opted into end-user validation. Gating
        # behind the flag preserves backwards compatibility for deployments
        # that intentionally pass JSON-encoded user identifiers.
        if litellm.validate_end_user_id_in_db and stripped[:1] in ("{", "["):
            parsed: Final[object] = _DECODED_JSON.validate_python(safe_json_loads(stripped))
            if isinstance(parsed, (dict, list)):
                return None
        return stripped
    # dict, list, tuple, set, arbitrary objects -> drop.
    return None


def get_end_user_id_from_request_body(
    request_body: Mapping[str, object], request_headers: Mapping[str, object] | None = None
) -> str | None:
    # Import general_settings here to avoid potential circular import issues at module level
    # and to ensure it's fetched at runtime.
    from litellm.proxy.proxy_server import general_settings

    # Check 1: Standard customer ID headers (always checked, no configuration required)
    customer_id: Final = _get_customer_id_from_standard_headers(request_headers=request_headers)
    if customer_id is not None:
        return customer_id

    # Check 2: Follow the user header mappings feature, if not found, then check for deprecated user_header_name (only if request_headers is provided)
    # User query: "system not respecting user_header_name property"
    # This implies the key in general_settings is 'user_header_name'.
    if request_headers is not None:
        custom_header_name_to_check: list | str | None = None

        # Prefer user mappings (new behavior)
        user_id_mapping: Final = general_settings.get("user_header_mappings", None)
        if user_id_mapping:
            custom_header_name_to_check = get_customer_user_header_from_mapping(user_id_mapping)

        # Fallback to deprecated user_header_name if mapping did not specify
        if not custom_header_name_to_check:
            user_id_header_config_key: Final = "user_header_name"
            value: Final = general_settings.get(user_id_header_config_key)
            if isinstance(value, str) and value.strip() != "":
                custom_header_name_to_check = value

        # If we have a header name to check, try to read it from request headers
        if isinstance(custom_header_name_to_check, list):
            headers_lower: Final = {k.lower(): v for k, v in request_headers.items()}
            for expected_header in custom_header_name_to_check:
                user_id_str = coerce_user_id_to_str(headers_lower.get(expected_header))
                if user_id_str:
                    return user_id_str

        elif isinstance(custom_header_name_to_check, str):
            for header_name, header_value in request_headers.items():
                if header_name.lower() == custom_header_name_to_check.lower():
                    user_id_str = coerce_user_id_to_str(header_value)
                    if user_id_str:
                        return user_id_str

    # Check 3: 'user' field in request_body (commonly OpenAI)
    if "user" in request_body:
        user_id_str = coerce_user_id_to_str(request_body["user"])
        if user_id_str:
            return user_id_str

    def _as_dict(value: object) -> Mapping[str, object]:
        # metadata / litellm_metadata can arrive as JSON strings from
        # multipart/form-data or extra_body; coerce so string-encoded
        # payloads can't evade end-user attribution.
        if isinstance(value, dict):
            return value
        if isinstance(value, str):
            parsed: Final = _DECODED_JSON.validate_python(safe_json_loads(value))
            return parsed if isinstance(parsed, dict) else {}
        return {}

    # Check 4: 'litellm_metadata.user' in request_body (commonly Anthropic)
    litellm_metadata: Final = _as_dict(request_body.get("litellm_metadata"))
    user_id_str = coerce_user_id_to_str(litellm_metadata.get("user"))
    if user_id_str:
        return user_id_str

    # Check 5: 'metadata.user_id' in request_body (another common pattern)
    metadata_dict: Final = _as_dict(request_body.get("metadata"))
    user_id_str = coerce_user_id_to_str(metadata_dict.get("user_id"))
    if user_id_str:
        return user_id_str

    # Check 6: 'safety_identifier' in request body (OpenAI Responses API parameter)
    # SECURITY NOTE: safety_identifier can be set by any caller in the request body.
    # Only use this for end-user identification in trusted environments where you control
    # the calling application. For untrusted callers, prefer using headers or server-side
    # middleware to set the end_user_id to prevent impersonation.
    user_id_str = coerce_user_id_to_str(request_body.get("safety_identifier"))
    if user_id_str:
        return user_id_str

    return None


MODEL_ROUTING_HEADER_NAME: Final = "x-litellm-model"
_MODEL_ROUTING_ROUTE_MARKERS: Final = (
    "/files",
    "/batches",
    "/vector_stores",
    "/skills",
    "/evals",
    "/fine_tuning",
    "/videos",
    "/interactions/",
)
_MODEL_ROUTING_HEADER_OR_QUERY_ROUTE_MARKERS: Final = (
    "/files",
    "/batches",
    "/skills",
    "/evals",
    "/interactions/",
)
_MODEL_ROUTING_QUERY_TARGET_MODEL_ROUTE_MARKERS: Final = (
    "/files",
    "/batches",
    "/fine_tuning",
)
_MODEL_ROUTING_BODY_TARGET_MODEL_ROUTE_MARKERS: Final = (
    "/files",
    "/batches",
    "/vector_stores",
)
_MODEL_ROUTING_COMPLETION_MODEL_ROUTE_MARKERS: Final = ("/evals",)
# Realtime WebRTC routes carry the effective model inside the nested
# ``session.model`` field (see realtime_endpoints.endpoints), so the model the
# request will actually use is not present at the top level. Extract it here so
# can_key_call_model() validates the real target model.
_MODEL_ROUTING_SESSION_MODEL_ROUTE_MARKERS: Final = (
    "/realtime/client_secrets",
    "/realtime/translations/client_secrets",
    "/realtime/calls",
    "/live/sessions",
)
_MODEL_ROUTING_ID_FIELDS: Final = (
    "file_id",
    "input_file_id",
    "output_file_id",
    "error_file_id",
    "batch_id",
    "fine_tuning_job_id",
    "training_file",
    "validation_file",
    "vector_store_id",
    "video_id",
    "character_id",
)


def _split_model_value(item: str) -> tuple[str, ...]:
    wrap: Final = ResolvedModelTarget if isinstance(item, ResolvedModelTarget) else str
    return tuple(wrap(stripped) for part in item.split(",") if (stripped := part.strip()))


def _model_candidates(value: str | Sequence[str] | None) -> tuple[str, ...]:
    if value is None:
        return ()
    values: Final[tuple[str, ...]] = (value,) if isinstance(value, str) else tuple(value)
    return tuple(chain.from_iterable(_split_model_value(item) for item in values))


def _append_model_candidates(candidates: list[str], value: object) -> None:
    if value is None:
        return

    values: Final[tuple[object, ...]] = tuple(value) if isinstance(value, (list, tuple, set)) else (value,)
    for item in values:
        if item is None:
            continue
        if isinstance(item, str):
            model_names = [model.strip() for model in item.split(",")]
        else:
            model_names = [str(item).strip()]
        candidates.extend(model for model in model_names if model)


def _dedupe_model_candidates(candidates: Collection[str]) -> list[str]:
    deduped: Final[list[str]] = []
    for model in candidates:
        if model not in deduped:
            deduped.append(model)
        elif isinstance(model, ResolvedModelTarget):
            idx = deduped.index(model)
            if not isinstance(deduped[idx], ResolvedModelTarget):
                deduped[idx] = model
    return deduped


def _get_case_insensitive_mapping_value(mapping: Mapping[str, object] | None, key: str) -> object:
    if not mapping:
        return None
    if key in mapping:
        return mapping[key]
    key_lower: Final = key.lower()
    for mapping_key, value in mapping.items():
        if str(mapping_key).lower() == key_lower:
            return value
    return None


def _route_matches_any_marker(route: str, markers: tuple[str, ...]) -> bool:
    normalized_route: Final = route.lower()
    return any(marker in normalized_route for marker in markers)


def _route_uses_model_routing_sources(route: str) -> bool:
    return _route_matches_any_marker(route=route, markers=_MODEL_ROUTING_ROUTE_MARKERS)


def _extract_models_from_managed_resource_id(
    resource_id: object,
    resource_id_field: str | None = None,
    llm_router: Router | None = None,
) -> list[str]:
    if not isinstance(resource_id, str) or not resource_id:
        return []

    candidates: Final[list[str]] = []

    try:
        from litellm.proxy.openai_files_endpoints.common_utils import (
            decode_model_from_file_id,
            get_model_id_from_unified_batch_id,
            get_models_from_unified_file_id,
            is_base64_encoded_unified_file_id,
        )

        _append_model_candidates(candidates=candidates, value=decode_model_from_file_id(resource_id))
        unified_file_id: Final = is_base64_encoded_unified_file_id(resource_id)
        if unified_file_id:
            _append_model_candidates(
                candidates=candidates,
                value=get_models_from_unified_file_id(unified_file_id),
            )
            _append_model_candidates(
                candidates=candidates,
                value=_resolve_model_id_with_router(get_model_id_from_unified_batch_id(unified_file_id), llm_router),
            )
    except Exception as e:
        verbose_proxy_logger.debug("Unable to extract model from managed file/batch ID: %s", str(e))

    try:
        from litellm.llms.base_llm.managed_resources.utils import parse_unified_id

        parsed_id: Final = parse_unified_id(resource_id)
        if parsed_id:
            _append_model_candidates(
                candidates=candidates,
                value=_resolve_model_id_with_router(parsed_id.get("model_id"), llm_router),
            )
            _append_model_candidates(candidates=candidates, value=parsed_id.get("target_model_names"))
    except Exception as e:
        verbose_proxy_logger.debug("Unable to extract model from unified managed resource ID: %s", str(e))

    if resource_id_field in ("video_id", "character_id"):
        try:
            from litellm.types.videos.utils import (
                decode_character_id_with_provider,
                decode_video_id_with_provider,
            )

            if resource_id_field == "video_id":
                decoded_video: Final = decode_video_id_with_provider(resource_id)
                _append_model_candidates(
                    candidates=candidates,
                    value=video_access_group(decoded_video, llm_router) or decoded_video.get("model_id"),
                )
            else:
                model_id = decode_character_id_with_provider(resource_id).get("model_id")
                _append_model_candidates(
                    candidates=candidates,
                    value=_resolve_model_id_with_router(model_id, llm_router),
                )
        except Exception as e:
            verbose_proxy_logger.debug("Unable to extract model from managed video/character ID: %s", str(e))

    return _dedupe_model_candidates(candidates)


def video_access_group(
    decoded_video: DecodedVideoId, llm_router: Router | None, *, resolved_model: str | None = None
) -> str | None:
    """
    The group a key must be allowed to call to use a video: the creating deployment's group, or, while router
    fallbacks skip model access checks, the group whose router fallback created it.
    """
    from litellm.proxy.auth.fallback_model_access import router_fallback_access_check
    from litellm.proxy.video_endpoints.utils import video_model_group

    creating_group: Final = (
        resolved_model if resolved_model is not None else video_model_group(decoded_video, llm_router)
    )
    requested_model: Final = decoded_video.get("requested_model")
    if llm_router is None or creating_group is None or requested_model is None:
        return creating_group
    if router_fallback_access_check.is_enforced():
        return creating_group
    if creating_group in router_fallback_model_names(requested_model, llm_router):
        return requested_model
    return creating_group


_INTERACTION_BY_ID_ROUTE_MARKERS: Final = ("/interactions/",)


def _group_of_deployment_selector(selector: object, llm_router: Router | None) -> object:
    if not isinstance(selector, str) or llm_router is None:
        return selector
    registry: Final = llm_router.registry()
    if selector in registry.index("model_name"):
        return selector
    deployment: Final = registry.deployment(selector)
    return selector if deployment is None else deployment.model_name


def _resolve_model_id_with_router(model_id: str | None, llm_router: Router | None) -> str | None:
    if model_id is None or llm_router is None:
        return model_id
    try:
        return llm_router.registry().resolve(model_id, kind="from_id") or model_id
    except Exception as e:
        verbose_proxy_logger.debug("Unable to resolve model_id from managed resource ID: %s", str(e))
        return model_id


def get_cache_prediction_deployments(
    *, current_deployment_id: str, candidate_deployment_id: str, llm_router: Router, team_id: str | None
) -> tuple[Deployment, Deployment] | None:
    registry: Final = llm_router.registry()
    current: Final = registry.deployment(current_deployment_id)
    candidate: Final = registry.deployment(candidate_deployment_id)
    if current is None or candidate is None:
        return None
    if any(deployment.model_info.team_id not in (None, team_id) for deployment in (current, candidate)):
        return None
    return current, candidate


def _cache_prediction_model_candidates(
    request_data: Mapping[str, object], llm_router: Router | None, team_id: str | None
) -> tuple[str, ...]:
    current_id: Final = request_data.get("current_deployment_id")
    candidate_id: Final = request_data.get("candidate_deployment_id")
    if llm_router is None or not isinstance(current_id, str) or not isinstance(candidate_id, str):
        return ()
    deployments: Final = get_cache_prediction_deployments(
        current_deployment_id=current_id, candidate_deployment_id=candidate_id, llm_router=llm_router, team_id=team_id
    )
    return tuple(deployment.model_name for deployment in deployments) if deployments is not None else ()


def _extract_model_candidates_from_request(
    request_data: Mapping[str, object],
    route: str,
    request_headers: Mapping[str, object] | None = None,
    request_query_params: Mapping[str, object] | None = None,
    llm_router: Router | None = None,
    team_id: str | None = None,
) -> list[str]:
    if route.rstrip("/") in ("/laya/v1/systemone", "/bespoke/v1/systemone"):
        from litellm.llms.oss_decision import validate_oss_model

        provider: Final = "bespoke" if route.startswith("/bespoke/") else "laya"
        try:
            decision_request: Final = TypeAdapter(Mapping[str, object]).validate_python(request_data)
            decision_model: Final = validate_oss_model(provider, decision_request.get("model"))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _dedupe_model_candidates((f"{provider}/{decision_model}",))
    if RouteChecks.is_builtin_eu_jev_decision_route(route=route):
        from litellm.llms.eu_jev.common_utils import eu_jev_registry_model

        requested_model: Final = TypeAdapter(Mapping[str, object]).validate_python(request_data).get("model")
        if requested_model is not None and not isinstance(requested_model, str):
            raise HTTPException(status_code=400, detail="eu_jev model must be a string")
        return [f"eu_jev/{eu_jev_registry_model(requested_model)}"]
    if route == "/cost/predict-cache":
        prediction_models: Final = _cache_prediction_model_candidates(request_data, llm_router, team_id)  # pyright: ignore[reportUnknownArgumentType]  # the typed reader validates each deployment ID from this legacy payload
        return _dedupe_model_candidates(prediction_models)
    candidates: Final[list[str]] = []
    uses_model_routing_sources: Final = _route_uses_model_routing_sources(route=route)
    uses_header_or_query_model_sources: Final = _route_matches_any_marker(
        route=route, markers=_MODEL_ROUTING_HEADER_OR_QUERY_ROUTE_MARKERS
    )
    uses_query_target_model_sources: Final = _route_matches_any_marker(
        route=route, markers=_MODEL_ROUTING_QUERY_TARGET_MODEL_ROUTE_MARKERS
    )
    uses_body_target_model_sources: Final = _route_matches_any_marker(
        route=route, markers=_MODEL_ROUTING_BODY_TARGET_MODEL_ROUTE_MARKERS
    )
    uses_completion_model_sources: Final = _route_matches_any_marker(
        route=route, markers=_MODEL_ROUTING_COMPLETION_MODEL_ROUTE_MARKERS
    )
    selects_by_interaction_id: Final = _route_matches_any_marker(route=route, markers=_INTERACTION_BY_ID_ROUTE_MARKERS)

    body_model: Final = request_data.get("model")
    _append_model_candidates(
        candidates,
        _group_of_deployment_selector(body_model, llm_router)
        if selects_by_interaction_id and isinstance(body_model, str)
        else body_model,
    )
    if uses_body_target_model_sources or not body_model:
        _append_model_candidates(candidates, request_data.get("target_model_names"))
    if _route_matches_any_marker(route=route, markers=_MODEL_ROUTING_SESSION_MODEL_ROUTE_MARKERS):
        session: Final = request_data.get("session")
        if isinstance(session, Mapping):
            _append_model_candidates(candidates, session.get("model"))
    completion: Final = request_data.get("completion")
    if uses_completion_model_sources and isinstance(completion, Mapping):
        _append_model_candidates(candidates, completion.get("model"))

    if uses_model_routing_sources:
        if uses_header_or_query_model_sources:
            for selector in (
                _get_case_insensitive_mapping_value(request_query_params, "model"),
                _get_case_insensitive_mapping_value(request_headers, MODEL_ROUTING_HEADER_NAME),
            ):
                _append_model_candidates(
                    candidates,
                    _group_of_deployment_selector(selector, llm_router) if selects_by_interaction_id else selector,
                )
        if uses_query_target_model_sources:
            _append_model_candidates(
                candidates,
                _get_case_insensitive_mapping_value(request_query_params, "target_model_names"),
            )

        for field in _MODEL_ROUTING_ID_FIELDS:
            _append_model_candidates(
                candidates,
                _extract_models_from_managed_resource_id(
                    request_data.get(field),
                    resource_id_field=field,
                    llm_router=llm_router,
                ),
            )

    return _dedupe_model_candidates(candidates)


def _format_model_candidates(
    candidates: list[str],
) -> str | list[str] | None:
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    return candidates


def request_dispatched_to_pass_through_endpoint(request: Request | None) -> bool:
    """Whether FastAPI resolved this request to a user-defined pass-through handler.

    Reads the marker set by ``create_pass_through_route`` off the dispatched endpoint
    (``request.scope["endpoint"]``). Because routing has already run by the time auth
    dependencies execute, this reflects the handler that actually serves the request:
    an exact-path collision or a built-in that is not a ``/<prefix>/{name:path}``
    catch-all still resolves to the built-in handler, which carries no marker. A
    configured route shadowed by such a catch-all is dispatched ahead of it unless
    ``LITELLM_BUILTIN_PASS_THROUGH_ROUTES_FIRST`` is set.
    """
    return _dispatched_endpoint_carries(request, LITELLM_PASS_THROUGH_ENDPOINT_MARKER)


def request_dispatched_to_url_pass_through_endpoint(request: Request | None) -> bool:
    return _dispatched_endpoint_carries(request, LITELLM_URL_PASS_THROUGH_ENDPOINT_MARKER)


def _dispatched_endpoint_carries(request: Request | None, marker: str) -> bool:
    if request is None:
        return False
    scope: Final = getattr(request, "scope", None)
    if not isinstance(scope, dict):
        return False
    endpoint: Final = scope.get("endpoint")
    # Identity check against True (not truthiness): the marker is set to the literal
    # True, and this keeps a spec'd Mock request (whose attribute access yields truthy
    # child mocks) from being misread as a pass-through dispatch.
    return getattr(endpoint, marker, False) is True


def request_dispatched_to_provider_pass_through(request: Request) -> bool:
    """Built-in provider pass-through handlers (``/anthropic/{endpoint:path}``, ...) bind ``endpoint``."""
    return "endpoint" in request.path_params


def get_model_from_request(
    request_data: Mapping[str, object],
    route: str,
    request_headers: Mapping[str, object] | None = None,
    request_query_params: Mapping[str, object] | None = None,
    llm_router: Router | None = None,
    request: Request | None = None,
    team_id: str | None = None,
    path_params: Mapping[str, object] | None = None,
) -> str | list[str] | None:
    """Resolve the model(s) a request targets, for model-access and budget checks.

    Returns ``None`` when the request was dispatched to a user-defined pass-through
    endpoint: its body is forwarded verbatim to the configured upstream, so a
    ``model`` field there names an upstream model, not a LiteLLM-managed one, and
    enforcing key/team model allowlists against it would reject valid requests. The
    check reads the FastAPI-resolved endpoint (``request.scope["endpoint"]``), not the
    request path, so only a dispatched configured handler suppresses model-access
    checks: exact-path collisions and built-ins that are not ``/<prefix>/{name:path}``
    catch-alls still resolve to the built-in handler, which carries no marker. A
    configured route shadowed by such a catch-all is dispatched ahead of it unless
    ``LITELLM_BUILTIN_PASS_THROUGH_ROUTES_FIRST`` is set. Built-in provider passthrough
    routes (``/vertex_ai``, ``/gemini``, ...) are separate handlers and keep model enforcement.
    """
    if request_dispatched_to_pass_through_endpoint(request):
        return None
    if route in LiteLLMRoutes.compliance_check_routes.value:
        return None

    handler_request_data: Final = _MODEL_REQUEST_DATA.validate_python(request_data)
    handler_path_params: Final = read_request_path_params(request) if request is not None else path_params
    handler_model: Final = _handler_selected_model(route, handler_request_data, handler_path_params)
    url_model: Final = (
        dispatched_url_model(request, cast(object, request_data.get("model")))  # cast-ok: request_data is a bare dict
        if request is not None
        else None
    )
    if handler_model is not None:
        if url_model is None:
            return handler_model
        if handler_model == url_model.name:
            return url_model.target
        return _format_model_candidates(
            _dedupe_model_candidates((*_model_candidates(handler_model), *_model_candidates(url_model.target)))
        )

    candidates: Final = _extract_model_candidates_from_request(
        request_data=request_data,
        route=route,
        request_headers=request_headers,
        request_query_params=request_query_params,
        llm_router=llm_router,
        team_id=team_id,
    )
    model = _format_model_candidates(candidates)
    if request is not None and url_model is not None:
        model = _format_model_candidates(  # rebind-ok: adds the URL model
            _dedupe_model_candidates((*_model_candidates(model), *_model_candidates(url_model.target)))
        )
    elif model is None:
        model = _model_from_route_path(route)

    if route.lower().startswith("/bedrock"):
        bedrock_model: Final = _model_from_bedrock_route(route)
        return model if bedrock_model is None else bedrock_model

    if route.lower().startswith(("/azure/", "/azure_ai/")):
        azure_model: Final = _router_model_from_azure_route(route, llm_router)
        if azure_model is not None:
            return azure_model
        deployment: Final = _router_model_in_azure_deployment_segment(route, llm_router)
        return model if deployment is None else deployment

    if route.lower().startswith("/nvidia_nim/"):
        nvidia_nim_model: Final = (
            nvidia_nim_model_group_in_path(route, llm_router.registry().deployments()) if llm_router else None
        )
        return model if nvidia_nim_model is None else nvidia_nim_model

    if route.startswith("/watsonx/"):
        return watsonx_pass_through_model_group(
            select_watsonx_pass_through_deployment(
                llm_router,
                request_data,
                request_query_params or {},
                route.removeprefix("/watsonx/"),
                with_named_credential,
                watsonx_pass_through_key_allowed_model_group(request),
            )
        )

    return model


WATSONX_PASS_THROUGH_KEY_ALLOWED_MODEL_GROUP: Final = "litellm.watsonx_pass_through_key_allowed_model_group"
WATSONX_PASS_THROUGH_MODEL_BUDGETS_PENDING: Final = "litellm.watsonx_pass_through_model_budgets_pending"


def watsonx_pass_through_key_allowed_model_group(request: Request | None) -> str | None:
    """The model group the key check chose for this request among equally matching watsonx deployments,
    when the key is not allowed the first of them. Auth and the handler both read it, so they check and
    use the same deployment.
    """
    if request is None:
        return None
    chosen: Final[object] = request.scope.get(WATSONX_PASS_THROUGH_KEY_ALLOWED_MODEL_GROUP)
    return chosen if isinstance(chosen, str) else None


def watsonx_pass_through_other_equal_model_groups(
    request_data: Mapping[str, object], route: str, request: Request | None, llm_router: Router | None
) -> tuple[str, ...]:
    """The model groups that match a `/watsonx` request as well as the first pick, without that pick."""
    if request is None or not route.startswith("/watsonx/"):
        return ()
    return watsonx_pass_through_equal_model_groups(
        llm_router,
        request_data,
        request.query_params,
        route.removeprefix("/watsonx/"),
        with_named_credential,
    )[1:]


_HandlerModelKind: TypeAlias = Literal["completion", "image_generation", "image_edit", "path"]
_MODEL_REQUEST_DATA: Final = TypeAdapter(Mapping[str, object])
_HANDLER_MODEL_ROUTES: Final[tuple[tuple[re.Pattern[str], str, _HandlerModelKind], ...]] = (
    (
        re.compile(r"^(?:/v1beta|/v1)?/models/(.*):(?:generateContent|streamGenerateContent)$"),
        "model_name",
        "completion",
    ),
    (re.compile(r"^(?:/v1beta|/v1)?/models/(.*):countTokens$"), "model_name", "path"),
    (re.compile(r"^/openai/deployments/(.+)/images/generations$"), "model", "image_generation"),
    (re.compile(r"^/openai/deployments/(.+)/images/edits$"), "model", "image_edit"),
)


GOOGLE_NATIVE_MODEL_PATH_PARAM: Final = "model_name"
_GOOGLE_NATIVE_MODEL_ROUTE: Final = re.compile(
    r"^(?:/v1beta|/v1)?/models/.*:(?:generateContent|streamGenerateContent|countTokens)$"
)


def is_google_native_model_route(route: str) -> bool:
    return _GOOGLE_NATIVE_MODEL_ROUTE.match(route) is not None


def google_native_path_model(request: Request, route: str) -> str | None:
    if not is_google_native_model_route(route):
        return None
    model: Final = (read_request_path_params(request) or {}).get(GOOGLE_NATIVE_MODEL_PATH_PARAM)
    return model if isinstance(model, str) and model else None


def _handler_selected_model(
    route: str, request_data: Mapping[str, object], path_params: Mapping[str, object] | None
) -> str | None:
    selection: Final[tuple[re.Match[str], str, _HandlerModelKind] | None] = next(
        ((match, name, kind) for pattern, name, kind in _HANDLER_MODEL_ROUTES if (match := pattern.match(route))),
        None,
    )
    if selection is None:
        return None
    from litellm.proxy.proxy_server import general_settings_view, user_model_view

    route_match, path_param_name, kind = selection
    route_model: Final = route_match.group(1)
    path_model: Final = path_params.get(path_param_name) if path_params is not None else None
    model: Final = resolve_inference_model(
        request_data.get("model"),
        general_settings_view(),
        user_model_view(),
        path_model if isinstance(path_model, str) and path_model else route_model,
        kind=kind,
    )
    return model if isinstance(model, str) and model else route_model or None


def _model_from_route_path(route: str) -> str | None:
    """
    Google generateContent-style routes allow "/" inside the model id, e.g.
    /v1beta/models/bedrock/claude-sonnet-3.7:generateContent
    """
    azure_deployment: Final = re.match(r"/openai/deployments/([^/]+)", route)
    if azure_deployment:
        return azure_deployment.group(1)
    if route.lower().startswith("/vertex"):
        vertex_model: Final = re.search(r"/models/([^:]+)", route)
        return vertex_model.group(1) if vertex_model else None
    gemini_v1_model: Final = GEMINI_V1_ACTION_ROUTE.match(route)
    if gemini_v1_model:
        return gemini_v1_model.group(1) or None
    google_model: Final = re.search(r"/(?:v1beta|beta)/models/(.+):[A-Za-z]+$", route) or re.search(
        r"^/models/(.+):[A-Za-z]+$", route
    )
    return google_model.group(1) if google_model else None


def _router_model_from_azure_route(route: str, llm_router: Router | None) -> str | None:
    if llm_router is None:
        return None
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import is_azure_router_model_group

    endpoint: Final = re.sub(r"^/azure(?:_ai)?/", "", route, flags=re.IGNORECASE)
    return azure_router_model_in_endpoint(
        endpoint, frozenset(part for part in endpoint.split("/") if is_azure_router_model_group(llm_router, part))
    )


def _router_model_in_azure_deployment_segment(route: str, llm_router: Router | None) -> str | None:
    match: Final = AZURE_DEPLOYMENT_SEGMENT.search(route)
    if llm_router is None or match is None:
        return None
    return match.group(1) if match.group(1) in llm_router.registry().names() else None


def _model_from_bedrock_route(route: str) -> str | None:
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        extract_model_from_bedrock_endpoint,
        is_bedrock_count_tokens_endpoint,
    )

    bedrock_endpoint: Final = re.sub(r"^/bedrock/", "", route, flags=re.IGNORECASE)
    if is_bedrock_count_tokens_endpoint(bedrock_endpoint):
        return None
    try:
        return extract_model_from_bedrock_endpoint(bedrock_endpoint)
    except ValueError:
        return None


def abbreviate_api_key(api_key: str) -> str:
    if len(api_key) < MINIMUM_CUSTOM_KEY_LENGTH:
        return "sk-..."
    return f"sk-...{api_key[-4:]}"


_TEAM_METADATA: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])
_MODELS_COUNTING_CACHED_TOKENS: Final[TypeAdapter[Mapping[str, bool]]] = TypeAdapter(Mapping[str, bool])


def team_models_counting_cached_tokens(team_metadata: object) -> Mapping[str, bool]:
    """The team's ``model_tpm_limit_counts_cached_tokens`` setting, empty when unset or malformed."""
    try:
        metadata: Final = _TEAM_METADATA.validate_python(team_metadata or {})
        return _MODELS_COUNTING_CACHED_TOKENS.validate_python(
            metadata.get("model_tpm_limit_counts_cached_tokens") or {}, strict=True
        )
    except ValidationError:
        return MappingProxyType({})
