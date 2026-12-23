import reprlib
from collections.abc import Mapping
from dataclasses import dataclass, fields
from types import MappingProxyType
from typing import Final, cast

from pydantic import TypeAdapter, ValidationError

from litellm.constants import CONTROL_OPTIONS_KEY, SESSION_ID_FROM_TRACE_ID_PARAM_KEY
from litellm.litellm_core_utils.core_helpers import SupportsGet, normalize_drop_params, require_get
from litellm.llms.openai.data_residency import infer_openai_data_residency
from litellm.types.litellm_params import MAX_CONTROL_INT_DIGITS, ControlOptions
from litellm.types.router import CustomPricingLiteLLMParams
from litellm.types.utils import provider_oauth_litellm_params
from litellm.types.workload_identity import ANTHROPIC_WIF_KWARGS_KEYS, OPENAI_WIF_KWARGS_KEYS

AWS_CREDENTIAL_KWARGS_KEYS: Final = frozenset(
    {
        "aws_region_name",
        "aws_access_key_id",
        "aws_secret_access_key",
        "aws_session_token",
        "aws_session_name",
        "aws_profile_name",
        "aws_role_name",
        "aws_web_identity_token",
        "aws_sts_endpoint",
        "aws_external_id",
        "aws_session_tags",
        "aws_bedrock_runtime_endpoint",
        "aws_bedrock_control_plane_endpoint",
        "aws_bedrock_project_id",
    }
)


def with_aws_signing_fallbacks(
    optional_params: Mapping[str, object], litellm_params: Mapping[str, object]
) -> Mapping[str, object]:
    """``optional_params`` with each AWS credential kwarg and the caller metadata it leaves unset taken from
    ``litellm_params``, the view an AWS request is addressed and signed from."""
    return MappingProxyType(
        {
            **optional_params,
            **{
                key: litellm_params[key]
                for key in (*AWS_CREDENTIAL_KWARGS_KEYS, "metadata", "litellm_metadata")
                if optional_params.get(key) is None and litellm_params.get(key) is not None
            },
        }
    )


PROVIDER_AFFINITY_HEADER_KWARG_KEY: Final = "provider_affinity_header"
AGENTIC_LOOP_TOOL_CHOICE_KEY: Final = "_agentic_loop_tool_choice"
AGENTIC_LOOP_CONTROL_KWARGS_KEYS: Final = frozenset(
    {"_agentic_loop_depth", "_agentic_loop_fingerprints", "max_agentic_loops", AGENTIC_LOOP_TOOL_CHOICE_KEY}
)
OAUTH_TOKEN_EXCHANGE_KWARGS_KEYS: Final = frozenset(
    {
        "token_exchange_endpoint",
        "token_exchange_profile",
        "token_exchange_scope",
        "token_exchange_audience",
    }
)

# Pre-define optional kwargs keys as frozenset for O(1) lookups
# These are extracted from kwargs only if present, avoiding unnecessary .get() calls
OPTIONAL_KWARGS_KEYS: Final = (
    frozenset(
        {
            "azure_ad_token",
            "tenant_id",
            "client_id",
            "client_secret",
            "azure_username",
            "azure_password",
            "azure_scope",
            "timeout",
            "client_side_timeout",
            "client_side_stream_ttft_timeout",
            "stream_ttft_timeout",
            "keepalive_timeout",
            "gcs_bucket_name",
            "bucket_name",
            "s3_bucket_name",
            "s3_output_bucket_name",
            "stored_s3_bucket_name",
            "allow_legacy_cloud_file_ids",
            "s3_endpoint_url",
            "s3_region_name",
            "s3_access_key_id",
            "s3_secret_access_key",
            "vertex_credentials",
            "vertex_project",
            "vertex_location",
            "vertex_ai_project",
            "vertex_ai_location",
            "vertex_ai_credentials",
            "gigachat_scope",
            "gigachat_auth_url",
            "gigachat_access_token",
            "tpm",
            "rpm",
            "itpm",
            "otpm",
            "tpd",
            "rpd",
            "daily_reset_time",
            "tpm_counts_cached_tokens",
            "use_xai_oauth",
            "chatgpt_auth_file",
            "anthropic_auth_type",
            "github_copilot_auth_type",
            "litellm_credential_name",
            "github_copilot_host",
            "github_copilot_app_id",
            "github_copilot_app_installation_id",
            "github_copilot_app_private_key_ref",
            "github_copilot_user_session",
            "fireworks_forward_user_id",
            "thought_signature_in_tool_call_id",
            "responses_api_version",
            "allowed_openai_params",
            PROVIDER_AFFINITY_HEADER_KWARG_KEY,
        }
    )
    | AWS_CREDENTIAL_KWARGS_KEYS
    | ANTHROPIC_WIF_KWARGS_KEYS
    | OPENAI_WIF_KWARGS_KEYS
    | OAUTH_TOKEN_EXCHANGE_KWARGS_KEYS
    | frozenset(provider_oauth_litellm_params)
    | AGENTIC_LOOP_CONTROL_KWARGS_KEYS
    | frozenset(CustomPricingLiteLLMParams.model_fields)
)

# Backward-compatible alias for existing imports/tests.
_OPTIONAL_KWARGS_KEYS: Final = OPTIONAL_KWARGS_KEYS

SUPPLEMENTAL_KWARGS_KEYS: Final = OPTIONAL_KWARGS_KEYS | {"provider_specific_header", "extra_headers"}

_CONTROL_OPTIONS: Final = TypeAdapter(ControlOptions)
_CONTROL_OPTION_NAMES: Final = tuple(field.name for field in fields(ControlOptions))
_MAX_SHOWN_INT_BITS: Final = 64
_EXPECTED: Final = MappingProxyType(
    {
        "stream_chunk_size": f"expected a positive integer of at most {MAX_CONTROL_INT_DIGITS} digits",
        "fake_stream": "expected true or false",
    }
)


class _BoundedRepr(reprlib.Repr):
    def repr_int(self, x: int, level: int) -> str:
        if x.bit_length() > _MAX_SHOWN_INT_BITS:
            return f"<int of {x.bit_length()} bits>"
        return super().repr_int(x, level)


_BOUNDED_REPR: Final = _BoundedRepr()


@dataclass(frozen=True, slots=True)
class InvalidControlOption:
    param: str
    message: str


def parse_control_options(kwargs: Mapping[str, object]) -> ControlOptions | InvalidControlOption:
    given: Final = {name: kwargs[name] for name in _CONTROL_OPTION_NAMES if name in kwargs}
    try:
        return _CONTROL_OPTIONS.validate_python(given)
    except ValidationError as e:
        param: Final = str(e.errors(include_url=False)[0]["loc"][0])
        return InvalidControlOption(
            param=param, message=f"Invalid {param}={_BOUNDED_REPR.repr(given[param])}: {_EXPECTED[param]}"
        )


def valid_control_options(kwargs: Mapping[str, object]) -> ControlOptions:
    valid: Final = {
        name: kwargs[name]
        for name in _CONTROL_OPTION_NAMES
        if name in kwargs and isinstance(parse_control_options({name: kwargs[name]}), ControlOptions)
    }
    return _CONTROL_OPTIONS.validate_python(valid)


def stored_control_options(litellm_params: Mapping[str, object]) -> ControlOptions:
    control: Final = litellm_params.get(CONTROL_OPTIONS_KEY)
    return control if isinstance(control, ControlOptions) else ControlOptions()


def with_control_options(litellm_params: Mapping[str, object], control: ControlOptions) -> dict[str, object]:
    if control == ControlOptions():
        return dict(litellm_params)
    return {**litellm_params, CONTROL_OPTIONS_KEY: control}


def get_base_model_from_litellm_call_metadata(
    metadata: SupportsGet | None,
) -> str | None:
    if metadata is None:
        return None
    model_info: Final = metadata.get("model_info")
    if not model_info:
        return None
    base_model: Final = cast(  # cast-ok: model metadata is caller-provided and preserves its mapping shape
        Mapping[str, object], model_info
    ).get("base_model")
    return base_model if isinstance(base_model, str) else None


_get_base_model_from_litellm_call_metadata = get_base_model_from_litellm_call_metadata


def get_litellm_params(
    api_key: object = None,
    force_timeout: object = 600,
    azure: object = False,
    logger_fn: object = None,
    verbose: object = False,
    hugging_face: object = False,
    replicate: object = False,
    together_ai: object = False,
    custom_llm_provider: object = None,
    api_base: object = None,
    litellm_call_id: object = None,
    model_alias_map: object = None,
    completion_call_id: object = None,
    metadata: object = None,
    model_info: object = None,
    proxy_server_request: object = None,
    acompletion: object = None,
    aembedding: object = None,
    allm_passthrough_route: object = None,
    preset_cache_key: object = None,
    no_log: object = None,
    cost_per_second: object = None,
    input_cost_per_second: object = None,
    input_cost_per_token: object = None,
    output_cost_per_token: object = None,
    output_cost_per_second: object = None,
    cost_per_query: object = None,
    cooldown_time: object = None,
    text_completion: object = None,
    azure_ad_token_provider: object = None,
    user_continue_message: object = None,
    base_model: object = None,
    litellm_trace_id: object = None,
    litellm_session_id: object = None,
    hf_model_name: object = None,
    custom_prompt_dict: object = None,
    litellm_metadata: object = None,
    disable_add_transform_inline_image_block: object = None,
    drop_params: object = None,
    prompt_id: object = None,
    prompt_variables: object = None,
    async_call: object = None,
    ssl_verify: object = None,
    merge_reasoning_content_in_choices: object = None,
    use_litellm_proxy: object = None,
    api_version: object = None,
    max_retries: object = None,
    litellm_request_debug: object = None,
    **kwargs: object,
) -> dict:
    _litellm_metadata_dict: Final = litellm_metadata if isinstance(litellm_metadata, dict) else None
    resolved_metadata: Final = _litellm_metadata_dict.copy() if not metadata and _litellm_metadata_dict else metadata

    # Derive litellm_session_id / litellm_trace_id from metadata when not provided (call chaining)
    _meta: Final = require_get(resolved_metadata or {})
    session_id_from_trace_id: Final = (
        litellm_session_id is None and not _meta.get("session_id") and bool(_meta.get("trace_id"))
    )
    if litellm_session_id is None:
        litellm_session_id = _meta.get("session_id") or _meta.get("trace_id")
    if litellm_trace_id is None:
        litellm_trace_id = _meta.get("trace_id") or _meta.get("session_id")

    data_residency: Final[str | None] = infer_openai_data_residency(custom_llm_provider, api_base)

    # Build base dict with explicit parameters (always included)
    litellm_params: Final = {
        "acompletion": acompletion,
        "allm_passthrough_route": allm_passthrough_route,
        "api_key": api_key,
        "force_timeout": force_timeout,
        "logger_fn": logger_fn,
        "verbose": verbose,
        "custom_llm_provider": custom_llm_provider,
        "api_base": api_base,
        "data_residency": data_residency,
        "litellm_call_id": litellm_call_id,
        "model_alias_map": model_alias_map,
        "completion_call_id": completion_call_id,
        "aembedding": aembedding,
        "metadata": resolved_metadata,
        "model_info": model_info,
        "proxy_server_request": proxy_server_request,
        "preset_cache_key": preset_cache_key,
        "no-log": no_log or kwargs.get("no-log"),
        "stream_response": {},  # litellm_call_id: ModelResponse Dict
        "cost_per_second": cost_per_second,
        "input_cost_per_token": input_cost_per_token,
        "input_cost_per_second": input_cost_per_second,
        "output_cost_per_token": output_cost_per_token,
        "output_cost_per_second": output_cost_per_second,
        "cost_per_query": cost_per_query,
        "cooldown_time": cooldown_time,
        "text_completion": text_completion,
        "azure_ad_token_provider": azure_ad_token_provider,
        "user_continue_message": user_continue_message,
        "base_model": base_model
        or (get_base_model_from_litellm_call_metadata(metadata=require_get(metadata)) if metadata else None),
        "litellm_trace_id": litellm_trace_id,
        "litellm_session_id": litellm_session_id,
        **({SESSION_ID_FROM_TRACE_ID_PARAM_KEY: True} if session_id_from_trace_id else {}),
        "hf_model_name": hf_model_name,
        "custom_prompt_dict": custom_prompt_dict,
        "litellm_metadata": litellm_metadata,
        "disable_add_transform_inline_image_block": disable_add_transform_inline_image_block,
        "drop_params": normalize_drop_params(drop_params, best_effort=kwargs.get("best_effort")),
        "prompt_id": prompt_id,
        "prompt_variables": prompt_variables,
        "async_call": async_call,
        "ssl_verify": ssl_verify,
        "merge_reasoning_content_in_choices": merge_reasoning_content_in_choices,
        "api_version": api_version,
        "max_retries": max_retries,
        "use_litellm_proxy": use_litellm_proxy,
        "litellm_request_debug": litellm_request_debug,
    }

    # Sparse extraction: only add kwargs keys that are actually present
    if kwargs:
        for key in OPTIONAL_KWARGS_KEYS:
            if key in kwargs:
                litellm_params[key] = kwargs[key]

    return litellm_params
