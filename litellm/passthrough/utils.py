from collections.abc import Mapping
from typing import Final
from urllib.parse import parse_qs

import httpx

from litellm._logging import verbose_logger
from litellm.constants import PASS_THROUGH_HEADER_PREFIX
from litellm.litellm_core_utils.aws_partition import contains_aws_arn
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.get_provider_specific_headers import (
    ANTHROPIC_USER_PROFILE_ID_PROVIDERS,
    takes_anthropic_user_profile_id,
)
from litellm.types.llms.anthropic import ANTHROPIC_USER_PROFILE_ID_HEADER
from litellm.types.utils import LlmProviders

# Headers that must not be overwritten via the x-pass- forwarding mechanism.
# Includes standard credential/auth headers and protocol-level headers that
# affect routing or message framing.
_PASS_THROUGH_PROTECTED_HEADERS: Final[frozenset[str]] = frozenset(
    {
        "authorization",
        "api-key",
        "x-api-key",
        "x-goog-api-key",
        "ocp-apim-subscription-key",
        "host",
        "content-length",
        "accept-encoding",
    }
)

# Header name prefix used to block AWS SigV4 signing headers from being overridden.
_PASS_THROUGH_PROTECTED_HEADER_PREFIXES: Final[tuple[str, ...]] = ("x-amz-",)


def _is_forwarded_pass_through_header(header_name: str) -> bool:
    if not header_name.lower().startswith(PASS_THROUGH_HEADER_PREFIX):
        return False
    forwarded_name: Final = header_name[len(PASS_THROUGH_HEADER_PREFIX) :].lower()
    return forwarded_name not in _PASS_THROUGH_PROTECTED_HEADERS and not any(
        forwarded_name.startswith(prefix) for prefix in _PASS_THROUGH_PROTECTED_HEADER_PREFIXES
    )


_PASS_THROUGH_PROFILE_HEADER: Final = PASS_THROUGH_HEADER_PREFIX + ANTHROPIC_USER_PROFILE_ID_HEADER


def with_pinned_pass_through_profile_id(
    request_headers: Mapping[str, str],
    custom_llm_provider: str,
    model: str,
    base_model: str | None,
    pinned_profile_id: str | None,
) -> Mapping[str, str]:
    if (
        pinned_profile_id is None
        or custom_llm_provider not in ANTHROPIC_USER_PROFILE_ID_PROVIDERS
        or not takes_anthropic_user_profile_id(model, custom_llm_provider, base_model)
    ):
        return request_headers
    return {
        **{name: value for name, value in request_headers.items() if name.lower() != _PASS_THROUGH_PROFILE_HEADER},
        _PASS_THROUGH_PROFILE_HEADER: pinned_profile_id,
    }


def _without_user_profile_id(request_body: Mapping[str, object]) -> Mapping[str, object]:
    model_fields: Final = as_str_mapping(request_body.get("additionalModelRequestFields"))
    return {
        **{name: value for name, value in request_body.items() if name != "user_profile_id"},
        **(
            {}
            if model_fields is None
            else {
                "additionalModelRequestFields": {
                    name: value for name, value in model_fields.items() if name != "user_profile_id"
                }
            }
        ),
    }


def with_pinned_bedrock_runtime_profile_id(
    request_body: Mapping[str, object], endpoint: str, model: str, base_model: str | None, pinned_profile_id: str
) -> Mapping[str, object]:
    without_caller_profile: Final = _without_user_profile_id(request_body)
    if not takes_anthropic_user_profile_id(model, LlmProviders.BEDROCK.value, base_model):
        return without_caller_profile
    if endpoint.rsplit("/", 1)[-1] not in ("converse", "converse-stream"):
        return {**without_caller_profile, "user_profile_id": pinned_profile_id}
    model_fields: Final = as_str_mapping(without_caller_profile.get("additionalModelRequestFields")) or {}
    return {
        **without_caller_profile,
        "additionalModelRequestFields": {**model_fields, "user_profile_id": pinned_profile_id},
    }


def _client_header_text(value: str) -> str:
    try:
        return value.encode("latin-1").decode("utf-8")
    except UnicodeError:
        return value


class BasePassthroughUtils:
    @staticmethod
    def get_merged_query_parameters(
        existing_url: httpx.URL,
        request_query_params: Mapping[str, str | list[str]],
        default_query_params: dict[str, str | list[str]] | None = None,
    ) -> dict[str, str | list[str]]:
        # Get the existing query params from the target URL
        existing_query_string: Final = existing_url.query.decode("utf-8")
        existing_query_params: Final = parse_qs(existing_query_string)

        # parse_qs returns a dict where each value is a list, so let's flatten it
        updated_existing_query_params: Final = {k: v[0] if len(v) == 1 else v for k, v in existing_query_params.items()}

        return {**(default_query_params or {}), **updated_existing_query_params, **request_query_params}

    @staticmethod
    def client_header_text(request_headers: Mapping[str, str]) -> Mapping[str, str]:
        """Re-read header values an ASGI server decoded as latin-1 as the UTF-8 text the client sent, keeping
        values that are not valid UTF-8 as latin-1 text."""
        return {name: _client_header_text(value) for name, value in request_headers.items()}

    @staticmethod
    def pass_through_prefixed_headers(request_headers: Mapping[str, str]) -> Mapping[str, str]:
        return {name: value for name, value in request_headers.items() if _is_forwarded_pass_through_header(name)}

    @staticmethod
    def forward_headers_from_request(
        request_headers: dict[str, str],
        headers: dict[str, str],
        forward_headers: bool | None = False,
    ) -> dict[str, str]:
        """
        Helper to forward headers from original request.

        Also handles 'x-pass-' prefixed headers which are always forwarded
        with the prefix stripped, regardless of forward_headers setting.
        e.g., 'x-pass-anthropic-beta: value' becomes 'anthropic-beta: value'
        """
        if forward_headers is True:
            # Header We Should NOT forward
            request_headers.pop("content-length", None)
            request_headers.pop("host", None)
            # accept-encoding must stay client-negotiated: forwarding e.g. "br" when
            # the brotli package is absent relays undecodable bytes to the caller
            request_headers.pop("accept-encoding", None)

            custom_header_names: Final = {header_name.lower() for header_name in headers}
            for header_name in list(request_headers.keys()):
                if header_name.lower() in custom_header_names:
                    request_headers.pop(header_name, None)

            # Combine request headers with custom headers
            headers = {**request_headers, **headers}

        # Process x-pass- prefixed headers (strip prefix and forward)
        # Credential and protocol-level headers are excluded from this mechanism.
        for header_name, header_value in request_headers.items():
            if header_name.lower().startswith(PASS_THROUGH_HEADER_PREFIX):
                if not _is_forwarded_pass_through_header(header_name):
                    verbose_logger.debug(
                        "x-pass- header %s maps to a protected header name; skipping",
                        header_name,
                    )
                    continue
                actual_header_name = header_name[len(PASS_THROUGH_HEADER_PREFIX) :].lower()
                headers[actual_header_name] = header_value

        return headers


class CommonUtils:
    @staticmethod
    def encode_bedrock_runtime_modelid_arn(endpoint: str) -> str:
        """
        Encodes any "/" found in the modelId of an AWS Bedrock Runtime Endpoint when arns are passed in.
        - modelID value can be an ARN which contains slashes that SHOULD NOT be treated as path separators.
        e.g endpoint: /model/<modelId>/invoke
        <modelId> containing arns with slashes need to be encoded from
            arn:aws:bedrock:ap-southeast-1:123456789012:application-inference-profile/abdefg12334 =>
            arn:aws:bedrock:ap-southeast-1:123456789012:application-inference-profile%2Fabdefg12334
        so that it is treated as one part of the path.
        Otherwise, the encoded endpoint will return 500 error when passed to Bedrock endpoint.

        See the apis in https://docs.aws.amazon.com/bedrock/latest/APIReference/API_Operations_Amazon_Bedrock_Runtime.html
        for more details on the regex patterns of modelId which we use in the regex logic below.

        Args:
            endpoint (str): The original endpoint string which may contain ARNs that contain slashes.

        Returns:
            str: The endpoint with properly encoded ARN slashes
        """
        import re

        # Early exit: if no ARN detected, return unchanged
        if not contains_aws_arn(endpoint):
            return endpoint

        # Handle all patterns in one go - more efficient and cleaner
        patterns: Final = [
            # Custom model with 2 slashes (order matters - do this first)
            (r"(custom-model)/([a-z0-9.:-]+)/([a-z0-9]+)", r"\1%2F\2%2F\3"),
            (r"(:custom-model-deployment)/", r"\1%2F"),
            # All other resource types with 1 slash
            (r"(:application-inference-profile)/", r"\1%2F"),
            (r"(:inference-profile)/", r"\1%2F"),
            (r"(:foundation-model)/", r"\1%2F"),
            (r"(:imported-model)/", r"\1%2F"),
            (r"(:provisioned-model)/", r"\1%2F"),
            (r"(:prompt)/", r"\1%2F"),
            (r"(:endpoint)/", r"\1%2F"),
            (r"(:prompt-router)/", r"\1%2F"),
            (r"(:default-prompt-router)/", r"\1%2F"),
        ]

        for pattern, replacement in patterns:
            # Check if pattern exists before applying regex (early exit optimization)
            if re.search(pattern, endpoint):
                endpoint = re.sub(pattern, replacement, endpoint)
                break  # Exit after first match since each ARN has only one resource type

        return endpoint
