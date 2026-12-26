from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from pydantic import TypeAdapter

import litellm
from litellm.litellm_core_utils.core_helpers import drops_unsupported_params
from litellm.litellm_core_utils.exception_mapping_utils import is_aws_credential_error
from litellm.llms.base_llm.ocr.transformation import PROVIDER_NATIVE_RESPONSE_KEY, OCRResponse
from litellm.rust_bridge import _rust, failures
from litellm.rust_bridge.failures import UpstreamFailure
from litellm.rust_bridge.public_call import optional_str
from litellm.types.llms.bedrock import AwsAuthParams

__all__ = ("UpstreamFailure", "drops_unsupported_params", "map_failure", "response")

_RESPONSE_ADAPTER: Final = TypeAdapter(dict[str, object])
_AWS_CREDENTIAL_FAILURE: Final = "ocr_aws_credential_failure"
_MISSING_AWS_PROFILE: Final = "ocr_missing_aws_profile"
_TEXTRACT_SIGNING_NAME: Final = "textract"
_UNSENT_TEXTRACT_URL: Final = "https://textract.amazonaws.com/"


def response(value: Mapping[str, object]) -> OCRResponse:
    provider_native_response: Final = value.get(PROVIDER_NATIVE_RESPONSE_KEY)
    normalized: Final = OCRResponse.model_validate(
        MappingProxyType({key: item for key, item in value.items() if key != PROVIDER_NATIVE_RESPONSE_KEY})
    )
    if isinstance(provider_native_response, Mapping):
        normalized.set_provider_native_response(_RESPONSE_ADAPTER.validate_python(provider_native_response))
    return normalized


def map_failure(error: Exception, request: Mapping[str, object], request_provider: str) -> Exception:
    if getattr(error, "ocr_request_format_error", False):
        return litellm.UnsupportedParamsError(
            message=f"Invalid `req_format`: {request.get('req_format')!r}. Expected 'native' or 'litellm'.",
            model=str(request["model"]).removeprefix(f"{request_provider}/"),
            llm_provider=request_provider,
        )
    if isinstance(error, _rust.RustDocumentFetchError):
        fetch_error: Final = litellm.DocumentFetchError(
            message=str(error),
            model=str(request["model"]).removeprefix(f"{request_provider}/"),
            llm_provider=request_provider,
        )
        fetch_error.__context__ = error
        return failures.map_failure(fetch_error, str(request["model"]), request_provider, request)
    credential_failure: Final = _aws_credential_failure(error, request)
    if credential_failure is not None:
        return failures.map_failure(credential_failure, str(request["model"]), request_provider, request)
    return failures.map_native_failure(
        error, str(request["model"]), request_provider, request, optional_str(request.get("api_base"))
    )


def _aws_credential_failure(error: Exception, request: Mapping[str, object]) -> Exception | None:
    from litellm.llms.bedrock.base_aws_llm import AwsAuthError

    kind: Final = optional_str(getattr(error, _AWS_CREDENTIAL_FAILURE, None))
    if kind is None:
        return None
    failure: Final = _python_signing_failure(kind, optional_str(getattr(error, _MISSING_AWS_PROFILE, None)), request)
    if isinstance(failure, AwsAuthError) or (failure is not None and is_aws_credential_error(failure)):
        return failure
    return None


def _python_signing_failure(kind: str, profile: str | None, request: Mapping[str, object]) -> Exception | None:
    from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM, sign_aws_json_post

    try:
        known: Final = failures.aws_signing_failure(kind, profile)
        if known is not None:
            return known
        region: Final = optional_str(request.get("aws_region_name"))
        auth_params: Final = AwsAuthParams.model_validate(request)
        sign_aws_json_post(
            lambda: BaseAWSLLM().resolve_credentials(auth_params, region),
            _TEXTRACT_SIGNING_NAME,
            region,
            _UNSENT_TEXTRACT_URL,
            "{}",
            {},
        )
    except Exception as python_failure:  # noqa: BLE001  # the exception Python's AWS signing raises is the answer
        return python_failure
    return None
