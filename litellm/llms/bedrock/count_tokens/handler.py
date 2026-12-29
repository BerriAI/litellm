"""
AWS Bedrock CountTokens API handler.

Simplified handler leveraging existing LiteLLM Bedrock infrastructure.
"""

from collections.abc import Callable, Mapping
from functools import partial
from typing import Any, Final

import httpx
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

import litellm
from litellm._logging import verbose_logger
from litellm.anthropic_beta_headers_manager import abuild_with_beta_headers_config
from litellm.litellm_core_utils.core_helpers import decoded_json_object
from litellm.litellm_core_utils.optional_imports import ensure_optional_import
from litellm.llms.bedrock.base_aws_llm import AwsAuthError, run_aws_signing
from litellm.llms.bedrock.common_utils import BedrockError
from litellm.llms.bedrock.count_tokens.transformation import BedrockCountTokensConfig
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, get_async_httpx_client

_DECODED_JSON: Final = TypeAdapter(object)
_CANNOT_COUNT_MODEL_MESSAGE: Final = "The provided model doesn't support counting tokens."
_SSO_LOGIN_FIX: Final = (
    "Run `aws sso login` for the deployment's aws_profile_name on the proxy host, or set other AWS credentials on "
    "the deployment."
)


class BedrockCountTokensRequestError(BedrockError):
    def __init__(self, problem: str) -> None:
        super().__init__(status_code=400, message=problem)


class _BedrockErrorBody(BaseModel):
    model_config = ConfigDict(frozen=True)

    message: str


def _bedrock_error_message(body: str) -> str | None:
    try:
        return _BedrockErrorBody.model_validate_json(body).message
    except ValidationError:
        return None


def is_caller_refusal(status_code: int, body: str, invalid_request: bool) -> bool:
    return invalid_request or status_code == 429 or _bedrock_error_message(body) == _CANNOT_COUNT_MODEL_MESSAGE


class BedrockCountTokensCredentialsError(BedrockError):
    def __init__(self, status_code: int, problem: str) -> None:
        super().__init__(status_code=status_code, message=problem)


def aws_credentials_error(error: Exception) -> BedrockCountTokensCredentialsError | None:
    ensure_optional_import("botocore")
    from botocore.exceptions import (
        NoCredentialsError,
        PartialCredentialsError,
        ProfileNotFound,
        SSOTokenLoadError,
        TokenRetrievalError,
        UnauthorizedSSOTokenError,
    )

    match error:
        case AwsAuthError():
            return BedrockCountTokensCredentialsError(error.status_code, error.message)
        case ProfileNotFound():
            return _missing_aws_credentials(
                error, "Add that profile to the proxy's AWS config file, or set aws_profile_name to one that exists."
            )
        case SSOTokenLoadError() | UnauthorizedSSOTokenError():
            return _missing_aws_credentials(error, _SSO_LOGIN_FIX)
        case TokenRetrievalError():
            return _missing_aws_credentials(
                error,
                f"{_SSO_LOGIN_FIX} If that login is still valid, retry, since an SSO token refresh that failed for a "
                "moment raises the same error.",
            )
        case NoCredentialsError() | PartialCredentialsError():
            return _missing_aws_credentials(
                error,
                "Give the deployment aws_access_key_id and aws_secret_access_key, an aws_profile_name whose profile "
                "holds credentials, or api_key, or set AWS credentials in the proxy environment. aws_role_name needs "
                "one of these to assume the role from. On EC2, check that the instance has a role and its instance "
                "metadata service answers.",
            )
        case _:
            return None


def _missing_aws_credentials(error: Exception, fix: str) -> BedrockCountTokensCredentialsError:
    return BedrockCountTokensCredentialsError(
        401, f"No usable AWS credentials are set, so Bedrock can't count tokens ({error}). {fix}"
    )


class BedrockCountTokensHandler(BedrockCountTokensConfig):
    """
    Simplified handler for AWS Bedrock CountTokens API requests.

    Uses existing LiteLLM infrastructure for authentication and request handling.
    """

    async def handle_count_tokens_request(
        self,
        request_data: dict[str, Any],
        litellm_params: dict[str, Any],
        resolved_model: str,
        client: AsyncHTTPHandler | None = None,
    ) -> dict[str, object]:
        """
        Handle a CountTokens request using existing LiteLLM patterns.

        Args:
            request_data: The incoming request payload
            litellm_params: LiteLLM configuration parameters
            resolved_model: The actual model ID resolved from router

        Returns:
            Dictionary containing token count response
        """
        problem: Final = self.count_tokens_request_problem(request_data, resolved_model)
        if problem is not None:
            raise BedrockCountTokensRequestError(problem)
        bedrock_response: Final = await self._count_on_bedrock(
            partial(self.transform_anthropic_to_bedrock_count_tokens, request_data=request_data, model=resolved_model),
            litellm_params,
            resolved_model,
            client,
        )
        return self.transform_bedrock_response_to_anthropic(bedrock_response)

    async def handle_native_count_tokens_request(
        self,
        request_data: Mapping[str, object],
        litellm_params: Mapping[str, object],
        resolved_model: str,
        client: AsyncHTTPHandler | None = None,
    ) -> Mapping[str, object]:
        return await self._count_on_bedrock(
            lambda: {"input": request_data["input"]}, litellm_params, resolved_model, client
        )

    async def _count_on_bedrock(
        self,
        bedrock_request_of: Callable[[], Mapping[str, object]],
        litellm_params: Mapping[str, object],
        resolved_model: str,
        client: AsyncHTTPHandler | None,
    ) -> Mapping[str, object]:
        try:
            verbose_logger.debug("Processing CountTokens request for resolved model: %s", resolved_model)

            # Get AWS region using existing LiteLLM function
            aws_region_name: Final = await run_aws_signing(
                self.get_aws_region_name,
                optional_params=dict(litellm_params),
                model=resolved_model,
                model_id=None,
            )

            verbose_logger.debug("Retrieved AWS region: %s", aws_region_name)

            bedrock_request: Final = await abuild_with_beta_headers_config(bedrock_request_of)

            verbose_logger.debug("Transformed request: %s", bedrock_request)

            # Get endpoint URL using simplified function
            api_base: Final = litellm_params.get("api_base", None)
            aws_bedrock_runtime_endpoint: Final = litellm_params.get("aws_bedrock_runtime_endpoint", None)
            endpoint_url: Final = await run_aws_signing(
                self.get_bedrock_count_tokens_endpoint,
                model=resolved_model,
                aws_region_name=aws_region_name,
                api_base=api_base if isinstance(api_base, str) else None,
                aws_bedrock_runtime_endpoint=(
                    aws_bedrock_runtime_endpoint if isinstance(aws_bedrock_runtime_endpoint, str) else None
                ),
            )

            verbose_logger.debug("Making request to: %s", endpoint_url)

            # Use existing _sign_request method from BaseAWSLLM
            # Extract api_key for bearer token auth if provided
            api_key: Final = litellm_params.get("api_key", None)
            headers: Final = {"Content-Type": "application/json"}
            signed_headers: dict[str, object]  # mutable-ok: the callee's own dict
            signed_headers, signed_body = await run_aws_signing(
                self._sign_request,
                service_name="bedrock",
                headers=headers,
                optional_params=dict(litellm_params),
                request_data=dict(bedrock_request),
                api_base=endpoint_url,
                model=resolved_model,
                api_key=api_key if isinstance(api_key, str) else None,
            )

            async_client: Final = client or get_async_httpx_client(llm_provider=litellm.LlmProviders.BEDROCK)

            response: Final = await async_client.post(
                endpoint_url,
                headers=signed_headers,
                data=signed_body,
                timeout=30.0,
            )

            verbose_logger.debug("Response status: %s", response.status_code)

            if response.status_code != 200:
                error_text: Final = response.text
                verbose_logger.error("AWS Bedrock error: %s", error_text)
                raise BedrockError(
                    status_code=response.status_code,
                    message=error_text,
                    headers=response.headers,
                    response=response,
                )

            bedrock_response: Final = _DECODED_JSON.validate_python(response.json())

            verbose_logger.debug("Bedrock response: %s", bedrock_response)

            return decoded_json_object(bedrock_response)

        except BedrockError:
            # Re-raise Bedrock exceptions as-is
            raise
        except httpx.HTTPStatusError as e:
            # HTTP errors - preserve the actual status code
            verbose_logger.debug("HTTP error in CountTokens handler: %s", e)
            raise BedrockError(
                status_code=e.response.status_code,
                message=e.response.text,
                headers=e.response.headers,
                response=e.response,
            )
        except Exception as e:
            verbose_logger.error("Error in CountTokens handler: %s", e)
            credentials_error: Final = aws_credentials_error(e)
            if credentials_error is not None:
                raise credentials_error from e
            raise BedrockError(
                status_code=500,
                message=f"CountTokens processing error: {e}",
            )
