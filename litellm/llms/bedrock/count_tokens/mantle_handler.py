from collections.abc import Mapping
from typing import Final

import aiohttp
import httpx
from pydantic import JsonValue, TypeAdapter, ValidationError
from typing_extensions import NotRequired, ReadOnly, TypedDict

import litellm
from litellm._logging import verbose_logger
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.anthropic.common_utils import AnthropicModelInfo, context_management_betas, tools_without_custom_field
from litellm.llms.anthropic.count_tokens.transformation import COUNT_TOKEN_OPTION_NAMES, AnthropicCountTokensConfig
from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM, run_aws_signing
from litellm.llms.bedrock.common_utils import BedrockError, build_mantle_messages_url
from litellm.llms.bedrock.count_tokens.handler import BedrockCountTokensRequestError, aws_credentials_error
from litellm.llms.bedrock.count_tokens.transformation import count_tokens_messages_problem
from litellm.llms.bedrock_mantle.common_utils import mantle_url_region
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, get_async_httpx_client

MANTLE_COUNT_TOKENS_SUFFIX: Final = "/count_tokens"
MANTLE_ANTHROPIC_VERSION: Final = "2023-06-01"


class MantleCountTokensRequest(TypedDict):
    messages: ReadOnly[list[dict[str, JsonValue]]]
    system: ReadOnly[NotRequired[JsonValue]]
    tools: ReadOnly[NotRequired[list[dict[str, JsonValue]]]]
    context_management: ReadOnly[NotRequired[JsonValue]]


_COUNT_REQUEST: Final = TypeAdapter(MantleCountTokensRequest)
_COUNT_RESPONSE: Final = TypeAdapter(dict[str, JsonValue])
_COUNT_OPTIONS: Final[TypeAdapter[Mapping[str, JsonValue]]] = TypeAdapter(Mapping[str, JsonValue])
_TOOLS: Final = TypeAdapter(list[dict[str, JsonValue]])


class BedrockMantleUnreachableError(BedrockError):
    def __init__(self, error: Exception) -> None:
        super().__init__(status_code=500, message=f"bedrock-mantle count_tokens processing error: {error}")


def _could_not_connect(error: Exception) -> bool:
    return (
        isinstance(error, httpx.ConnectError)
        or (isinstance(error, httpx.ProtocolError) and isinstance(error.__cause__, aiohttp.ClientSSLError))
        or (isinstance(error, litellm.Timeout) and isinstance(error.__context__, httpx.ConnectTimeout))
    )


def _count_request_problem(error: ValidationError) -> str:
    first: Final = error.errors()[0]
    return f"{'.'.join(map(str, first['loc']))}: {first['msg']}"


class BedrockMantleCountTokensHandler(BaseAWSLLM):
    """Counts tokens through Anthropic's count_tokens on the bedrock-mantle endpoint.

    Claude models that Bedrock offers only through cross-region inference answer 400 on
    bedrock-runtime's CountTokens; AWS documents Mantle's /anthropic/v1/messages/count_tokens
    as the way to count them, with the base model id and the deployment's AWS credentials
    """

    def __init__(self, anthropic_config: AnthropicCountTokensConfig | None = None) -> None:
        super().__init__()
        self._anthropic_config: Final = anthropic_config or AnthropicCountTokensConfig()

    def get_mantle_count_tokens_endpoint(self, aws_region_name: str) -> str:
        messages_url: Final = build_mantle_messages_url(
            api_base=None, aws_bedrock_runtime_endpoint=None, region=aws_region_name
        )
        return join_api_base(messages_url, MANTLE_COUNT_TOKENS_SUFFIX)

    async def handle_count_tokens_request(
        self,
        request_data: dict[str, object],
        litellm_params: dict[str, object],
        resolved_model: str,
        client: AsyncHTTPHandler | None = None,
    ) -> dict[str, JsonValue]:
        try:
            request: Final = _COUNT_REQUEST.validate_python(request_data)
        except ValidationError as e:
            raise BedrockCountTokensRequestError(_count_request_problem(e)) from e
        problem: Final = (
            count_tokens_messages_problem(request["messages"])
            if request["messages"]
            else "messages parameter is required"
        )
        if problem is not None:
            raise BedrockCountTokensRequestError(problem)
        try:
            aws_region_name: Final = await run_aws_signing(
                self.get_aws_region_name, optional_params=litellm_params, model=resolved_model, model_id=None
            )
            endpoint_url: Final = await run_aws_signing(self.get_mantle_count_tokens_endpoint, aws_region_name)
            signing_params: Final = {
                **litellm_params,
                "aws_region_name": mantle_url_region(endpoint_url, {"aws_region_name": aws_region_name}),
            }
            tools: Final = request.get("tools")
            body: Final = self._anthropic_config.transform_request_to_count_tokens(
                model=resolved_model,
                messages=request["messages"],
                tools=None
                if tools is None
                else _TOOLS.validate_python(
                    tools_without_custom_field(tools, hoist_defer_loading=True, drop_custom=True)
                ),
                system=request.get("system"),
                optional_params=_COUNT_OPTIONS.validate_python(
                    {name: value for name, value in request_data.items() if name in COUNT_TOKEN_OPTION_NAMES}
                ),
                context_management=request.get("context_management"),
                custom_llm_provider="bedrock_mantle",
            )
            betas: Final = (
                *context_management_betas(request.get("context_management")),
                *AnthropicModelInfo().thinking_betas(request_data.get("thinking")),
            )
            verbose_logger.debug("Making bedrock-mantle count_tokens request to: %s", endpoint_url)
            api_key: Final = litellm_params.get("api_key")
            signed_headers: dict[str, object]  # mutable-ok: the callee's own dict
            signed_headers, signed_body = await run_aws_signing(
                self._sign_request,
                service_name="bedrock",
                headers={
                    "Content-Type": "application/json",
                    "anthropic-version": MANTLE_ANTHROPIC_VERSION,
                    **({"anthropic-beta": ",".join(betas)} if betas else {}),
                },
                optional_params=signing_params,
                request_data=body,
                api_base=endpoint_url,
                model=resolved_model,
                api_key=api_key if isinstance(api_key, str) else None,
            )
            async_client: Final = client or get_async_httpx_client(llm_provider=litellm.LlmProviders.BEDROCK)
            response: Final = await async_client.post(
                endpoint_url, headers=signed_headers, data=signed_body, timeout=30.0
            )
            if response.status_code != 200:
                raise BedrockError(
                    status_code=response.status_code,
                    message=response.text,
                    headers=response.headers,
                    response=response,
                )
            return _COUNT_RESPONSE.validate_json(response.content)
        except BedrockError:
            raise
        except httpx.HTTPStatusError as e:
            raise BedrockError(
                status_code=e.response.status_code,
                message=e.response.text,
                headers=e.response.headers,
                response=e.response,
            )
        except Exception as e:
            if _could_not_connect(e):
                raise BedrockMantleUnreachableError(e) from e
            credentials_error: Final = aws_credentials_error(e)
            if credentials_error is not None:
                raise credentials_error from e
            raise BedrockError(status_code=500, message=f"bedrock-mantle count_tokens processing error: {e}")
