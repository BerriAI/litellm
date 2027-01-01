from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

import httpx
from pydantic import JsonValue, TypeAdapter, ValidationError
from typing_extensions import NotRequired, ReadOnly, TypedDict

import litellm
from litellm._logging import verbose_logger
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.anthropic.common_utils import AnthropicModelInfo, context_management_betas, tools_without_custom_field
from litellm.llms.anthropic.count_tokens.transformation import COUNT_TOKEN_OPTION_NAMES, AnthropicCountTokensConfig
from litellm.llms.base_llm.base_utils import deployment_timeout, optional_str
from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM, run_aws_signing
from litellm.llms.bedrock.common_utils import BedrockError, build_mantle_messages_url, is_bedrock_mantle_route
from litellm.llms.bedrock.count_tokens.handler import BedrockCountTokensRequestError, aws_credentials_error
from litellm.llms.bedrock.count_tokens.transformation import count_tokens_messages_problem
from litellm.llms.bedrock_mantle.common_utils import (
    is_bedrock_mantle_deployment,
    mantle_url_region,
    resolve_mantle_bearer_token,
)
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, get_async_httpx_client

MANTLE_COUNT_TOKENS_SUFFIX: Final = "/count_tokens"
MANTLE_COUNT_TOKENS_MAX_TIMEOUT_SECONDS: Final = 30.0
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


def _user_profile_fields(request_data: Mapping[str, object]) -> Mapping[str, str]:
    profile_id: Final = request_data.get("user_profile_id")
    return {"user_profile_id": profile_id} if isinstance(profile_id, str) and profile_id else {}


def _count_request_problem(error: ValidationError) -> str:
    first: Final = error.errors()[0]
    return f"{'.'.join(map(str, first['loc']))}: {first['msg']}"


def _capped_seconds(seconds: float | None) -> float:
    if seconds is None:
        return MANTLE_COUNT_TOKENS_MAX_TIMEOUT_SECONDS
    return min(seconds, MANTLE_COUNT_TOKENS_MAX_TIMEOUT_SECONDS)


def _count_timeout(litellm_params: Mapping[str, object]) -> float | httpx.Timeout:
    if not is_bedrock_mantle_deployment(litellm_params):
        return MANTLE_COUNT_TOKENS_MAX_TIMEOUT_SECONDS
    configured: Final = deployment_timeout(litellm_params)
    if isinstance(configured, httpx.Timeout):
        return httpx.Timeout(
            connect=_capped_seconds(configured.connect),
            read=_capped_seconds(configured.read),
            write=_capped_seconds(configured.write),
            pool=_capped_seconds(configured.pool),
        )
    return _capped_seconds(configured)


def _inference_workspace(litellm_params: Mapping[str, object]) -> str | None:
    model: Final = optional_str(litellm_params.get("model")) or ""
    if not (is_bedrock_mantle_deployment(litellm_params) or is_bedrock_mantle_route(model)):
        return None
    return optional_str(litellm_params.get("aws_bedrock_project_id"))


@dataclass(frozen=True, slots=True)
class _MantleCountTarget:
    endpoint_url: str
    signing_region: str
    bearer: str | None


def _bedrock_mantle_deployment_target(litellm_params: Mapping[str, object]) -> _MantleCountTarget:
    from litellm.llms.bedrock_mantle.messages.transformation import build_mantle_native_messages_url

    _, _, _, inference_api_base = litellm.get_llm_provider(
        model=optional_str(litellm_params.get("model")) or "",
        custom_llm_provider=optional_str(litellm_params.get("custom_llm_provider")),
        api_base=optional_str(litellm_params.get("api_base")),
    )
    endpoint_url: Final = join_api_base(
        build_mantle_native_messages_url(inference_api_base, litellm_params), MANTLE_COUNT_TOKENS_SUFFIX
    )
    return _MantleCountTarget(
        endpoint_url=endpoint_url,
        signing_region=mantle_url_region(endpoint_url, litellm_params),
        bearer=resolve_mantle_bearer_token(optional_str(litellm_params.get("api_key"))),
    )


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

    def _count_target(self, litellm_params: Mapping[str, object], resolved_model: str) -> _MantleCountTarget:
        if is_bedrock_mantle_deployment(litellm_params):
            return _bedrock_mantle_deployment_target(litellm_params)
        aws_region_name: Final = self.get_aws_region_name(
            optional_params=dict(litellm_params), model=resolved_model, model_id=None
        )
        endpoint_url: Final = self.get_mantle_count_tokens_endpoint(aws_region_name)
        return _MantleCountTarget(
            endpoint_url=endpoint_url,
            signing_region=mantle_url_region(endpoint_url, {"aws_region_name": aws_region_name}),
            bearer=optional_str(litellm_params.get("api_key")),
        )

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
            target: Final = await run_aws_signing(self._count_target, litellm_params, resolved_model)
            endpoint_url: Final = target.endpoint_url
            signing_params: Final = {**litellm_params, "aws_region_name": target.signing_region}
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
            project_id: Final = _inference_workspace(litellm_params)
            verbose_logger.debug("Making bedrock-mantle count_tokens request to: %s", endpoint_url)
            signed_headers: dict[str, object]  # mutable-ok: the callee's own dict
            signed_headers, signed_body = await run_aws_signing(
                self._sign_request,
                service_name="bedrock",
                headers={
                    "Content-Type": "application/json",
                    "anthropic-version": MANTLE_ANTHROPIC_VERSION,
                    **({"anthropic-beta": ",".join(betas)} if betas else {}),
                    **({"anthropic-workspace-id": project_id} if project_id else {}),
                },
                optional_params=signing_params,
                request_data={**body, **_user_profile_fields(request_data)},
                api_base=endpoint_url,
                model=resolved_model,
                api_key=target.bearer,
            )
            async_client: Final = client or get_async_httpx_client(llm_provider=litellm.LlmProviders.BEDROCK)
            response: Final = await async_client.post(
                endpoint_url, headers=signed_headers, data=signed_body, timeout=_count_timeout(litellm_params)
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
            credentials_error: Final = aws_credentials_error(e)
            if credentials_error is not None:
                raise credentials_error from e
            raise BedrockError(status_code=500, message=f"bedrock-mantle count_tokens processing error: {e}")
