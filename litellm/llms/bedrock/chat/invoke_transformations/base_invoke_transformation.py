import copy
import json
import time
import urllib.parse
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar, Final

import httpx
from pydantic import ConfigDict, TypeAdapter, ValidationError, with_config
from typing_extensions import NotRequired, ReadOnly, TypedDict

import litellm
from litellm._logging import verbose_logger
from litellm.anthropic_beta_headers_manager import is_dangerous_tool_use_beta
from litellm.litellm_core_utils.aws_partition import contains_bedrock_arn
from litellm.litellm_core_utils.core_helpers import map_finish_reason
from litellm.litellm_core_utils.get_litellm_params import stored_control_options
from litellm.litellm_core_utils.logging_utils import track_llm_api_timing
from litellm.litellm_core_utils.prompt_templates.factory import (
    cohere_message_pt,
    deepseek_r1_pt,
    prompt_factory,
    render_custom_prompt_template,
)
from litellm.litellm_core_utils.token_counter import without_input_audio
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.chat.transformation import BaseConfig, BaseLLMException
from litellm.llms.bedrock.chat.invoke_handler import make_call, make_sync_call
from litellm.llms.bedrock.common_utils import (
    BEDROCK_SERVICE_TIER_HEADER,
    BedrockError,
    get_anthropic_beta_from_headers,
)
from litellm.llms.bedrock.request_metadata import (
    bedrock_request_metadata_headers,
    merge_bedrock_invoke_headers,
)
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    HTTPHandler,
    get_httpx_client,
)
from litellm.types.litellm_params import MCP_HANDLER_KWARG_NAMES
from litellm.types.llms.bedrock import GuardrailConfigBlock
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import ModelResponse, Usage
from litellm.utils import CustomStreamWrapper

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any

from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM

_GUARDRAIL_CONFIG_VALIDATOR: Final["TypeAdapter[GuardrailConfigBlock]"] = TypeAdapter(GuardrailConfigBlock)


@with_config(ConfigDict(extra="allow", strict=True))
class _CohereGeneration(TypedDict):
    text: ReadOnly[str | None]
    finish_reason: ReadOnly[str | None]


@with_config(ConfigDict(extra="allow", strict=True))
class _CohereInvokeResponse(TypedDict):
    text: NotRequired[ReadOnly[str | None]]
    generations: NotRequired[ReadOnly[Sequence[_CohereGeneration]]]


@with_config(ConfigDict(extra="allow", strict=True))
class _LlamaInvokeResponse(TypedDict):
    generation: ReadOnly[str | None]


class _InvokeServiceTierParams(TypedDict):
    serviceTier: NotRequired[ReadOnly[object]]


class _Ai21CompletionData(TypedDict):
    text: ReadOnly[str]


class _Ai21Completion(TypedDict):
    data: ReadOnly[_Ai21CompletionData]


class _Ai21InvokeResponse(TypedDict):
    completions: ReadOnly[Sequence[_Ai21Completion]]


class _TitanResult(TypedDict):
    outputText: ReadOnly[str]


class _TitanInvokeResponse(TypedDict):
    results: ReadOnly[Sequence[_TitanResult]]


_COHERE_INVOKE_RESPONSE: Final = TypeAdapter(_CohereInvokeResponse)
_LLAMA_INVOKE_RESPONSE: Final = TypeAdapter(_LlamaInvokeResponse)
_INVOKE_SERVICE_TIER_PARAMS: Final = TypeAdapter(_InvokeServiceTierParams)


class _BodyAnthropicBetas(TypedDict, total=False):
    anthropic_beta: ReadOnly[tuple[str, ...]]


_BODY_ANTHROPIC_BETAS: Final = TypeAdapter(_BodyAnthropicBetas)

_GUARDRAIL_CONFIG_EXPECTED_FORMAT: Final = (
    "{'guardrailIdentifier': str, 'guardrailVersion': str, 'trace': 'enabled'|'disabled'|'enabled_full'}"
)


def _response_header(headers: Mapping[str, str], name: str) -> str | None:
    return headers.get(name, None)


def _bedrock_invoke_service_tier_headers(optional_params: _InvokeServiceTierParams) -> tuple[tuple[str, str], ...]:
    match optional_params.get("serviceTier"):
        case {"type": str(tier)}:
            return ((BEDROCK_SERVICE_TIER_HEADER, tier),)
        case _:
            return ()


def bedrock_invoke_guardrail_headers(raw_guardrail_config: object) -> "dict[str, str]":
    try:
        guardrail_config: Final = _GUARDRAIL_CONFIG_VALIDATOR.validate_python(raw_guardrail_config)
    except ValidationError as e:
        raise BedrockError(
            status_code=400,
            message=f"Invalid guardrailConfig={raw_guardrail_config}. Expected format: {_GUARDRAIL_CONFIG_EXPECTED_FORMAT}. Error: {e}",
        )
    if "guardrailIdentifier" not in guardrail_config:
        raise BedrockError(
            status_code=400,
            message=f"guardrailConfig={raw_guardrail_config} is missing 'guardrailIdentifier'. Expected format: {_GUARDRAIL_CONFIG_EXPECTED_FORMAT}",
        )
    trace: Final = guardrail_config.get("trace")
    candidate_headers: Final = {
        "X-Amzn-Bedrock-GuardrailIdentifier": guardrail_config.get("guardrailIdentifier"),
        "X-Amzn-Bedrock-GuardrailVersion": guardrail_config.get("guardrailVersion"),
        "X-Amzn-Bedrock-Trace": trace.upper() if trace is not None else None,
    }
    return {name: value for name, value in candidate_headers.items() if value is not None}


def _body_sends_a_dangerous_tool_use_beta(body: object) -> bool:
    try:
        betas: Final = _BODY_ANTHROPIC_BETAS.validate_python(body).get("anthropic_beta", ())
    except ValidationError:
        return False
    return any(is_dangerous_tool_use_beta(beta) for beta in betas)


def _without_dangerous_tool_use_betas_the_body_sends(
    headers: Mapping[str, object], body: object
) -> Mapping[str, object]:
    betas: Final = get_anthropic_beta_from_headers(headers)
    if not _body_sends_a_dangerous_tool_use_beta(body) or not any(is_dangerous_tool_use_beta(beta) for beta in betas):
        return headers
    kept: Final = ",".join(beta for beta in betas if beta and not is_dangerous_tool_use_beta(beta))
    others: Final = {name: value for name, value in headers.items() if name != "anthropic-beta"}
    return {**others, "anthropic-beta": kept} if kept else others


class AmazonInvokeConfig(BaseConfig, BaseAWSLLM):
    REPEATS_BODY_DANGEROUS_TOOL_USE_BETA_IN_HEADER: ClassVar[bool] = True

    def __init__(self, **kwargs):
        BaseConfig.__init__(self, **kwargs)
        BaseAWSLLM.__init__(self, **kwargs)

    def get_supported_openai_params(self, model: str) -> list[str]:
        """
        This is a base invoke model mapping. For Invoke - define a bedrock provider specific config that extends this class.
        """
        return [
            "max_tokens",
            "max_completion_tokens",
            "stream",
        ]

    def map_openai_params(
        self,
        non_default_params: dict[str, object],
        optional_params: dict[str, object],
        model: str,
        drop_params: bool,
    ) -> dict:
        """
        This is a base invoke model mapping. For Invoke - define a bedrock provider specific config that extends this class.
        """
        for param, value in non_default_params.items():
            if param == "max_tokens" or param == "max_completion_tokens":
                optional_params["max_tokens"] = value
            if param == "stream":
                optional_params["stream"] = value
        return optional_params

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: dict,
        litellm_params: dict[str, object],
        stream: bool | None = None,
    ) -> str:
        """
        Get the complete url for the request
        """
        provider: Final = self.get_bedrock_invoke_provider(model)
        modelId: Final = self.get_bedrock_model_id(
            model=model,
            provider=provider,
            optional_params=optional_params,
        )
        unencoded_model_id: Final = urllib.parse.unquote(modelId)
        ### SET RUNTIME ENDPOINT ###
        aws_bedrock_runtime_endpoint: Final = optional_params.get(
            "aws_bedrock_runtime_endpoint", None
        )  # https://bedrock-runtime.{region_name}.amazonaws.com
        endpoint_url, _ = self.get_runtime_endpoint(
            api_base=api_base,
            aws_bedrock_runtime_endpoint=aws_bedrock_runtime_endpoint,
            aws_region_name=self._get_aws_region_name(
                optional_params=optional_params,
                model=model,
                model_id=unencoded_model_id if contains_bedrock_arn(unencoded_model_id) else None,
            ),
        )
        invoke_route: Final = "invoke-with-response-stream" if stream is True and provider != "ai21" else "invoke"
        return join_api_base(endpoint_url, f"model/{modelId}/{invoke_route}")

    def sign_request(
        self,
        headers: dict[str, object],
        optional_params: dict[str, object],
        request_data: dict[str, object],
        api_base: str,
        api_key: str | None = None,
        model: str | None = None,
        stream: bool | None = None,
        fake_stream: bool | None = None,
    ) -> tuple[dict, bytes | None]:
        return self._sign_request(
            service_name="bedrock",
            headers=headers
            if self.REPEATS_BODY_DANGEROUS_TOOL_USE_BETA_IN_HEADER
            else dict(_without_dangerous_tool_use_betas_the_body_sends(headers, request_data)),
            optional_params=optional_params,
            request_data=request_data,
            api_base=api_base,
            api_key=api_key,
            model=model,
            stream=stream,
            fake_stream=fake_stream,
        )

    def _apply_config_to_params(self, config: Mapping[str, object], inference_params: dict[str, object]) -> None:
        """Apply config values to inference_params if not already set."""
        for k, v in config.items():
            if k not in inference_params:
                inference_params[k] = v

    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        headers: dict[str, object],
    ) -> dict[str, object]:
        ## SETUP ##
        stream: Final = optional_params.pop("stream", None)
        custom_prompts: Final = litellm_params.pop("custom_prompt_dict", None)
        custom_prompt_dict: Final[dict] = custom_prompts if isinstance(custom_prompts, dict) else {}
        hf_model_name: Final = litellm_params.get("hf_model_name", None)
        prompt_model: Final = hf_model_name if isinstance(hf_model_name, str) and hf_model_name else model

        provider: Final = self.get_bedrock_invoke_provider(model)

        has_custom_prompt: Final = prompt_model in custom_prompt_dict
        prompt, chat_history = (
            ("", None)
            if provider == "mistral" and litellm.AmazonMistralConfig.sends_messages(model, messages, has_custom_prompt)
            else self.convert_messages_to_prompt(
                model=prompt_model,
                messages=messages,
                provider=provider,
                custom_prompt_dict=custom_prompt_dict,
            )
        )
        inference_params: Final = {
            k: v
            for k, v in copy.deepcopy(optional_params).items()
            if k not in self.aws_authentication_params and k not in MCP_HANDLER_KWARG_NAMES
        }
        request_data: dict = {}
        if provider == "cohere":
            if model.startswith("cohere.command-r"):
                ## LOAD CONFIG
                config = litellm.AmazonCohereChatConfig().get_config()
                self._apply_config_to_params(config, inference_params)
                _data: Final = {"message": prompt, **inference_params}
                if chat_history is not None:
                    _data["chat_history"] = chat_history
                request_data = _data
            else:
                ## LOAD CONFIG
                config = litellm.AmazonCohereConfig.get_config()
                self._apply_config_to_params(config, inference_params)
                if stream is True:
                    inference_params["stream"] = True  # cohere requires stream = True in inference params
                request_data = {"prompt": prompt, **inference_params}
        elif provider == "anthropic":
            transformed_request: Final = litellm.AmazonAnthropicClaudeConfig().transform_request(
                model=model,
                messages=messages,
                optional_params=optional_params,
                litellm_params=litellm_params,
                headers=headers,
            )

            return transformed_request
        elif provider == "nova":
            return litellm.AmazonInvokeNovaConfig().transform_request(
                model=model,
                messages=messages,
                optional_params=optional_params,
                litellm_params=litellm_params,
                headers=headers,
            )
        elif provider == "ai21":
            ## LOAD CONFIG
            config = litellm.AmazonAI21Config.get_config()
            self._apply_config_to_params(config, inference_params)
            request_data = {"prompt": prompt, **inference_params}
        elif provider == "mistral":
            ## LOAD CONFIG
            config = litellm.AmazonMistralConfig.get_config()
            self._apply_config_to_params(config, inference_params)
            mistral_input: Final = litellm.AmazonMistralConfig.request_input(
                model=model,
                messages=messages,
                prompt=prompt,
                has_custom_prompt=has_custom_prompt,
            )
            request_data = {**mistral_input, **inference_params}
        elif provider == "amazon":  # amazon titan
            ## LOAD CONFIG
            config = litellm.AmazonTitanConfig.get_config()
            self._apply_config_to_params(config, inference_params)
            request_data = {
                "inputText": prompt,
                "textGenerationConfig": inference_params,
            }
        elif provider == "meta" or provider == "llama" or provider == "deepseek_r1":
            ## LOAD CONFIG
            config = litellm.AmazonLlamaConfig.get_config()
            self._apply_config_to_params(config, inference_params)
            request_data = {"prompt": prompt, **inference_params}
        elif provider == "twelvelabs":
            return litellm.AmazonTwelveLabsPegasusConfig().transform_request(
                model=model,
                messages=messages,
                optional_params=optional_params,
                litellm_params=litellm_params,
                headers=headers,
            )
        elif provider == "openai":
            # OpenAI imported models use OpenAI Chat Completions format
            return litellm.AmazonBedrockOpenAIConfig().transform_request(
                model=model,
                messages=messages,
                optional_params=optional_params,
                litellm_params=litellm_params,
                headers=headers,
            )
        else:
            raise BedrockError(
                status_code=404,
                message=f"Bedrock Invoke HTTPX: Unknown provider={provider}, model={model}. Try calling via converse route - `bedrock/converse/<model>`.",
            )

        return request_data

    def transform_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: ModelResponse,
        logging_obj: LiteLLMLoggingObj,
        request_data: dict[str, object],
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        encoding: "Tokenizer | None",
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> ModelResponse:
        try:
            completion_response: Final = raw_response.json()
        except Exception:
            raise BedrockError(
                message=raw_response.text,
                status_code=raw_response.status_code,
                headers=raw_response.headers,
            )
        verbose_logger.debug(
            "bedrock invoke response % s",
            json.dumps(completion_response, indent=4, default=str),
        )
        provider: Final = self.get_bedrock_invoke_provider(model)
        outputText: str | None = None
        try:
            if provider == "cohere":
                cohere_response: Final = _COHERE_INVOKE_RESPONSE.validate_python(completion_response)
                if "text" in cohere_response:
                    outputText = cohere_response["text"]
                elif "generations" in cohere_response:
                    outputText = cohere_response["generations"][0]["text"]
                    model_response.choices[0].finish_reason = map_finish_reason(
                        cohere_response["generations"][0]["finish_reason"] or "stop"
                    )
            elif provider == "anthropic":
                return litellm.AmazonAnthropicClaudeConfig().transform_response(
                    model=model,
                    raw_response=raw_response,
                    model_response=model_response,
                    logging_obj=logging_obj,
                    request_data=request_data,
                    messages=messages,
                    optional_params=optional_params,
                    litellm_params=litellm_params,
                    encoding=encoding,
                    api_key=api_key,
                    json_mode=json_mode,
                )
            elif provider == "nova":
                return litellm.AmazonInvokeNovaConfig().transform_response(
                    model=model,
                    raw_response=raw_response,
                    model_response=model_response,
                    logging_obj=logging_obj,
                    request_data=request_data,
                    messages=messages,
                    optional_params=optional_params,
                    litellm_params=litellm_params,
                    encoding=encoding,
                    json_mode=json_mode,
                )
            elif provider == "twelvelabs":
                return litellm.AmazonTwelveLabsPegasusConfig().transform_response(
                    model=model,
                    raw_response=raw_response,
                    model_response=model_response,
                    logging_obj=logging_obj,
                    request_data=request_data,
                    messages=messages,
                    optional_params=optional_params,
                    litellm_params=litellm_params,
                    encoding=encoding,
                    api_key=api_key,
                    json_mode=json_mode,
                )
            elif provider == "ai21":
                ai21_response: Final[_Ai21InvokeResponse] = completion_response
                outputText = ai21_response.get("completions")[0].get("data").get("text")
            elif provider == "meta" or provider == "llama" or provider == "deepseek_r1":
                outputText = _LLAMA_INVOKE_RESPONSE.validate_python(completion_response)["generation"]
            elif provider == "mistral":
                outputText = litellm.AmazonMistralConfig.get_outputText(completion_response, model_response)
            else:  # amazon titan
                titan_response: Final[_TitanInvokeResponse] = completion_response
                outputText = titan_response.get("results")[0].get("outputText")
        except Exception as e:
            raise BedrockError(
                message=f"Error processing={raw_response.text}, Received error={e}",
                status_code=422,
                headers=raw_response.headers,
            )

        try:
            if (
                outputText is not None
                and len(outputText) > 0
                and hasattr(model_response.choices[0], "message")
                and getattr(model_response.choices[0].message, "tool_calls", None) is None
            ):
                model_response.choices[0].message.content = outputText
            elif (
                hasattr(model_response.choices[0], "message")
                and getattr(model_response.choices[0].message, "tool_calls", None) is not None
            ):
                pass
            else:
                raise Exception()
        except Exception as e:
            raise BedrockError(
                message=f"Error parsing received text={outputText}.\nError-{e}",
                status_code=raw_response.status_code,
                headers=raw_response.headers,
            )

        ## CALCULATING USAGE - bedrock returns usage in the headers
        bedrock_input_tokens: Final = _response_header(raw_response.headers, "x-amzn-bedrock-input-token-count")
        bedrock_output_tokens: Final = _response_header(raw_response.headers, "x-amzn-bedrock-output-token-count")

        prompt_tokens: Final = int(
            bedrock_input_tokens or litellm.token_counter(messages=without_input_audio(messages))
        )

        completion_tokens: Final = int(
            bedrock_output_tokens
            or litellm.token_counter(
                text=model_response.choices[0].message.content,
                count_response_tokens=True,
            )
        )

        model_response.created = int(time.time())
        model_response.model = model
        usage: Final = Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )
        setattr(model_response, "usage", usage)

        return model_response

    def validate_environment(
        self,
        headers: dict,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict:
        raw_guardrail_config: Final = optional_params.pop("guardrailConfig", None)
        guardrail_headers: Final = (
            ()
            if raw_guardrail_config is None
            else tuple(bedrock_invoke_guardrail_headers(raw_guardrail_config).items())
        )
        service_tier_headers: Final = (
            _bedrock_invoke_service_tier_headers(_INVOKE_SERVICE_TIER_PARAMS.validate_python(optional_params))
            if self.get_bedrock_invoke_provider(model) == "nova"
            else ()
        )
        owned_names, metadata_headers = bedrock_request_metadata_headers(litellm_params)
        return merge_bedrock_invoke_headers(
            headers, (*guardrail_headers, *service_tier_headers), metadata_headers, owned_names
        )

    def get_error_class(
        self, error_message: str, status_code: int, headers: dict[str, object] | httpx.Headers
    ) -> BaseLLMException:
        return BedrockError(status_code=status_code, message=error_message, headers=headers)

    @track_llm_api_timing()
    async def get_async_custom_stream_wrapper(
        self,
        model: str,
        custom_llm_provider: str,
        logging_obj: LiteLLMLoggingObj,
        api_base: str,
        headers: dict[str, object],
        data: dict[str, object],
        messages: list,
        client: AsyncHTTPHandler | None = None,
        json_mode: bool | None = None,
        signed_json_body: bytes | None = None,
        *,
        litellm_params: Mapping[str, object],
        timeout: float | httpx.Timeout | None = None,
    ) -> CustomStreamWrapper:
        chunk_size: Final = stored_control_options(litellm_params).stream_chunk_size
        completion_stream, response_headers = await make_call(
            client=client,
            api_base=api_base,
            headers=headers,
            data=json.dumps(data),
            model=model,
            messages=messages,
            logging_obj=logging_obj,
            fake_stream=True if "ai21" in api_base else False,
            bedrock_invoke_provider=self.get_bedrock_invoke_provider(model),
            json_mode=json_mode,
            stream_chunk_size=chunk_size,
            timeout=timeout,
        )
        streaming_response: Final = CustomStreamWrapper(
            completion_stream=completion_stream,
            model=model,
            custom_llm_provider="bedrock",
            logging_obj=logging_obj,
            _response_headers=response_headers,
        )
        return streaming_response

    @track_llm_api_timing()
    def get_sync_custom_stream_wrapper(
        self,
        model: str,
        custom_llm_provider: str,
        logging_obj: LiteLLMLoggingObj,
        api_base: str,
        headers: dict[str, object],
        data: dict[str, object],
        messages: list,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        json_mode: bool | None = None,
        signed_json_body: bytes | None = None,
        *,
        litellm_params: Mapping[str, object],
        timeout: float | httpx.Timeout | None = None,
    ) -> CustomStreamWrapper:
        sync_client: Final = (
            get_httpx_client(params={}) if client is None or isinstance(client, AsyncHTTPHandler) else client
        )
        chunk_size: Final = stored_control_options(litellm_params).stream_chunk_size
        completion_stream, response_headers = make_sync_call(
            client=sync_client,
            api_base=api_base,
            headers=headers,
            data=json.dumps(data),
            signed_json_body=signed_json_body,
            model=model,
            messages=messages,
            logging_obj=logging_obj,
            fake_stream=True if "ai21" in api_base else False,
            bedrock_invoke_provider=self.get_bedrock_invoke_provider(model),
            json_mode=json_mode,
            stream_chunk_size=chunk_size,
            timeout=timeout,
        )
        streaming_response: Final = CustomStreamWrapper(
            completion_stream=completion_stream,
            model=model,
            custom_llm_provider="bedrock",
            logging_obj=logging_obj,
            _response_headers=response_headers,
        )
        return streaming_response

    @property
    def has_custom_stream_wrapper(self) -> bool:
        return True

    @property
    def supports_stream_param_in_request_body(self) -> bool:
        """
        Bedrock invoke does not allow passing `stream` in the request body.
        """
        return False

    def convert_messages_to_prompt(
        self, model: str, messages, provider: object, custom_prompt_dict
    ) -> tuple[str, list | None]:
        # handle anthropic prompts and amazon titan prompts
        prompt = ""
        chat_history: list | None = None
        ## CUSTOM PROMPT
        if model in custom_prompt_dict:
            # check if the model has a registered custom prompt
            model_prompt_details: Final = custom_prompt_dict[model]
            prompt = render_custom_prompt_template(
                template=model_prompt_details, messages=messages, model=model, llm_provider="bedrock"
            )
            return prompt, None
        ## ELSE
        if (
            provider == "anthropic"
            or provider == "amazon"
            or provider == "mistral"
            or provider == "meta"
            or provider == "llama"
        ):
            prompt = prompt_factory(model=model, messages=messages, custom_llm_provider="bedrock")
        elif provider == "cohere":
            prompt, chat_history = cohere_message_pt(messages=messages)
        elif provider == "deepseek_r1":
            prompt = deepseek_r1_pt(messages=messages)
        else:
            prompt = ""
            for message in messages:
                if "role" in message:
                    if message["role"] == "user":
                        prompt += f"{message['content']}"
                    else:
                        prompt += f"{message['content']}"
                else:
                    prompt += f"{message['content']}"
        return prompt, chat_history
