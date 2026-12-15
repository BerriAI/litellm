# What is this?
## handler file for TextCompletionCodestral Integration - https://codestral.com/

import json
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import Final, Protocol

import httpx
from typing_extensions import NotRequired, ReadOnly, TypedDict

import litellm
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLogging
from litellm.litellm_core_utils.logging_utils import track_llm_api_timing
from litellm.litellm_core_utils.prompt_templates.factory import (
    prompt_factory,
    render_custom_prompt_template,
)
from litellm.llms.base_llm.unparseable_response import parse_failure_reason
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    get_async_httpx_client,
)
from litellm.llms.custom_httpx.sse_lines import aiter_sse_lines, iter_sse_lines
from litellm.types.utils import TextChoices
from litellm.utils import CustomStreamWrapper, TextCompletionResponse


class _CodestralChoiceMessage(TypedDict):
    """`choices[].message` of a Codestral FIM completion."""

    role: ReadOnly[NotRequired[str]]
    content: ReadOnly[NotRequired[str | None]]


class _CodestralChoice(TypedDict):
    """One entry of `choices` in a Codestral FIM completion."""

    index: ReadOnly[int]
    message: ReadOnly[NotRequired[_CodestralChoiceMessage]]
    finish_reason: ReadOnly[NotRequired[str | None]]
    logprobs: ReadOnly[NotRequired[dict[str, object] | None]]


class _CodestralUsage(TypedDict):
    """Token accounting returned alongside a Codestral FIM completion."""

    prompt_tokens: ReadOnly[NotRequired[int]]
    completion_tokens: ReadOnly[NotRequired[int]]
    total_tokens: ReadOnly[NotRequired[int]]


class _CodestralCompletionResponse(TypedDict):
    """Body returned by the Codestral `/v1/fim/completions` endpoint."""

    id: ReadOnly[NotRequired[str]]
    created: ReadOnly[NotRequired[int]]
    model: ReadOnly[NotRequired[str]]
    object: ReadOnly[NotRequired[str]]
    usage: ReadOnly[NotRequired[_CodestralUsage]]
    choices: ReadOnly[NotRequired[list[_CodestralChoice]]]


class _CodestralHTTPResponse(Protocol):
    """The Codestral completion response as this handler reads it."""

    @property
    def status_code(self) -> int: ...

    @property
    def text(self) -> str: ...

    def json(self) -> _CodestralCompletionResponse: ...


class TextCompletionCodestralError(Exception):
    def __init__(
        self,
        status_code: int,
        message: str,
        request: httpx.Request | None = None,
        response: httpx.Response | None = None,
    ):
        self.status_code = status_code
        self.message = message
        if request is not None:
            self.request = request
        else:
            self.request = httpx.Request(
                method="POST",
                url="https://docs.codestral.com/user-guide/inference/rest_api",
            )
        if response is not None:
            self.response = response
        else:
            self.response = httpx.Response(status_code=status_code, request=self.request)
        super().__init__(self.message)  # Call the base class constructor with the parameters it needs


async def make_call(
    client: AsyncHTTPHandler,
    api_base: str,
    headers: dict[str, object],
    data: str,
    model: str,
    messages: Sequence[object],
    logging_obj: LiteLLMLogging,
):
    response: Final = await client.post(api_base, headers=headers, data=data, stream=True)

    if response.status_code != 200:
        raise TextCompletionCodestralError(status_code=response.status_code, message=response.text)

    completion_stream: Final = aiter_sse_lines(response.aiter_text())
    # LOGGING
    logging_obj.post_call(
        input=messages,
        api_key="",
        original_response=completion_stream,  # Pass the completion stream for logging
        additional_args={"complete_input_dict": data},
    )

    return completion_stream


class CodestralTextCompletion:
    def __init__(self) -> None:
        super().__init__()

    def _validate_environment(
        self,
        api_key: str | None,
        user_headers: dict[str, object],
    ) -> dict[str, object]:
        if api_key is None:
            raise ValueError("Missing CODESTRAL_API_Key - Please add CODESTRAL_API_Key to your environment variables")
        headers: dict[str, object] = {
            "content-type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
        if user_headers is not None and isinstance(user_headers, dict):
            headers = {**headers, **user_headers}
        return headers

    def output_parser(self, generated_text: str):
        """
        Parse the output text to remove any special characters. In our current approach we just check for ChatML tokens.

        Initial issue that prompted this - https://github.com/BerriAI/litellm/issues/763
        """
        chat_template_tokens: Final = [
            "<|assistant|>",
            "<|system|>",
            "<|user|>",
            "<s>",
            "</s>",
        ]
        for token in chat_template_tokens:
            if generated_text.strip().startswith(token):
                generated_text = generated_text.replace(token, "", 1)
            if generated_text.endswith(token):
                generated_text = generated_text[::-1].replace(token[::-1], "", 1)[::-1]
        return generated_text

    def process_text_completion_response(
        self,
        model: str,
        response: _CodestralHTTPResponse,
        model_response: TextCompletionResponse,
        stream: bool,
        logging_obj: LiteLLMLogging,
        optional_params: Mapping[str, object],
        api_key: str,
        data: Mapping[str, object] | str,
        messages: Sequence[object],
        print_verbose: Callable[[str], object],
        encoding: object,
    ) -> TextCompletionResponse:
        ## LOGGING
        logging_obj.post_call(
            input=messages,
            api_key=api_key,
            original_response=response.text,
            additional_args={"complete_input_dict": data},
        )
        print_verbose(f"codestral api: raw model_response: {response.text}")
        ## RESPONSE OBJECT
        if response.status_code != 200:
            raise TextCompletionCodestralError(
                message=str(response.text),
                status_code=response.status_code,
            )
        try:
            completion_response: Final = response.json()
        except Exception as e:
            raise TextCompletionCodestralError(
                message=f"Codestral's {response.status_code} response could not be parsed: {parse_failure_reason(e)}",
                status_code=422,
            ) from None

        _original_choices: Final = completion_response.get("choices", [])
        _choices: Final[list[TextChoices]] = []
        for choice in _original_choices:
            # This is what 1 choice looks like from codestral API
            # {
            #     "index": 0,
            #     "message": {
            #     "role": "assistant",
            #     "content": "\n assert is_odd(1)\n assert",
            #     "tool_calls": null
            #     },
            #     "finish_reason": "length",
            #     "logprobs": null
            #     }
            _finish_reason = None
            _index = 0
            _text = None
            _logprobs = None

            _choice_message = choice.get("message", {})
            _choice = litellm.utils.TextChoices(
                finish_reason=choice.get("finish_reason"),
                index=choice.get("index"),
                text=_choice_message.get("content"),
                logprobs=choice.get("logprobs"),
            )

            _choices.append(_choice)

        _response: Final = litellm.TextCompletionResponse(
            id=completion_response.get("id"),
            choices=_choices,
            created=completion_response.get("created"),
            model=completion_response.get("model"),
            usage=completion_response.get("usage"),
            stream=False,
            object=completion_response.get("object"),
        )
        return _response

    def completion(
        self,
        model: str,
        messages: list,
        api_base: str,
        custom_prompt_dict: Mapping[str, Mapping[str, object]],
        model_response: TextCompletionResponse,
        print_verbose: Callable[[str], object],
        encoding: object,
        api_key: str,
        logging_obj: LiteLLMLogging,
        optional_params: dict,
        timeout: float | httpx.Timeout,
        acompletion: object = None,
        litellm_params: object = None,
        logger_fn: object = None,
        headers: dict[str, object] = {},
    ) -> TextCompletionResponse | CustomStreamWrapper:
        headers = self._validate_environment(api_key, headers)

        if optional_params.pop("custom_endpoint", None) is True:
            completion_url = api_base
        else:
            completion_url = api_base or "https://codestral.mistral.ai/v1/fim/completions"

        if model in custom_prompt_dict:
            # check if the model has a registered custom prompt
            model_prompt_details: Final = custom_prompt_dict[model]
            prompt = render_custom_prompt_template(
                template=model_prompt_details, messages=messages, model=model, llm_provider="codestral"
            )
        else:
            prompt = prompt_factory(model=model, messages=messages)

        ## Load Config
        config: Final[Mapping[str, object]] = litellm.CodestralTextCompletionConfig.get_config()
        for k, v in config.items():
            if (
                k not in optional_params
            ):  # completion(top_k=3) > anthropic_config(top_k=3) <- allows for dynamic variables to be passed in
                optional_params[k] = v

        stream: Final = optional_params.pop("stream", False)

        data: Final = {
            "model": model,
            "prompt": prompt,
            **optional_params,
        }
        input_text: Final = prompt
        ## LOGGING
        logging_obj.pre_call(
            input=input_text,
            api_key=api_key,
            additional_args={
                "complete_input_dict": data,
                "headers": headers,
                "api_base": completion_url,
                "acompletion": acompletion,
            },
        )
        ## COMPLETION CALL
        if acompletion is True:
            ### ASYNC STREAMING
            if stream is True:
                return self.async_streaming(
                    model=model,
                    messages=messages,
                    data=data,
                    api_base=completion_url,
                    model_response=model_response,
                    print_verbose=print_verbose,
                    encoding=encoding,
                    api_key=api_key,
                    logging_obj=logging_obj,
                    optional_params=optional_params,
                    litellm_params=litellm_params,
                    logger_fn=logger_fn,
                    headers=headers,
                    timeout=timeout,
                )
            else:
                ### ASYNC COMPLETION
                return self.async_completion(
                    model=model,
                    messages=messages,
                    data=data,
                    api_base=completion_url,
                    model_response=model_response,
                    print_verbose=print_verbose,
                    encoding=encoding,
                    api_key=api_key,
                    logging_obj=logging_obj,
                    optional_params=optional_params,
                    stream=False,
                    litellm_params=litellm_params,
                    logger_fn=logger_fn,
                    headers=headers,
                    timeout=timeout,
                )

        ### SYNC STREAMING
        if stream is True:
            response = litellm.module_level_client.post(
                completion_url,
                headers=headers,
                data=json.dumps({**data, "stream": True}),
                stream=stream,
            )
            _response: Final = CustomStreamWrapper(
                iter_sse_lines(response.iter_text()),
                model,
                custom_llm_provider="text-completion-codestral",
                logging_obj=logging_obj,
            )
            return _response
        ### SYNC COMPLETION
        else:
            response = litellm.module_level_client.post(
                url=completion_url,
                headers=headers,
                data=json.dumps(data),
            )
        return self.process_text_completion_response(
            model=model,
            response=response,
            model_response=model_response,
            stream=optional_params.get("stream", False),
            logging_obj=logging_obj,
            optional_params=optional_params,
            api_key=api_key,
            data=data,
            messages=messages,
            print_verbose=print_verbose,
            encoding=encoding,
        )

    @track_llm_api_timing()
    async def async_completion(
        self,
        model: str,
        messages: Sequence[object],
        api_base: str,
        model_response: TextCompletionResponse,
        print_verbose: Callable[[str], object],
        encoding: object,
        api_key: str,
        logging_obj: LiteLLMLogging,
        stream: bool,
        data: dict,
        optional_params: Mapping[str, object],
        timeout: float | httpx.Timeout,
        litellm_params: object = None,
        logger_fn: object = None,
        headers={},
    ) -> TextCompletionResponse:
        async_handler: Final = get_async_httpx_client(
            llm_provider=litellm.LlmProviders.TEXT_COMPLETION_CODESTRAL,
            params={"timeout": timeout},
        )
        try:
            response: Final = await async_handler.post(api_base, headers=headers, data=json.dumps(data))
        except httpx.HTTPStatusError as e:
            raise TextCompletionCodestralError(
                status_code=e.response.status_code,
                message=f"HTTPStatusError - {e.response.text}",
            )
        except Exception as e:
            raise TextCompletionCodestralError(
                status_code=500, message=f"{e}"
            )  # don't use verbose_logger.exception, if exception is raised
        return self.process_text_completion_response(
            model=model,
            response=response,
            model_response=model_response,
            stream=stream,
            logging_obj=logging_obj,
            api_key=api_key,
            data=data,
            messages=messages,
            print_verbose=print_verbose,
            optional_params=optional_params,
            encoding=encoding,
        )

    @track_llm_api_timing()
    async def async_streaming(
        self,
        model: str,
        messages: Sequence[object],
        api_base: str,
        model_response: TextCompletionResponse,
        print_verbose: Callable[[str], object],
        encoding: object,
        api_key: str,
        logging_obj: LiteLLMLogging,
        data: dict,
        timeout: float | httpx.Timeout,
        optional_params: object = None,
        litellm_params: object = None,
        logger_fn: object = None,
        headers={},
    ) -> CustomStreamWrapper:
        data["stream"] = True

        streamwrapper: Final = CustomStreamWrapper(
            completion_stream=None,
            make_call=partial(
                make_call,
                api_base=api_base,
                headers=headers,
                data=json.dumps(data),
                model=model,
                messages=messages,
                logging_obj=logging_obj,
            ),
            model=model,
            custom_llm_provider="text-completion-codestral",
            logging_obj=logging_obj,
        )
        return streamwrapper

    def embedding(self, *args: object, **kwargs: object):
        pass
