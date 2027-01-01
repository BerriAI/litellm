import time
import types
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Final

import litellm
from litellm.litellm_core_utils.prompt_templates.factory import (
    prompt_factory,
    render_custom_prompt_template,
)
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    HTTPHandler,
    get_httpx_client,
)
from litellm.utils import ModelResponse, Usage

from ..common_utils import PetalsError

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj


def completion(
    model: str,
    messages: list,
    api_base: str | None,
    model_response: ModelResponse,
    print_verbose: Callable[..., object],
    encoding,
    logging_obj: "LiteLLMLoggingObj",
    optional_params: dict[str, object],
    stream: object = False,
    litellm_params: object = None,
    logger_fn: object = None,
    client: HTTPHandler | AsyncHTTPHandler | None = None,
) -> ModelResponse:
    ## Load Config
    config: Final[Mapping[str, object]] = types.MappingProxyType(litellm.PetalsConfig.get_config())
    for k, v in config.items():
        if (
            k not in optional_params
        ):  # completion(top_k=3) > petals_config(top_k=3) <- allows for dynamic variables to be passed in
            optional_params[k] = v

    if model in litellm.custom_prompt_dict:
        # check if the model has a registered custom prompt
        model_prompt_details: Final = litellm.custom_prompt_dict[model]
        prompt = render_custom_prompt_template(
            template=model_prompt_details, messages=messages, model=model, llm_provider="petals"
        )
    else:
        prompt = prompt_factory(model=model, messages=messages)

    output_text: str | None = None
    if api_base:
        ## LOGGING
        logging_obj.pre_call(
            input=prompt,
            api_key="",
            additional_args={
                "complete_input_dict": optional_params,
                "api_base": api_base,
            },
        )
        data: Final = {"model": model, "inputs": prompt, **optional_params}

        ## COMPLETION CALL
        if client is None or not isinstance(client, HTTPHandler):
            client = get_httpx_client()
        response: Final = client.post(api_base, data=data)

        ## LOGGING
        logging_obj.post_call(
            input=prompt,
            api_key="",
            original_response=response.text,
            additional_args={"complete_input_dict": optional_params},
        )

        ## RESPONSE OBJECT
        try:
            output_text = response.json()["outputs"]
        except Exception as e:
            raise PetalsError(
                status_code=response.status_code,
                message=response.text,
                headers=response.headers,
            ) from e

    else:
        try:
            from petals import AutoDistributedModelForCausalLM
            from transformers import AutoTokenizer
        except Exception:
            raise Exception(
                "Importing torch, transformers, petals failed\nTry pip installing petals \npip install git+https://github.com/bigscience-workshop/petals"
            )

        model = model

        tokenizer: Final = AutoTokenizer.from_pretrained(model, use_fast=False, add_bos_token=False)
        model_obj: Final = AutoDistributedModelForCausalLM.from_pretrained(model)

        ## LOGGING
        logging_obj.pre_call(
            input=prompt,
            api_key="",
            additional_args={"complete_input_dict": optional_params},
        )

        ## COMPLETION CALL
        inputs: Final = tokenizer(prompt, return_tensors="pt")["input_ids"]

        # optional params: max_new_tokens=1,temperature=0.9, top_p=0.6
        outputs: Final = model_obj.generate(inputs, **optional_params)

        ## LOGGING
        logging_obj.post_call(
            input=prompt,
            api_key="",
            original_response=outputs,
            additional_args={"complete_input_dict": optional_params},
        )
        ## RESPONSE OBJECT
        output_text = tokenizer.decode(outputs[0])

    if output_text is not None and len(output_text) > 0:
        model_response.choices[0].message.content = output_text

    prompt_tokens: Final = len(encoding.encode(prompt))
    response_message: Final = model_response.choices[0].message
    completion_tokens: Final = len(encoding.encode(response_message.content))

    model_response.created = int(time.time())
    model_response.model = model
    usage: Final = Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )
    setattr(model_response, "usage", usage)
    return model_response


def embedding():
    # logic for parsing in - calling - parsing out model embedding calls
    pass
