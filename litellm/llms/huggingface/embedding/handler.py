import json
import os
from collections.abc import Iterator, Mapping, Sequence
from typing import Final, Literal, Protocol, get_args, runtime_checkable

import httpx2 as httpx
from pydantic import TypeAdapter

import litellm
from litellm.litellm_core_utils.core_helpers import as_object_list, iter_items, json_contains
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    HTTPHandler,
    get_async_httpx_client,
)
from litellm.llms.openai.common_utils import decoded_json_object
from litellm.types.utils import EmbeddingResponse

from ...base import BaseLLM
from ..common_utils import HuggingFaceError
from .transformation import HuggingFaceEmbeddingConfig

config: Final = HuggingFaceEmbeddingConfig()

HF_HUB_URL: Final = "https://huggingface.co"

_DECODED_JSON: Final = TypeAdapter(object)

hf_tasks_embeddings: Final = (
    Literal[  # pipeline tags + hf tei endpoints - https://huggingface.github.io/text-embeddings-inference/#/
        "sentence-similarity", "feature-extraction", "rerank", "embed", "similarity"
    ]
)


class _SupportsTokenEncode(Protocol):
    """Token encoder handle. Only ``encode`` is ever called on it here."""

    def encode(self, text: str) -> list[int]: ...


@runtime_checkable
class _SupportsGetItem(Protocol):
    def __getitem__(self, key: str | int, /) -> object: ...


def _subscript(value: object, key: str | int) -> object:
    if isinstance(value, _SupportsGetItem):
        return value[key]
    raise TypeError(f"'{type(value).__name__}' object is not subscriptable")


def _unpack_pair(value: object) -> tuple[object, object]:
    if not hasattr(value, "__iter__") and not hasattr(value, "__getitem__"):
        raise TypeError(f"cannot unpack non-iterable {type(value).__name__} object")
    first, second = iter_items(value)
    return first, second


def _pairs(value: object) -> Iterator[tuple[object, object]]:
    return (_unpack_pair(item) for item in iter_items(value))


def get_hf_task_embedding_for_model(
    model: str, task_type: object, api_base: str, timeout: float | httpx.Timeout | None = None
) -> object:
    if task_type is not None:
        if task_type in get_args(hf_tasks_embeddings):
            return task_type
        else:
            raise Exception(f"Invalid task_type={task_type}. Expected one of={hf_tasks_embeddings}")
    http_client: Final = HTTPHandler(concurrent_limit=1)

    model_info: Final = http_client.get(url=f"{api_base}/api/models/{model}", timeout=timeout)

    model_info_dict: Final = decoded_json_object(_DECODED_JSON.validate_python(model_info.json()))

    pipeline_tag: Final = model_info_dict.get("pipeline_tag", None)

    return pipeline_tag


async def async_get_hf_task_embedding_for_model(model: str, task_type: str | None, api_base: str) -> object:
    if task_type is not None:
        if task_type in get_args(hf_tasks_embeddings):
            return task_type
        else:
            raise Exception(f"Invalid task_type={task_type}. Expected one of={hf_tasks_embeddings}")
    http_client: Final = get_async_httpx_client(
        llm_provider=litellm.LlmProviders.HUGGINGFACE,
    )

    model_info: Final = await http_client.get(url=f"{api_base}/api/models/{model}")

    model_info_dict: Final = decoded_json_object(_DECODED_JSON.validate_python(model_info.json()))

    pipeline_tag: Final = model_info_dict.get("pipeline_tag", None)

    return pipeline_tag


class HuggingFaceEmbedding(BaseLLM):
    _client_session: httpx.Client | None = None
    _aclient_session: httpx.AsyncClient | None = None

    def __init__(self) -> None:
        super().__init__()

    def _transform_input_on_pipeline_tag(self, input: Sequence[object], pipeline_tag: object) -> dict[str, object]:
        if pipeline_tag is None:
            return {"inputs": input}
        if pipeline_tag == "sentence-similarity" or pipeline_tag == "similarity":
            if len(input) < 2:
                raise HuggingFaceError(
                    status_code=400,
                    message="sentence-similarity requires 2+ sentences",
                )
            return {"inputs": {"source_sentence": input[0], "sentences": input[1:]}}
        elif pipeline_tag == "rerank":
            if len(input) < 2:
                raise HuggingFaceError(
                    status_code=400,
                    message="reranker requires 2+ sentences",
                )
            return {"inputs": {"query": input[0], "texts": input[1:]}}
        return {"inputs": input}  # default to feature-extraction pipeline tag

    async def _async_transform_input(
        self,
        model: str,
        task_type: str | None,
        embed_url: str,
        input: Sequence[object],
        optional_params: dict[str, object],
    ) -> dict[str, object]:
        hf_task = await async_get_hf_task_embedding_for_model(model=model, task_type=task_type, api_base=HF_HUB_URL)

        data: Final = self._transform_input_on_pipeline_tag(input=input, pipeline_tag=hf_task)

        if len(optional_params.keys()) > 0:
            data["options"] = optional_params

        return data

    def _process_optional_params(self, data: dict, optional_params: Mapping[str, object]) -> dict[str, object]:
        special_options_keys: Final = config.get_special_options_params()
        special_parameters_keys: Final = [
            "min_length",
            "max_length",
            "top_k",
            "top_p",
            "temperature",
            "repetition_penalty",
            "max_time",
        ]

        for k, v in optional_params.items():
            if k in special_options_keys:
                data.setdefault("options", {})
                data["options"][k] = v
            elif k in special_parameters_keys:
                data.setdefault("parameters", {})
                data["parameters"][k] = v
            else:
                data[k] = v

        return data

    def _transform_input(
        self,
        input: Sequence[object],
        model: str,
        call_type: Literal["sync", "async"],
        optional_params: dict[str, object],
        embed_url: str,
        timeout: float | httpx.Timeout | None = None,
    ) -> dict[str, object]:
        data: dict[str, object] = {}

        ## TRANSFORMATION ##
        if "sentence-transformers" in model:
            if len(input) == 0:
                raise HuggingFaceError(
                    status_code=400,
                    message="sentence transformers requires 2+ sentences",
                )
            data = {"inputs": {"source_sentence": input[0], "sentences": input[1:]}}
        else:
            data = {"inputs": input}

            task_type: Final = optional_params.pop("input_type", None)

            if call_type == "sync":
                hf_task: Final = get_hf_task_embedding_for_model(
                    model=model, task_type=task_type, api_base=HF_HUB_URL, timeout=timeout
                )
            elif call_type == "async":
                return self._async_transform_input(model=model, task_type=task_type, embed_url=embed_url, input=input)

            data = self._transform_input_on_pipeline_tag(input=input, pipeline_tag=hf_task)

        if len(optional_params.keys()) > 0:
            data = self._process_optional_params(data=data, optional_params=optional_params)

        return data

    def _process_embedding_response(
        self,
        embeddings: object,
        model_response: EmbeddingResponse,
        model: str,
        input: Sequence[object],
        encoding: _SupportsTokenEncode,
    ) -> EmbeddingResponse:
        output_data: Final[list[dict[str, object]]] = []
        if json_contains(embeddings, "similarities"):
            for idx, embedding in _pairs(_subscript(embeddings, "similarities")):
                output_data.append(
                    {
                        "object": "embedding",
                        "index": idx,
                        "embedding": embedding,  # flatten list returned from hf
                    }
                )
        else:
            for idx, embedding in enumerate(iter_items(embeddings)):
                embedding_list = as_object_list(embedding)
                if isinstance(embedding, float) or embedding_list is not None and isinstance(embedding_list[0], float):
                    output_data.append(
                        {
                            "object": "embedding",
                            "index": idx,
                            "embedding": embedding,  # flatten list returned from hf
                        }
                    )
                else:
                    output_data.append(
                        {
                            "object": "embedding",
                            "index": idx,
                            "embedding": _subscript(_subscript(embedding, 0), 0),  # flatten list returned from hf
                        }
                    )
        model_response.object = "list"
        model_response.data = output_data
        model_response.model = model
        input_tokens = 0
        for text in [input] if isinstance(input, str) else input:
            input_tokens += len(encoding.encode_ordinary(text))

        setattr(
            model_response,
            "usage",
            litellm.Usage(
                prompt_tokens=input_tokens,
                completion_tokens=input_tokens,
                total_tokens=input_tokens,
                prompt_tokens_details=None,
                completion_tokens_details=None,
            ),
        )
        return model_response

    async def aembedding(
        self,
        model: str,
        input: Sequence[object],
        model_response: litellm.utils.EmbeddingResponse,
        timeout: float | httpx.Timeout,
        logging_obj: LiteLLMLoggingObj,
        optional_params: dict[str, object],
        api_base: str,
        api_key: str | None,
        headers: dict[str, object],
        encoding: _SupportsTokenEncode,
        client: AsyncHTTPHandler | None = None,
    ):
        ## TRANSFORMATION ##
        data: Final = self._transform_input(
            input=input,
            model=model,
            call_type="sync",
            optional_params=optional_params,
            embed_url=api_base,
            timeout=timeout,
        )

        ## LOGGING
        logging_obj.pre_call(
            input=input,
            api_key=api_key,
            additional_args={
                "complete_input_dict": data,
                "headers": headers,
                "api_base": api_base,
            },
        )
        ## COMPLETION CALL
        if client is None:
            client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders.HUGGINGFACE,
                params={"timeout": timeout},
            )

        response: Final = await client.post(api_base, headers=headers, data=json.dumps(data), timeout=timeout)

        ## LOGGING
        logging_obj.post_call(
            input=input,
            api_key=api_key,
            additional_args={"complete_input_dict": data},
            original_response=response,
        )

        embeddings: Final = _DECODED_JSON.validate_python(response.json())

        if json_contains(embeddings, "error"):
            raise HuggingFaceError(status_code=500, message=_subscript(embeddings, "error"))

        ## PROCESS RESPONSE ##
        return self._process_embedding_response(
            embeddings=embeddings,
            model_response=model_response,
            model=model,
            input=input,
            encoding=encoding,
        )

    def embedding(
        self,
        model: str,
        input: Sequence[object],
        model_response: EmbeddingResponse,
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        logging_obj: LiteLLMLoggingObj,
        encoding: _SupportsTokenEncode,
        api_key: str | None = None,
        api_base: str | None = None,
        timeout: float | httpx.Timeout = httpx.Timeout(None),
        aembedding: bool | None = None,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        headers={},
    ) -> EmbeddingResponse:
        super().embedding()
        headers = config.validate_environment(
            api_key=api_key,
            headers=headers,
            model=model,
            optional_params=optional_params,
            messages=[],
            litellm_params=litellm_params,
        )
        task_type: Final = optional_params.get("input_type", None)
        task: Final = get_hf_task_embedding_for_model(
            model=model, task_type=task_type, api_base=HF_HUB_URL, timeout=timeout
        )
        # print_verbose(f"{model}, {task}")
        embed_url = ""
        if model.startswith(("http://", "https://")):
            embed_url = model
        elif api_base:
            embed_url = api_base
        elif "HF_API_BASE" in os.environ:
            embed_url = os.getenv("HF_API_BASE", "")
        elif "HUGGINGFACE_API_BASE" in os.environ:
            embed_url = os.getenv("HUGGINGFACE_API_BASE", "")
        else:
            embed_url = f"https://router.huggingface.co/hf-inference/pipeline/{task}/{model}"

        ## ROUTING ##
        if aembedding is True:
            return self.aembedding(
                input=input,
                model_response=model_response,
                timeout=timeout,
                logging_obj=logging_obj,
                headers=headers,
                api_base=embed_url,
                api_key=api_key,
                client=client if isinstance(client, AsyncHTTPHandler) else None,
                model=model,
                optional_params=optional_params,
                encoding=encoding,
            )

        ## TRANSFORMATION ##

        data: Final = self._transform_input(
            input=input,
            model=model,
            call_type="sync",
            optional_params=optional_params,
            embed_url=embed_url,
            timeout=timeout,
        )

        ## LOGGING
        logging_obj.pre_call(
            input=input,
            api_key=api_key,
            additional_args={
                "complete_input_dict": data,
                "headers": headers,
                "api_base": embed_url,
            },
        )
        ## COMPLETION CALL
        if client is None or not isinstance(client, HTTPHandler):
            client = HTTPHandler(concurrent_limit=1)
        response: Final = client.post(embed_url, headers=headers, data=json.dumps(data), timeout=timeout)

        ## LOGGING
        logging_obj.post_call(
            input=input,
            api_key=api_key,
            additional_args={"complete_input_dict": data},
            original_response=response,
        )

        embeddings: Final = _DECODED_JSON.validate_python(response.json())

        if json_contains(embeddings, "error"):
            raise HuggingFaceError(status_code=500, message=_subscript(embeddings, "error"))

        ## PROCESS RESPONSE ##
        return self._process_embedding_response(
            embeddings=embeddings,
            model_response=model_response,
            model=model,
            input=input,
            encoding=encoding,
        )
