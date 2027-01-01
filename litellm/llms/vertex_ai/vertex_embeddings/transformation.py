import types
from collections.abc import Mapping
from typing import ClassVar, Final, Literal, cast  # noqa: TID251  # extra_body carries raw fields the TypedDict lacks

from pydantic import TypeAdapter
from typing_extensions import ReadOnly, TypedDict

from litellm.llms.base_llm.embedding.transformation import (
    over_extra_body_items,
    split_extra_body,
    split_request_extra_body,
)
from litellm.llms.vertex_ai.common_utils import pop_vertex_request_labels
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.utils import EmbeddingResponse, PromptTokensDetailsWrapper, Usage

from .types import *


class _PredictMetadata(TypedDict, total=False):
    billableCharacterCount: ReadOnly[int]


class _PredictResponseMetadata(TypedDict, total=False):
    metadata: ReadOnly[_PredictMetadata]


_PREDICT_RESPONSE_METADATA: Final = TypeAdapter(_PredictResponseMetadata)


def billable_character_count(response: _PredictResponseMetadata) -> int | None:
    """
    `metadata.billableCharacterCount` of a Vertex text embedding predict response, the count Google
    bills per-character embedding models (text-embedding-005, text-multilingual-embedding-002) on.
    """
    return response.get("metadata", {}).get("billableCharacterCount")


class VertexAITextEmbeddingConfig(LiteLLMBaseModel):
    """
    Reference: https://cloud.google.com/vertex-ai/generative-ai/docs/model-reference/text-embeddings-api#TextEmbeddingInput

    Args:
        auto_truncate: Optional(bool) If True, will truncate input text to fit within the model's max input length.
        task_type: Optional(str) The type of task to be performed. The default is "RETRIEVAL_QUERY".
        title: Optional(str) The title of the document to be embedded. (only valid with task_type=RETRIEVAL_DOCUMENT).
    """

    servable_encoding_formats: ClassVar[tuple[str, ...]] = ("float", "base64")

    auto_truncate: bool | None = None
    task_type: (
        Literal[
            "RETRIEVAL_QUERY",
            "RETRIEVAL_DOCUMENT",
            "SEMANTIC_SIMILARITY",
            "CLASSIFICATION",
            "CLUSTERING",
            "QUESTION_ANSWERING",
            "FACT_VERIFICATION",
        ]
        | None
    ) = None
    title: str | None = None

    def __init__(
        self,
        auto_truncate: bool | None = None,
        task_type: Literal[
            "RETRIEVAL_QUERY",
            "RETRIEVAL_DOCUMENT",
            "SEMANTIC_SIMILARITY",
            "CLASSIFICATION",
            "CLUSTERING",
            "QUESTION_ANSWERING",
            "FACT_VERIFICATION",
        ]
        | None = None,
        title: str | None = None,
    ) -> None:
        locals_: Final[Mapping[str, object]] = types.MappingProxyType(locals().copy())
        for key, value in locals_.items():
            if key != "self" and value is not None:
                setattr(self.__class__, key, value)

    @classmethod
    def get_config(cls):
        class_attributes: Final[Mapping[str, object]] = types.MappingProxyType(cls.__dict__)
        return {
            k: v
            for k, v in class_attributes.items()
            if not k.startswith("__")
            and k != "servable_encoding_formats"
            and not isinstance(
                v,
                (
                    types.FunctionType,
                    types.BuiltinFunctionType,
                    classmethod,
                    staticmethod,
                ),
            )
            and v is not None
        }

    def get_supported_openai_params(self) -> list[str]:  # mutable-ok: the provider configuration API returns a list
        return ["dimensions", "encoding_format"]

    def map_openai_params(
        self, non_default_params: Mapping[str, object], optional_params: dict[str, object], kwargs: dict[str, object]
    ):
        for param, value in non_default_params.items():
            if param == "dimensions":
                optional_params["outputDimensionality"] = value

        if "input_type" in kwargs:
            optional_params["task_type"] = kwargs.pop("input_type")
        return optional_params, kwargs

    def get_mapped_special_auth_params(self) -> dict[str, str]:
        """
        Common auth params across bedrock/vertex_ai/azure/watsonx
        """
        return {"project": "vertex_project", "region_name": "vertex_location"}

    def map_special_auth_params(self, non_default_params: Mapping[str, object], optional_params: dict[str, object]):
        mapped_params: Final = self.get_mapped_special_auth_params()

        for param, value in non_default_params.items():
            if param in mapped_params:
                optional_params[mapped_params[param]] = value
        return optional_params

    def transform_openai_request_to_vertex_embedding_request(
        self,
        input: list | str,
        optional_params: dict,
        model: str,
        litellm_params: dict[str, object] | None = None,
    ) -> VertexEmbeddingRequest:
        """
        Transforms an openai request to a vertex embedding request.
        """
        # Import here to avoid circular import issues with litellm.__init__
        from litellm.llms.vertex_ai.vertex_embeddings.bge import VertexBGEConfig

        labels: Final = pop_vertex_request_labels(optional_params, litellm_params)

        if model.isdigit():
            vertex_request = self._transform_openai_request_to_fine_tuned_embedding_request(
                input, optional_params, model
            )
            if labels:
                vertex_request["labels"] = labels
            return vertex_request
        if VertexBGEConfig.is_bge_model(model):
            vertex_request = VertexBGEConfig.transform_request(
                input=input, optional_params=optional_params, model=model
            )
            if labels:
                vertex_request["labels"] = labels
            return vertex_request

        vertex_request = VertexEmbeddingRequest()
        vertex_text_embedding_input_list: Final[list[TextEmbeddingInput]] = []
        task_type: Final[TaskType | None] = optional_params.get("task_type")
        title: Final = optional_params.get("title")

        if isinstance(input, str):
            input = [input]  # Convert single string to list for uniform processing

        for text in input:
            embedding_input = self.create_embedding_input(content=text, task_type=task_type, title=title)
            vertex_text_embedding_input_list.append(embedding_input)

        body_params, extra_body = split_extra_body(optional_params)
        extra_instances, extra_parameters = split_request_extra_body(extra_body, "instances", "parameters")
        vertex_request["instances"] = cast(  # cast-ok: extra_body carries raw Vertex fields the TypedDict does not list
            list[TextEmbeddingInput],
            over_extra_body_items(extra_instances, vertex_text_embedding_input_list),
        )
        vertex_request["parameters"] = (
            cast(  # cast-ok: extra_body carries raw Vertex fields the TypedDict does not list
                EmbeddingParameters, {**extra_parameters, **body_params}
            )
        )
        if labels:
            vertex_request["labels"] = labels

        return vertex_request

    def _transform_openai_request_to_fine_tuned_embedding_request(
        self, input: list[str] | str, optional_params: Mapping[str, object], model: str
    ) -> VertexEmbeddingRequest:
        """
        Transforms an openai request to a vertex fine-tuned embedding request.

        Vertex Doc: https://console.cloud.google.com/vertex-ai/model-garden?hl=en&project=adroit-crow-413218&pageState=(%22galleryStateKey%22:(%22f%22:(%22g%22:%5B%5D,%22o%22:%5B%5D),%22s%22:%22%22))
        Sample Request:

        ```json
        {
            "instances" : [
                {
                "inputs": "How would the Future of AI in 10 Years look?",
                "parameters": {
                    "max_new_tokens": 128,
                    "temperature": 1.0,
                    "top_p": 0.9,
                    "top_k": 10
                }
                }
            ]
        }
        ```
        """
        vertex_request: Final[VertexEmbeddingRequest] = VertexEmbeddingRequest()
        vertex_text_embedding_input_list: Final[list[TextEmbeddingFineTunedInput]] = []
        if isinstance(input, str):
            input = [input]  # Convert single string to list for uniform processing

        for text in input:
            embedding_input = TextEmbeddingFineTunedInput(inputs=text)
            vertex_text_embedding_input_list.append(embedding_input)

        body_params, extra_body = split_extra_body(optional_params)
        extra_instances, extra_parameters = split_request_extra_body(extra_body, "instances", "parameters")
        vertex_request["instances"] = cast(  # cast-ok: extra_body carries raw Vertex fields the TypedDict does not list
            list[TextEmbeddingFineTunedInput],
            over_extra_body_items(extra_instances, vertex_text_embedding_input_list),
        )
        vertex_request["parameters"] = (
            cast(  # cast-ok: extra_body carries raw Vertex fields the TypedDict does not list
                TextEmbeddingFineTunedParameters, {**extra_parameters, **body_params}
            )
        )
        # Remove 'shared_session' from parameters if present
        if vertex_request["parameters"] is not None and "shared_session" in vertex_request["parameters"]:
            del vertex_request["parameters"]["shared_session"]

        return vertex_request

    def create_embedding_input(
        self,
        content: str,
        task_type: TaskType | None = None,
        title: str | None = None,
    ) -> TextEmbeddingInput:
        """
        Creates a TextEmbeddingInput object.

        Vertex requires a List of TextEmbeddingInput objects. This helper function creates a single TextEmbeddingInput object.

        Args:
            content (str): The content to be embedded.
            task_type (Optional[TaskType]): The type of task to be performed.
            title (Optional[str]): The title of the document to be embedded.

        Returns:
            TextEmbeddingInput: A TextEmbeddingInput object.
        """
        text_embedding_input: Final = TextEmbeddingInput(content=content)
        if task_type is not None:
            text_embedding_input["task_type"] = task_type
        if title is not None:
            text_embedding_input["title"] = title
        return text_embedding_input

    def transform_vertex_response_to_openai(
        self, response: dict, model: str, model_response: EmbeddingResponse
    ) -> EmbeddingResponse:
        """
        Transforms a vertex embedding response to an openai response.
        """
        if model.isdigit():
            return self._transform_vertex_response_to_openai_for_fine_tuned_models(response, model, model_response)

        # Import here to avoid circular import issues with litellm.__init__
        from litellm.llms.vertex_ai.vertex_embeddings.bge import VertexBGEConfig

        if VertexBGEConfig.is_bge_model(model):
            return VertexBGEConfig.transform_response(response=response, model=model, model_response=model_response)

        _predictions: Final = response["predictions"]

        embedding_response: Final[list[dict[str, object]]] = []
        input_tokens: int = 0
        for idx, element in enumerate(_predictions):
            embedding = element["embeddings"]
            embedding_response.append(
                {
                    "object": "embedding",
                    "index": idx,
                    "embedding": embedding["values"],
                }
            )
            input_tokens += embedding["statistics"]["token_count"]

        model_response.object = "list"
        model_response.data = embedding_response
        model_response.model = model
        billable_characters: Final = billable_character_count(_PREDICT_RESPONSE_METADATA.validate_python(response))
        usage: Final = Usage(
            prompt_tokens=input_tokens,
            completion_tokens=0,
            total_tokens=input_tokens,
            prompt_tokens_details=(
                None if billable_characters is None else PromptTokensDetailsWrapper(character_count=billable_characters)
            ),
        )
        setattr(model_response, "usage", usage)
        return model_response

    def _transform_vertex_response_to_openai_for_fine_tuned_models(
        self, response: dict, model: str, model_response: EmbeddingResponse
    ) -> EmbeddingResponse:
        """
        Transforms a vertex fine-tuned model embedding response to an openai response format.
        """
        _predictions: Final = response["predictions"]

        embedding_response: Final[list[dict[str, object]]] = []
        # For fine-tuned models, we don't get token counts in the response
        input_tokens: Final = 0

        for idx, embedding_values in enumerate(_predictions):
            embedding_response.append(
                {
                    "object": "embedding",
                    "index": idx,
                    "embedding": embedding_values[0],  # The embedding values are nested one level deeper
                }
            )

        model_response.object = "list"
        model_response.data = embedding_response
        model_response.model = model
        usage: Final = Usage(prompt_tokens=input_tokens, completion_tokens=0, total_tokens=input_tokens)
        setattr(model_response, "usage", usage)
        return model_response
