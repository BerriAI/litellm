from typing import TYPE_CHECKING, Any, ClassVar, Final, Optional

from pydantic import ConfigDict
from semantic_router.encoders import DenseEncoder
from semantic_router.encoders.base import AsymmetricDenseMixin

import litellm
from litellm._logging import verbose_router_logger
from litellm.constants import DEFAULT_AUTO_ROUTER_INPUT_TRUNCATION
from litellm.router_deprecated import RenamedRouterAttribute, renamed_router_param
from litellm.types.litellm_params import AutoRouterInputTruncation

if TYPE_CHECKING:
    from litellm.router_api import RoutingContext
else:
    RoutingContext = Any


def litellm_to_list(embeds: object) -> list[list[float]]:
    """Convert a LiteLLM embedding response to a list of embeddings.

    :param embeds: The LiteLLM embedding response.
    :return: A list of embeddings.
    """
    if not embeds or not isinstance(embeds, litellm.EmbeddingResponse) or not embeds.data:
        raise ValueError("No embeddings found in LiteLLM embedding response.")
    return [x["embedding"] for x in embeds.data]


def validate_auto_router_input_truncation(value: object) -> AutoRouterInputTruncation:
    """Validate that an auto-router input truncation mode is 'head' or 'tail'."""
    if value in ("head", "tail"):
        return value
    raise ValueError(f"Unsupported auto_router_input_truncation: {value!r}. Expected 'head' or 'tail'.")


class CustomDenseEncoder(DenseEncoder):
    model_config = ConfigDict(extra="allow")
    litellm_router_instance: ClassVar = RenamedRouterAttribute()  # deprecated: the router attribute before ``ctx``

    @renamed_router_param("litellm_router_instance")
    def __init__(self, ctx: Optional["RoutingContext"] = None, **kwargs) -> None:
        if "ctx" in kwargs:
            ctx = kwargs.pop("ctx")

        super().__init__(**kwargs)
        self.ctx = ctx


class LiteLLMRouterEncoder(CustomDenseEncoder, AsymmetricDenseMixin):
    """LiteLLM encoder class for generating embeddings using LiteLLM.

    The LiteLLMRouterEncoder class is a subclass of DenseEncoder and utilizes the LiteLLM Router SDK
    to generate embeddings for given documents. It supports all encoders supported by LiteLLM
    and supports customization of the score threshold for filtering or processing the embeddings.
    """

    type: str = "internal_litellm_router"

    @renamed_router_param("litellm_router_instance")
    def __init__(
        self,
        ctx: "RoutingContext",
        model_name: str,
        score_threshold: float | None = None,
        max_input_chars: int = 0,
        input_truncation: AutoRouterInputTruncation = DEFAULT_AUTO_ROUTER_INPUT_TRUNCATION,
    ) -> None:
        """Initialize the LiteLLMEncoder.

        :param ctx: The routing context of the owning router.
        :type ctx: RoutingContext
        :param model_name: The name of the embedding model to use. Must use LiteLLM naming
            convention (e.g. "openai/text-embedding-3-small" or "mistral/mistral-embed").
        :type model_name: str
        :param score_threshold: The score threshold for the embeddings.
        :type score_threshold: float
        :param max_input_chars: Longest doc, in characters, sent to the embedding model; anything
            longer is cut to this length. Opt-in, defaulting to 0 (send docs whole), because a
            caller that has to see the entire text to be correct must not be cut silently: a
            semantic guard that inspects only a prefix can be walked past with a benign opener.
            Callers that only rank text against short utterances, such as the auto-router, pass a
            limit so the encoder's context window cannot fail their request.
        :type max_input_chars: int
        :param input_truncation: Which end of an over-long doc to preserve when cutting to
            `max_input_chars` ("head" or "tail", defaulting to "head").
        :type input_truncation: AutoRouterInputTruncation
        """
        validated_truncation: Final = validate_auto_router_input_truncation(input_truncation)
        super().__init__(
            name=model_name,
            score_threshold=score_threshold if score_threshold is not None else 0.3,
        )
        self.model_name = model_name
        self.ctx = ctx
        self.max_input_chars = max_input_chars
        self.input_truncation: AutoRouterInputTruncation = validated_truncation

    def _clamp(self, docs: list[str]) -> list[str]:  # mutable-ok: embedding() takes `input: str | list`
        """Cut every doc to `max_input_chars`, keeping head or tail, or return them whole when unset.

        The head carries the ask often enough to place it against a route, while `tail` preserves
        instructions placed after pasted logs or code. A cut prompt still routes where an over-long
        one just errors out.
        """
        limit: Final = self.max_input_chars
        if limit <= 0:
            return docs
        clamped: Final = (
            [doc[-limit:] for doc in docs] if self.input_truncation == "tail" else [doc[:limit] for doc in docs]
        )
        if clamped != docs:
            verbose_router_logger.debug(
                "LiteLLMRouterEncoder: cut input to %s chars (%s) for embedding model %s",
                limit,
                self.input_truncation,
                self.model_name,
            )
        return clamped

    def __call__(self, docs: list[str], **kwargs: object) -> list[list[float]]:
        """Encode a list of text documents into embeddings using LiteLLM.

        :param docs: List of text documents to encode.
        :return: List of embeddings for each document."""
        return self.encode_queries(docs, **kwargs)

    async def acall(self, docs: list[str], **kwargs: object) -> list[list[float]]:
        """Encode a list of documents into embeddings using LiteLLM asynchronously.

        :param docs: List of documents to encode.
        :return: List of embeddings for each document."""
        return await self.aencode_queries(docs, **kwargs)

    def encode_queries(self, docs: list[str], **kwargs: object) -> list[list[float]]:
        if self.ctx is None:
            raise ValueError("ctx is not set")
        try:
            embeds: Final = self.ctx.embedding(input=self._clamp(docs), model=self.model_name, **kwargs)
            return litellm_to_list(embeds)
        except Exception as e:
            raise ValueError(f"{self.type.capitalize()} API call failed. Error: {e}") from e

    def encode_documents(self, docs: list[str], **kwargs: object) -> list[list[float]]:
        if self.ctx is None:
            raise ValueError("ctx is not set")
        try:
            embeds: Final = self.ctx.embedding(input=self._clamp(docs), model=self.model_name, **kwargs)
            return litellm_to_list(embeds)
        except Exception as e:
            raise ValueError(f"{self.type.capitalize()} API call failed. Error: {e}") from e

    async def aencode_queries(self, docs: list[str], **kwargs: object) -> list[list[float]]:
        if self.ctx is None:
            raise ValueError("ctx is not set")
        try:
            embeds: Final = await self.ctx.aembedding(input=self._clamp(docs), model=self.model_name, **kwargs)
            return litellm_to_list(embeds)
        except Exception as e:
            raise ValueError(f"{self.type.capitalize()} API call failed. Error: {e}") from e

    async def aencode_documents(self, docs: list[str], **kwargs: object) -> list[list[float]]:
        if self.ctx is None:
            raise ValueError("ctx is not set")
        try:
            embeds: Final = await self.ctx.aembedding(input=self._clamp(docs), model=self.model_name, **kwargs)
            return litellm_to_list(embeds)
        except Exception as e:
            raise ValueError(f"{self.type.capitalize()} API call failed. Error: {e}") from e
