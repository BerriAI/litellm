"""
Transformation utilities for Vertex AI RAG Engine.

Handles transforming LiteLLM's unified formats to Vertex AI RAG Engine API format.
"""

from typing import Final

from typing_extensions import ReadOnly, TypedDict

from litellm._logging import verbose_logger
from litellm.constants import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE
from litellm.llms.vertex_ai.vertex_llm_base import VertexBase
from litellm.types.rag import RAGChunkingStrategy


class VertexRAGChunkingConfig(TypedDict):
    chunk_size: ReadOnly[int]
    chunk_overlap: ReadOnly[int]


class VertexRAGTransformationConfig(TypedDict):
    chunking_config: ReadOnly[VertexRAGChunkingConfig]


class VertexAIRAGTransformation(VertexBase):
    """
    Transformation class for Vertex AI RAG Engine API.

    Handles:
    - Converting unified chunking_strategy to Vertex AI format
    - Building import request payloads
    - Transforming responses
    """

    def __init__(self):
        super().__init__()

    def transform_chunking_strategy_to_vertex_format(
        self,
        chunking_strategy: RAGChunkingStrategy | None,
    ) -> VertexRAGTransformationConfig:
        """
        Transform LiteLLM's unified chunking_strategy to Vertex AI RAG format.

        LiteLLM format (RAGChunkingStrategy):
            {
                "chunk_size": 1000,
                "chunk_overlap": 200,
                "separators": ["\n\n", "\n", " ", ""]
            }

        Vertex AI RAG format (TransformationConfig):
            {
                "chunking_config": {
                    "chunk_size": 1000,
                    "chunk_overlap": 200
                }
            }

        Note: Vertex AI doesn't support custom separators in the same way,
        so we only transform chunk_size and chunk_overlap.
        """
        if not chunking_strategy:
            return {
                "chunking_config": {
                    "chunk_size": DEFAULT_CHUNK_SIZE,
                    "chunk_overlap": DEFAULT_CHUNK_OVERLAP,
                }
            }

        chunk_size: Final = chunking_strategy.get("chunk_size", DEFAULT_CHUNK_SIZE)
        chunk_overlap: Final = chunking_strategy.get("chunk_overlap", DEFAULT_CHUNK_OVERLAP)

        # Log if separators are provided (not supported by Vertex AI)
        if chunking_strategy.get("separators"):
            verbose_logger.warning(
                "Vertex AI RAG Engine does not support custom separators. The 'separators' parameter will be ignored."
            )

        return {
            "chunking_config": {
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
            }
        }

    def get_auth_headers(
        self,
        vertex_credentials: str | None = None,
        vertex_project: str | None = None,
    ) -> dict[str, str]:
        """
        Get authentication headers for Vertex AI API calls.

        Uses the base class method to get credentials.
        """
        credentials: Final = self.get_vertex_ai_credentials({"vertex_credentials": vertex_credentials})
        project: Final = vertex_project or self.get_vertex_ai_project({})

        access_token, _ = self._ensure_access_token(
            credentials=credentials,
            project_id=project,
            custom_llm_provider="vertex_ai",
        )

        return {
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json",
        }
