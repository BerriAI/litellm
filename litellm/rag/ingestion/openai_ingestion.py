"""
OpenAI-specific RAG Ingestion implementation.

OpenAI handles embedding internally when files are attached to vector stores,
so this implementation skips the embedding step and directly uploads files.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

from pydantic import ConfigDict, TypeAdapter, with_config
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm.rag.ingestion.base_ingestion import BaseRAGIngestion, RAGIngestBadRequestError
from litellm.types.utils import provider_oauth_litellm_params
from litellm.vector_store_files.main import acreate as vector_store_file_acreate
from litellm.vector_stores.main import acreate as vector_store_acreate

if TYPE_CHECKING:
    from litellm import Router
    from litellm.types.rag import RAGIngestOptions


@with_config(ConfigDict(strict=True, hide_input_in_errors=True))
class _OAuthSettings(TypedDict, total=False):
    oauth_client_credentials: ReadOnly[bool]
    oauth_token_url: ReadOnly[str]
    oauth_client_id: ReadOnly[str]
    oauth_client_secret: ReadOnly[str]
    oauth_scope: ReadOnly[str]


_OAUTH_SETTINGS: Final = TypeAdapter(_OAuthSettings)


def _oauth_settings(vector_store_config: Mapping[str, object]) -> _OAuthSettings:
    return _OAUTH_SETTINGS.validate_python(
        {
            key: vector_store_config[key]
            for key in provider_oauth_litellm_params
            if vector_store_config.get(key) is not None
        }
    )


class OpenAIRAGIngestion(BaseRAGIngestion):
    """
    OpenAI-specific RAG ingestion.

    Key differences from base:
    - Embedding is handled by OpenAI when attaching files to vector stores
    - Files are uploaded and attached to vector stores directly
    - Chunking is done by OpenAI's vector store (uses 'auto' strategy)
    """

    supports_existing_file_id = True

    def __init__(
        self,
        ingest_options: RAGIngestOptions,
        router: Router | None = None,
    ):
        super().__init__(ingest_options=ingest_options, router=router)

    async def embed(
        self,
        chunks: list[str],
    ) -> list[list[float]] | None:
        """
        OpenAI handles embedding internally - skip this step.

        Returns:
            None (OpenAI embeds when files are attached to vector store)
        """
        # OpenAI handles embedding when files are attached to vector stores
        return None

    async def store(
        self,
        file_content: bytes | None,
        filename: str | None,
        content_type: str | None,
        chunks: list[str],
        embeddings: list[list[float]] | None,
        existing_file_id: str | None = None,
    ) -> tuple[str | None, str | None]:
        """
        Store content in OpenAI vector store.

        OpenAI workflow:
        1. Create vector store (if not provided)
        2. Upload file to OpenAI
        3. Attach file to vector store (OpenAI handles chunking/embedding)

        Args:
            file_content: Raw file bytes
            filename: Name of the file
            content_type: MIME type
            chunks: Ignored - OpenAI handles chunking
            embeddings: Ignored - OpenAI handles embedding
            existing_file_id: Existing OpenAI file ID to attach

        Returns:
            Tuple of (vector_store_id, file_id)
        """
        vector_store_id = self.vector_store_config.get("vector_store_id")
        ttl_days: Final = self.vector_store_config.get("ttl_days")

        # Get credentials from vector_store_config (loaded from litellm_credential_name if provided)
        api_key: Final = self.vector_store_config.get("api_key")
        api_base: Final = self.vector_store_config.get("api_base")
        oauth_settings: Final = _oauth_settings(self.vector_store_config)

        if existing_file_id and not vector_store_id:
            raise RAGIngestBadRequestError("vector_store_id is required when ingesting an existing file_id")

        # Create vector store if not provided
        if not vector_store_id:
            expires_after: Final = {"anchor": "last_active_at", "days": ttl_days} if ttl_days else None
            create_response: Final = await vector_store_acreate(
                name=self.ingest_name or "litellm-rag-ingest",
                custom_llm_provider="openai",
                expires_after=expires_after,
                api_key=api_key,
                api_base=api_base,
                **oauth_settings,
            )
            vector_store_id = create_response.get("id")

        if existing_file_id and vector_store_id:
            await vector_store_file_acreate(
                vector_store_id=vector_store_id,
                file_id=existing_file_id,
                custom_llm_provider="openai",
                chunking_strategy=self.chunking_strategy,
                api_key=api_key,
                api_base=api_base,
                **oauth_settings,
            )
            return vector_store_id, existing_file_id

        # Upload file and attach to vector store
        result_file_id = None
        if file_content is not None and filename and vector_store_id:
            # Upload file to OpenAI
            file_response: Final = await litellm.acreate_file(
                file=(
                    filename,
                    file_content,
                    content_type or "application/octet-stream",
                ),
                purpose="assistants",
                custom_llm_provider="openai",
                api_key=api_key,
                api_base=api_base,
                **oauth_settings,
            )
            result_file_id = file_response.id

            # Attach file to vector store (OpenAI handles chunking/embedding)
            await vector_store_file_acreate(
                vector_store_id=vector_store_id,
                file_id=result_file_id,
                custom_llm_provider="openai",
                chunking_strategy=self.chunking_strategy,
                api_key=api_key,
                api_base=api_base,
                **oauth_settings,
            )

        return vector_store_id, result_file_id
