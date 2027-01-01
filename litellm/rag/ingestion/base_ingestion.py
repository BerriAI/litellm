"""
Base RAG Ingestion class.

Provides abstract methods for:
- OCR
- Chunking
- Embedding
- Vector Store operations

Providers can inherit and override methods as needed.
"""

from __future__ import annotations

import base64
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Final, Protocol, cast

from typing_extensions import ReadOnly

import litellm
from litellm._logging import redact_aws_sigv4_echoes, verbose_logger
from litellm._uuid import uuid4
from litellm.constants import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE
from litellm.litellm_core_utils.core_helpers import has_attributes, require_attributes
from litellm.litellm_core_utils.url_utils import async_safe_get
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,
    header_value,
    httpxSpecialProvider,
)
from litellm.rag.ingestion.file_parsers import extract_text_from_pdf
from litellm.rag.text_splitters import RecursiveCharacterTextSplitter
from litellm.types.rag import RAGChunkingStrategy, RAGIngestOptions, RAGIngestResponse

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable, Mapping

    from litellm import Router


class RAGIngestBadRequestError(ValueError):
    status_code: Final = 400


class _ChunkingStrategyWithType(RAGChunkingStrategy, total=False):
    type: ReadOnly[str]


class _OcrRouter(Protocol):
    @property
    def aocr(self) -> Callable[..., Awaitable[object]]: ...


class _OcrPages(Protocol):
    @property
    def pages(self) -> Iterable[object]: ...


class _OcrPage(Protocol):
    @property
    def markdown(self) -> str: ...


def _vector_store_provider(vector_store_config: Mapping[str, object]) -> object:
    return vector_store_config.get("custom_llm_provider", "openai")


def _default_chunk_overlap(chunk_size: int) -> int:
    return DEFAULT_CHUNK_OVERLAP if DEFAULT_CHUNK_OVERLAP < chunk_size else chunk_size // 5


class BaseRAGIngestion(ABC):
    """
    Base class for RAG ingestion.

    Providers should inherit from this class and override methods as needed.
    For example, OpenAI handles embedding internally when attaching files to
    vector stores, so it overrides the embedding step to be a no-op.
    """

    supports_existing_file_id: bool = False

    def __init__(
        self,
        ingest_options: RAGIngestOptions,
        router: Router | None = None,
    ):
        self.ingest_options = ingest_options
        self.router = router
        self.ingest_id = f"ingest_{uuid4()}"

        # Extract configs from options
        self.ocr_config = ingest_options.get("ocr")
        self.chunking_strategy: RAGChunkingStrategy | _ChunkingStrategyWithType = ingest_options.get(
            "chunking_strategy"
        ) or {"type": "auto"}
        self.embedding_config = ingest_options.get("embedding")
        self.vector_store_config: dict[str, Any] = cast(dict[str, Any], ingest_options.get("vector_store") or {})
        self.ingest_name = ingest_options.get("name")

        # Load credentials from litellm_credential_name if provided in vector_store config
        self._load_credentials_from_config()

    def _load_credentials_from_config(self) -> None:
        """
        Load credentials from litellm_credential_name if provided in vector_store config.

        This allows users to specify a credential name in the vector_store config
        which will be resolved from litellm.credential_list. When a stored
        credential is used, its values take precedence over caller-supplied
        equivalents so endpoint and identity fields stay consistent with the
        credential definition.
        """
        from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
        from litellm.utils import names_unloaded_credential, unloaded_credential_error

        credential_name: Final = self.vector_store_config.get("litellm_credential_name")
        if names_unloaded_credential(self.vector_store_config):
            raise unloaded_credential_error(self.vector_store_config)
        if isinstance(credential_name, str) and credential_name and litellm.credential_list:
            credential_values: Final = CredentialAccessor.get_credential_values(credential_name)
            if not credential_values:
                return
            for key, value in credential_values.items():
                self.vector_store_config[key] = value
            for key in (
                "api_base",
                "aws_sts_endpoint",
                "aws_web_identity_token",
            ):
                if key in self.vector_store_config and key not in credential_values:
                    del self.vector_store_config[key]

    @property
    def custom_llm_provider(self) -> object:
        """Get the vector store provider."""
        return _vector_store_provider(self.vector_store_config)

    async def upload(
        self,
        file_data: tuple[str, bytes, str] | None = None,
        file_url: str | None = None,
        file_id: str | None = None,
    ) -> tuple[str | None, bytes | None, str | None, str | None]:
        """
        Upload / prepare file for ingestion.

        Args:
            file_data: Tuple of (filename, content_bytes, content_type)
            file_url: URL to fetch file from
            file_id: Existing file ID to use

        Returns:
            Tuple of (filename, file_content, content_type, existing_file_id)
        """
        if file_data:
            filename, file_content, content_type = file_data
            return filename, file_content, content_type, None

        if file_url:
            http_client: Final = get_async_httpx_client(llm_provider=httpxSpecialProvider.RAG)
            response: Final = await async_safe_get(http_client, file_url)
            response.raise_for_status()
            file_content = response.content
            filename = file_url.split("/")[-1] or "document"
            content_type_header: Final = header_value(response.headers, "content-type")
            content_type = "application/octet-stream" if content_type_header is None else content_type_header
            return filename, file_content, content_type, None

        if file_id:
            return None, None, None, file_id

        raise ValueError("Must provide file_data, file_url, or file_id")

    async def ocr(
        self,
        file_content: bytes | None,
        content_type: str | None,
    ) -> str | None:
        """
        Perform OCR on file content to extract text.

        Args:
            file_content: Raw file bytes
            content_type: MIME type of the file

        Returns:
            Extracted text or None if OCR not configured/needed
        """
        if not self.ocr_config or not file_content:
            return None

        ocr_model: Final = self.ocr_config.get("model", "mistral/mistral-ocr-latest")

        # Determine document type
        if content_type and "image" in content_type:
            doc_type, url_key = "image_url", "image_url"
        else:
            doc_type, url_key = "document_url", "document_url"

        # Encode as base64 data URL
        b64_content: Final = base64.b64encode(file_content).decode("utf-8")
        data_url: Final = f"data:{content_type};base64,{b64_content}"

        # Use router if available
        if self.router is not None:
            ocr_router: Final = require_attributes(self.router, _OcrRouter, "aocr")
            ocr_response = await ocr_router.aocr(
                model=ocr_model,
                document={"type": doc_type, url_key: data_url},
            )
        else:
            ocr_response = await litellm.aocr(
                model=ocr_model,
                document={"type": doc_type, url_key: data_url},
            )

        # Extract text from pages
        if has_attributes(ocr_response, _OcrPages, "pages") and ocr_response.pages:
            return "\n\n".join(
                page.markdown for page in ocr_response.pages if has_attributes(page, _OcrPage, "markdown")
            )

        return None

    def chunk(
        self,
        text: str | None,
        file_content: bytes | None,
        ocr_was_used: bool,
    ) -> list[str]:
        """
        Split text into chunks using RecursiveCharacterTextSplitter.

        Args:
            text: Text from OCR (if used)
            file_content: Raw file content bytes
            ocr_was_used: Whether OCR was performed

        Returns:
            List of text chunks
        """
        # Get text to chunk
        text_to_chunk: str | None = None
        if text:
            text_to_chunk = text
        elif file_content and not ocr_was_used:
            # Try UTF-8 decode first
            try:
                text_to_chunk = file_content.decode("utf-8")
            except UnicodeDecodeError:
                # Check if it's a PDF and try to extract text
                if file_content.startswith(b"%PDF"):
                    verbose_logger.debug("PDF detected, attempting text extraction")
                    text_to_chunk = extract_text_from_pdf(file_content)
                    if not text_to_chunk:
                        verbose_logger.debug(
                            "PDF text extraction failed. Install 'pypdf' or 'PyPDF2' for PDF support, "
                            "or enable OCR with a vision model."
                        )
                        return []
                else:
                    verbose_logger.debug("Binary file detected, skipping text chunking")
                    return []

        if not text_to_chunk:
            return []

        # Extract RecursiveCharacterTextSplitter args
        splitter_args: Final = self.chunking_strategy or {}
        chunk_size: Final = splitter_args.get("chunk_size", DEFAULT_CHUNK_SIZE)
        chunk_overlap: Final = splitter_args.get("chunk_overlap", _default_chunk_overlap(chunk_size))
        separators: Final = splitter_args.get("separators", None)

        text_splitter: Final = (
            RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap, separators=separators)
            if separators
            else RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        )
        return text_splitter.split_text(text_to_chunk)

    async def embed(
        self,
        chunks: list[str],
    ) -> list[list[float]] | None:
        """
        Generate embeddings for text chunks.

        Args:
            chunks: List of text chunks

        Returns:
            List of embeddings or None
        """
        if not self.embedding_config or not chunks:
            return None

        embedding_model: Final = self.embedding_config.get("model", "text-embedding-3-small")

        if self.router is not None:
            response = await self.router.aembedding(model=embedding_model, input=chunks)
        else:
            response = await litellm.aembedding(model=embedding_model, input=chunks)

        return [item["embedding"] for item in response.data]

    @abstractmethod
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
        Store content in vector store.

        This method must be implemented by provider-specific subclasses.

        Args:
            file_content: Raw file bytes
            filename: Name of the file
            content_type: MIME type
            chunks: Text chunks (if chunking was done locally)
            embeddings: Embeddings (if embedding was done locally)
            existing_file_id: Provider file ID supplied by the caller, if any

        Returns:
            Tuple of (vector_store_id, file_id)
        """

    async def ingest(
        self,
        file_data: tuple[str, bytes, str] | None = None,
        file_url: str | None = None,
        file_id: str | None = None,
    ) -> RAGIngestResponse:
        """
        Execute the full ingestion pipeline.

        Args:
            file_data: Tuple of (filename, content_bytes, content_type)
            file_url: URL to fetch file from
            file_id: Existing file ID to use

        Returns:
            RAGIngestResponse with status and IDs

        Raises:
            ValueError: If no input source is provided
        """
        # Step 1: Upload (raises ValueError if no input provided)
        filename, file_content, content_type, existing_file_id = await self.upload(
            file_data=file_data,
            file_url=file_url,
            file_id=file_id,
        )

        if existing_file_id and not self.supports_existing_file_id:
            return RAGIngestResponse(
                id=self.ingest_id,
                status="failed",
                vector_store_id="",
                file_id=None,
                error=f"{self.__class__.__name__} does not support ingesting an existing file_id. "
                "Upload file data or provide file_url instead.",
                error_status_code=400,
            )

        try:
            # Step 2: OCR (optional)
            extracted_text: Final = await self.ocr(
                file_content=file_content,
                content_type=content_type,
            )

            # Step 3: Chunking
            chunks: Final = self.chunk(
                text=extracted_text,
                file_content=file_content,
                ocr_was_used=self.ocr_config is not None,
            )

            # Step 4: Embedding (optional - some providers handle this internally)
            embeddings: Final = await self.embed(chunks=chunks)

            # Step 5: Store in vector store
            vector_store_id, result_file_id = await self.store(
                file_content=file_content,
                filename=filename,
                content_type=content_type,
                chunks=chunks,
                embeddings=embeddings,
                existing_file_id=existing_file_id,
            )

            return RAGIngestResponse(
                id=self.ingest_id,
                status="completed",
                vector_store_id=vector_store_id or "",
                file_id=result_file_id or existing_file_id,
            )

        except Exception as e:
            verbose_logger.exception("RAG Pipeline failed: %s", e)
            error_status_code: Final[object] = getattr(e, "status_code", None)
            return RAGIngestResponse(
                id=self.ingest_id,
                status="failed",
                vector_store_id="",
                file_id=None,
                error=redact_aws_sigv4_echoes(str(e)),
                error_status_code=error_status_code if isinstance(error_status_code, int) else None,
            )
