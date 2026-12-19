from typing import Final

import pytest
import respx

import litellm
from litellm.rag.ingestion.vertex_ai_ingestion import VertexAIRAGIngestion

_OPERATION: Final = "projects/test-project/locations/us-central1/operations/123"


@pytest.mark.asyncio
async def test_finished_operation_without_a_corpus_name_keeps_the_reply_out_of_the_error(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    respx_mock.get(f"https://us-central1-aiplatform.googleapis.com/v1beta1/{_OPERATION}").respond(
        200, json={"name": _OPERATION, "done": True, "metadata": {"note": "CANARY-REPLY-TEXT"}, "response": {}}
    )
    ingestion: Final = VertexAIRAGIngestion(
        {
            "vector_store": {
                "custom_llm_provider": "vertex_ai",
                "vertex_project": "test-project",
                "vertex_location": "us-central1",
            }
        }
    )

    with pytest.raises(Exception, match=r"^No corpus name in operation response$"):
        await ingestion._poll_operation(operation_name=_OPERATION, access_token="test-token", max_retries=1)
