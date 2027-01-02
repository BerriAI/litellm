"""
Calling logic for Databricks embeddings
"""

import os
from collections.abc import Mapping
from typing import Final

from litellm.litellm_core_utils.clientside_credential_handler import client_chose_api_base
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.utils import EmbeddingResponse

from ...openai_like.embedding.handler import CallLogger, OpenAILikeEmbeddingHandler
from ..common_utils import DatabricksBase, refuses_env_credentials


class DatabricksEmbeddingHandler(OpenAILikeEmbeddingHandler, DatabricksBase):
    def embedding(
        self,
        model: str,
        input: list,
        timeout: float,
        logging_obj: CallLogger,
        api_key: str | None,
        api_base: str | None,
        optional_params: dict,
        model_response: EmbeddingResponse | None = None,
        client: AsyncHTTPHandler | HTTPHandler | None = None,
        aembedding: bool | None = None,
        custom_endpoint: bool | None = None,
        headers: dict[str, str] | None = None,
        drop_params: bool = False,
        litellm_params: Mapping[str, object] | None = None,
    ) -> EmbeddingResponse:
        # Check for custom user agent in optional_params or environment
        # This allows partners building on LiteLLM to set their own telemetry
        # Use pop() to remove these keys so they don't get sent to the API
        custom_user_agent: Final = (
            optional_params.pop("user_agent", None)
            or optional_params.pop("databricks_user_agent", None)
            or os.getenv("LITELLM_USER_AGENT")
            or os.getenv("DATABRICKS_USER_AGENT")
        )

        chose_api_base: Final = refuses_env_credentials(client_chose_api_base(litellm_params), api_base)
        resolved_api_key: Final = self.resolve_api_key(api_key, chose_api_base)
        api_base, headers = self.databricks_validate_environment(
            api_base=api_base,
            api_key=resolved_api_key,
            endpoint_type="embeddings",
            custom_endpoint=custom_endpoint,
            headers=headers,
            custom_user_agent=custom_user_agent,
            client_chose_api_base=chose_api_base,
        )
        return super().embedding(
            model=model,
            input=input,
            timeout=timeout,
            logging_obj=logging_obj,
            api_key=resolved_api_key,
            api_base=api_base,
            optional_params=optional_params,
            model_response=model_response,
            client=client,
            aembedding=aembedding,
            custom_endpoint=True,
            headers=headers,
            drop_params=drop_params,
        )
