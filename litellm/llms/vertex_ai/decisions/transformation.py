import re
from collections.abc import Mapping
from typing import Final

from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.decisions.transformation import BaseDecisionsConfig
from litellm.llms.gemini.decisions.transformation import GeminiSystemOneConfig
from litellm.llms.vertex_ai.common_utils import get_vertex_base_url
from litellm.llms.vertex_ai.vertex_llm_base import VertexBase

_VERTEX: Final = VertexBase()


def _valid_project_id(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_-]+", value) is not None


class VertexAIDecisionsConfig(GeminiSystemOneConfig):
    path = "/decisions"
    api_key_required = False
    api_key_env = ()
    api_base_env = ()

    def __init__(self, params: Mapping[str, object]) -> None:
        self.project: Final = VertexBase.safe_get_vertex_ai_project(  # pyright: ignore[reportUnknownMemberType]  # untyped VertexBase parameter
            dict(params)
        )
        self.location: Final = VertexBase.safe_get_vertex_ai_location(params) or "global"

    def systemone_config(self) -> BaseDecisionsConfig:
        return self

    def validate_client_connection(self, api_base: str | None, api_key: str | None) -> None:
        if api_base:
            raise ValueError("Vertex AI Decisions uses vertex_project and vertex_location instead of api_base")

    def get_default_api_base(self) -> str:
        if not self.project:
            raise ValueError("Vertex AI Decisions requires vertex_project or VERTEXAI_PROJECT")
        if not _valid_project_id(self.project):
            raise ValueError("Invalid vertex_project format")
        host: Final = get_vertex_base_url(self.location)
        return f"{host}/v1beta1/projects/{self.project}/locations/{self.location}"

    def get_complete_url(self, api_base: str, model: str) -> str:
        return join_api_base(api_base, self.path)

    @staticmethod
    def _credentials(params: Mapping[str, object]) -> str | None:
        return VertexBase.safe_get_vertex_ai_credentials(  # pyright: ignore[reportUnknownMemberType]  # VertexBase takes an untyped dict
            dict(params)
        )

    @staticmethod
    def _headers(headers: Mapping[str, str], token: str, project: str) -> Mapping[str, str]:
        return {
            **{
                key: value
                for key, value in headers.items()
                if key.lower() not in {"authorization", "content-type", "host", "x-goog-api-key", "x-goog-user-project"}
            },
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "X-Goog-User-Project": project,
        }

    def validate_environment(
        self,
        headers: Mapping[str, str],
        model: str,
        api_key: str | None,
        litellm_params: Mapping[str, object],
    ) -> Mapping[str, str]:
        token, project = _VERTEX.ensure_access_token(self._credentials(litellm_params), self.project, "vertex_ai")
        return self._headers(headers, token, project)

    async def avalidate_environment(
        self,
        headers: Mapping[str, str],
        model: str,
        api_key: str | None,
        litellm_params: Mapping[str, object],
    ) -> Mapping[str, str]:
        token, project = await _VERTEX.ensure_access_token_async(
            self._credentials(litellm_params), self.project, "vertex_ai"
        )
        return self._headers(headers, token, project)
