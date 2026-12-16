import re
from collections.abc import Mapping
from typing import Final
from urllib.parse import urlparse

from pydantic import TypeAdapter

from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.decisions.transformation import BaseDecisionsConfig
from litellm.llms.gemini.decisions.transformation import GeminiSystemOneConfig
from litellm.llms.vertex_ai.common_utils import get_vertex_base_url
from litellm.llms.vertex_ai.credentials_source import (
    VertexCredentialsJson,
    load_vertex_credentials_source,
    raise_vertex_credentials_failure,
)
from litellm.llms.vertex_ai.vertex_llm_base import VertexBase, graft_default_vertex_path

_VERTEX: Final = VertexBase()
_PROJECT_ID: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9.:_-]*")
_JSON_OBJECT: Final = TypeAdapter(dict[str, object])


def _project_in_json(value: Mapping[str, object]) -> str | None:
    project: Final = value.get("project_id") or value.get("quota_project_id")
    return project if isinstance(project, str) else None


def _project_in_credentials(credentials: object) -> str | None:
    if isinstance(credentials, str):
        source: Final = load_vertex_credentials_source(credentials)
        if not isinstance(source, VertexCredentialsJson):
            raise_vertex_credentials_failure(source)
        return _project_in_json(source.value)
    if isinstance(credentials, dict):
        return _project_in_json(_JSON_OBJECT.validate_python(credentials))
    return None


def _is_inline_credentials(credentials: object) -> bool:
    return isinstance(credentials, dict) or (isinstance(credentials, str) and credentials.lstrip().startswith("{"))


class VertexAIDecisionsConfig(GeminiSystemOneConfig):
    path = "/decisions"
    api_key_required = False
    api_key_env = ()
    api_base_env = ()

    def __init__(self, model: str, params: Mapping[str, object]) -> None:
        self.model: Final = model
        self.project: Final = VertexBase.safe_get_vertex_ai_project(  # pyright: ignore[reportUnknownMemberType]  # untyped VertexBase parameter
            dict(params)
        )
        self.location: Final = VertexBase.get_vertex_region(
            VertexBase.safe_get_vertex_ai_location(params) or "global", model
        )
        self.credentials: Final = VertexBase.safe_get_vertex_ai_credentials(  # pyright: ignore[reportUnknownMemberType]  # untyped VertexBase parameter
            dict(params)
        )
        self.caller_credentials: Final = params.get("vertex_credentials")

    def systemone_config(self) -> BaseDecisionsConfig:
        return self

    def validate_client_connection(self, api_base: str | None, api_key: str | None) -> None:
        if api_base and not _is_inline_credentials(self.caller_credentials):
            raise ValueError(
                "When sending api_base to Vertex AI Decisions, also send your own vertex_credentials as inline JSON "
                "so the deployment's Google credentials never reach a custom host"
            )

    def resolve_connection(self, api_base: str | None, api_key: str | None) -> tuple[str | None, str | None]:
        return self.resolve_api_base(api_base), self.resolve_api_key(api_key)

    def resolve_api_base(self, api_base: str | None) -> str:
        if not api_base:
            return self.get_default_api_base()
        path: Final = urlparse(api_base).path
        if path in ("", "/"):
            return join_api_base(api_base, urlparse(self.get_default_api_base()).path)
        if path.rstrip("/") in ("/v1", "/v1beta1"):
            return graft_default_vertex_path(api_base, self.get_default_api_base())
        return api_base

    def get_default_api_base(self) -> str:
        project: Final = (
            self.project or _project_in_credentials(self.credentials) or self._project_in_default_credentials()
        )
        if not project:
            raise ValueError(
                "Vertex AI Decisions requires vertex_project, VERTEXAI_PROJECT, a project_id in vertex_credentials, "
                "or default credentials that name a project"
            )
        if _PROJECT_ID.fullmatch(project) is None:
            raise ValueError("Invalid vertex_project format")
        host: Final = get_vertex_base_url(self.location)
        return f"{host}/v1/projects/{project}/locations/{self.location}"

    def _project_in_default_credentials(self) -> str | None:
        if self.credentials is not None:
            return None
        try:
            return _VERTEX.ensure_access_token(None, None, "vertex_ai")[1]
        except ValueError:
            return None

    def get_complete_url(self, api_base: str, model: str) -> str:
        return join_api_base(api_base, self.path)

    @staticmethod
    def _headers(headers: Mapping[str, str], token: str, project: str) -> Mapping[str, str]:
        configured: Final = {
            key: value
            for key, value in headers.items()
            if key.lower() not in {"authorization", "content-type", "host", "x-goog-api-key"}
        }
        billing: Final = (
            {} if any(key.lower() == "x-goog-user-project" for key in configured) else {"X-Goog-User-Project": project}
        )
        return {
            **billing,
            **configured,
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }

    def validate_environment(
        self,
        headers: Mapping[str, str],
        model: str,
        api_key: str | None,
        litellm_params: Mapping[str, object],
    ) -> Mapping[str, str]:
        token, project = _VERTEX.ensure_access_token(self.credentials, self.project, "vertex_ai")
        return self._headers(headers, token, project)

    async def avalidate_environment(
        self,
        headers: Mapping[str, str],
        model: str,
        api_key: str | None,
        litellm_params: Mapping[str, object],
    ) -> Mapping[str, str]:
        token, project = await _VERTEX.ensure_access_token_async(self.credentials, self.project, "vertex_ai")
        return self._headers(headers, token, project)
