import functools
import json
import os
from collections.abc import Mapping
from typing import Final

from pydantic import JsonValue, TypeAdapter
from typing_extensions import Self

import litellm
from litellm.litellm_core_utils.url_utils import encode_url_path_segment, join_api_base
from litellm.llms.base_llm.decisions.transformation import BaseDecisionsConfig, catalog_mode
from litellm.llms.gemini.decisions.transformation import GeminiDecisionsConfig, GeminiSystemOneConfig
from litellm.llms.vertex_ai.common_utils import (
    containing_multi_region,
    get_vertex_base_url,
    validate_vertex_location,
)
from litellm.llms.vertex_ai.credentials_source import VertexCredentialsJson, load_vertex_credentials_source
from litellm.llms.vertex_ai.vertex_llm_base import VertexBase
from litellm.secret_managers.main import get_secret_str
from litellm.types.utils import LlmProviders, is_decisions_model_mode, normalize_legacy_decisions_mode

_CREDENTIALS: Final[TypeAdapter[str | Mapping[str, JsonValue] | None]] = TypeAdapter(
    str | Mapping[str, JsonValue] | None
)
_OPTIONAL_TEXT: Final[TypeAdapter[str | None]] = TypeAdapter(str | None)
_AUTH: Final = VertexBase()
# Decisions is not served on single regions such as us-central1 (404 "Method not found"),
# so an unset location must not fall back to get_vertex_region's us-central1 default
# when the loaded cost map has no supported_regions for the model.
_DEFAULT_LOCATION: Final = "global"
_GOOGLE_AUTH_HEADERS: Final = frozenset({"authorization", "x-goog-api-key", "x-goog-user-project", "content-type"})
_API_VERSIONS: Final = frozenset({"v1", "v1beta1"})


def _versioned_api_base(api_base: str) -> str:
    trimmed: Final = api_base.rstrip("/")
    return trimmed if trimmed.rpartition("/")[2] in _API_VERSIONS else join_api_base(trimmed, "v1")


class _NoDefaultCredentialsProject(LookupError):
    pass


@functools.cache
def _found_default_credentials_project(vertex_auth: VertexBase) -> str:
    project: Final = vertex_auth.default_credentials_project()
    if project is None:
        raise _NoDefaultCredentialsProject
    return project


def _default_credentials_project(vertex_auth: VertexBase) -> str | None:
    try:
        return _found_default_credentials_project(vertex_auth)
    except _NoDefaultCredentialsProject:
        return None


class VertexAIDecisionsConfig(GeminiDecisionsConfig):
    """Gemini Decisions on Vertex AI: the Gemini wire format, with a Google OAuth token and a project URL."""

    api_key_env = ()
    api_base_env = ()
    api_key_required = False
    max_images = None

    def __init__(self, vertex_auth: VertexBase | None = None) -> None:
        self._vertex_auth = vertex_auth or _AUTH

    @classmethod
    def for_model(cls, model: str) -> Self | None:
        mode: Final = catalog_mode(model, LlmProviders.VERTEX_AI.value)
        if mode is None:
            return cls() if not model or "decision" in model.lower() else None
        return cls() if is_decisions_model_mode(normalize_legacy_decisions_mode(mode)) else None

    def systemone_config(self) -> BaseDecisionsConfig:
        return VertexAISystemOneConfig(self._vertex_auth)

    def get_default_api_base(self) -> str | None:
        return None

    def validate_client_connection(self, api_base: str | None, api_key: str | None) -> None:
        if api_base and not api_key:
            raise ValueError(
                "When sending api_base to Vertex AI Decisions, also send your own Google access token as api_key "
                "so the deployment's Google credentials never reach a custom host"
            )

    def resolve_connection(self, api_base: str | None, api_key: str | None) -> tuple[str | None, str | None]:
        return self.resolve_api_base(api_base), self.resolve_api_key(api_key)

    def served_location(self, model: str, litellm_params: Mapping[str, object]) -> str | None:
        requested: Final = VertexBase.safe_get_vertex_ai_location(litellm_params) or _DEFAULT_LOCATION
        return validate_vertex_location(VertexBase.get_vertex_region(containing_multi_region(requested), model))

    def resolve_call_api_base(
        self, api_base: str | None, model: str, litellm_params: Mapping[str, object]
    ) -> str | None:
        location: Final = self.served_location(model, litellm_params) or _DEFAULT_LOCATION
        project: Final = self._resolved_project(litellm_params)
        if project is None:
            raise ValueError(
                "Vertex AI Decisions needs a project: set vertex_project, litellm.vertex_project, VERTEXAI_PROJECT "
                "or GOOGLE_CLOUD_PROJECT, or use credentials that carry a project_id or quota_project_id"
            )
        return join_api_base(
            _versioned_api_base(api_base or get_vertex_base_url(location)),
            f"projects/{encode_url_path_segment(project, field_name='vertex_project')}/locations/{location}",
        )

    def get_complete_url(self, api_base: str, model: str) -> str:
        return join_api_base(api_base, "decisions")

    def validate_environment(
        self,
        headers: Mapping[str, str],
        model: str,
        api_key: str | None,
        litellm_params: Mapping[str, object],
    ) -> Mapping[str, str]:
        if api_key is not None:
            return self._google_headers(headers, api_key, self._resolved_project(litellm_params))
        token, project = self._access_token(litellm_params)
        return self._google_headers(headers, token, project)

    async def avalidate_environment(
        self,
        headers: Mapping[str, str],
        model: str,
        api_key: str | None,
        litellm_params: Mapping[str, object],
    ) -> Mapping[str, str]:
        if api_key is not None:
            return self._google_headers(headers, api_key, self._resolved_project(litellm_params))
        token, project = await self._vertex_auth.ensure_access_token_async(
            credentials=self._credentials(litellm_params),
            project_id=self._resolved_project(litellm_params),
            custom_llm_provider="vertex_ai",
        )
        return self._google_headers(headers, token, project)

    @staticmethod
    def _google_headers(headers: Mapping[str, str], token: str, project: str | None) -> Mapping[str, str]:
        return {
            **{key: value for key, value in headers.items() if key.lower() not in _GOOGLE_AUTH_HEADERS},
            "Authorization": f"Bearer {token}",
            **({"x-goog-user-project": project} if project else {}),
            "Content-Type": "application/json",
        }

    @staticmethod
    def _project(litellm_params: Mapping[str, object]) -> str | None:
        return (
            _OPTIONAL_TEXT.validate_python(litellm_params.get("vertex_project"))
            or _OPTIONAL_TEXT.validate_python(litellm_params.get("vertex_ai_project"))
            or litellm.vertex_project
            or get_secret_str("VERTEXAI_PROJECT")
        )

    @staticmethod
    def _credentials(litellm_params: Mapping[str, object]) -> str | None:
        credentials: Final = (
            _CREDENTIALS.validate_python(litellm_params.get("vertex_credentials"))
            or _CREDENTIALS.validate_python(litellm_params.get("vertex_ai_credentials"))
            or get_secret_str("VERTEXAI_CREDENTIALS")
        )
        return json.dumps(dict(credentials)) if isinstance(credentials, Mapping) else credentials

    def _resolved_project(self, litellm_params: Mapping[str, object]) -> str | None:
        return self._project(litellm_params) or self._credentials_project(litellm_params)

    def _credentials_project(self, litellm_params: Mapping[str, object]) -> str | None:
        """The project the credentials or ADC name, read without minting a token. A project ADC finds only through
        the metadata server or gcloud is kept for the process, and a failed lookup is retried on the next call."""
        credentials: Final = self._credentials(litellm_params)
        if credentials is not None:
            return self._json_credentials_project(credentials) or os.environ.get("GOOGLE_CLOUD_PROJECT")
        key_file: Final = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
        return (
            os.environ.get("GOOGLE_CLOUD_PROJECT")
            or (self._json_credentials_project(key_file) if key_file else None)
            or _default_credentials_project(self._vertex_auth)
        )

    @staticmethod
    def _json_credentials_project(credentials: str) -> str | None:
        source: Final = load_vertex_credentials_source(credentials)
        if not isinstance(source, VertexCredentialsJson):
            return None
        return _OPTIONAL_TEXT.validate_python(source.value.get("project_id")) or _OPTIONAL_TEXT.validate_python(
            source.value.get("quota_project_id")
        )

    def _access_token(self, litellm_params: Mapping[str, object]) -> tuple[str, str]:
        return self._vertex_auth.ensure_access_token(
            credentials=self._credentials(litellm_params),
            project_id=self._resolved_project(litellm_params),
            custom_llm_provider="vertex_ai",
        )


class VertexAISystemOneConfig(VertexAIDecisionsConfig, GeminiSystemOneConfig):
    pass
