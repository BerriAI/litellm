import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, Protocol, TypeVar
from urllib.parse import urlsplit

import litellm
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.vertex_ai.vertex_llm_base import VertexBase
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.vertex_ai import VERTEX_CREDENTIALS_TYPES

ANTHROPIC_GOOGLE_CLOUD: Final = "anthropic_google_cloud"
ANTHROPIC_GOOGLE_CLOUD_HOST: Final = "https://claude.googleapis.com"
ANTHROPIC_GOOGLE_CLOUD_LOCATION: Final = "global"
ANTHROPIC_GOOGLE_CLOUD_NON_REQUEST_PARAMS: Final = frozenset({"workspace_id"})
GOOGLE_CLOUD_DEPLOYMENT_KWARGS: Final = ("vertex_credentials", "vertex_project")
_HEADERS_THE_ROUTE_OWNS: Final = frozenset({"x-api-key", "authorization", "anthropic-workspace-id"})
_MESSAGES_ROUTE: Final = "v1/messages"
_PROJECT_IN_URL: Final = re.compile(r"/projects/([^/]+)/")

_HeaderValue: Final = TypeVar("_HeaderValue")


class GoogleAccessTokenSource(Protocol):
    def get_access_token(
        self, credentials: VERTEX_CREDENTIALS_TYPES | None, project_id: str | None
    ) -> tuple[str, str]: ...

    async def get_access_token_async(
        self, credentials: VERTEX_CREDENTIALS_TYPES | None, project_id: str | None
    ) -> tuple[str, str]: ...


SHARED_GOOGLE_ACCESS_TOKEN_SOURCE: Final[GoogleAccessTokenSource] = VertexBase()


def _first_str(sources: tuple[Mapping[str, object], ...], key: str) -> str | None:
    return next((value for source in sources if isinstance(value := source.get(key), str) and value), None)


def _project_in_url(url: str | None) -> str | None:
    match: Final = _PROJECT_IN_URL.search(url) if url else None
    return match.group(1) if match else None


def _credentials_of(value: object) -> VERTEX_CREDENTIALS_TYPES | None:
    if isinstance(value, str):
        return value or None
    if not isinstance(value, Mapping):
        return None
    return json.dumps(value) if value else None


def _messages_route(invoke_base: str) -> str:
    base: Final = invoke_base.rstrip("/")
    if urlsplit(base).path.endswith(f"/{_MESSAGES_ROUTE}"):
        return base
    return join_api_base(base, _MESSAGES_ROUTE)


@dataclass(frozen=True, slots=True)
class GoogleCloudDeployment:
    credentials: VERTEX_CREDENTIALS_TYPES | None
    project: str | None
    workspace_id: str | None
    names_its_target: bool

    @classmethod
    def from_params(cls, *sources: Mapping[str, object]) -> "GoogleCloudDeployment":
        own_project: Final = _first_str(sources, "vertex_project")
        own_workspace_id: Final = _first_str(sources, "workspace_id")
        return cls(
            credentials=next(
                (creds for source in sources if (creds := _credentials_of(source.get("vertex_credentials")))),
                None,
            ),
            project=own_project or get_secret_str("ANTHROPIC_GOOGLE_CLOUD_PROJECT"),
            workspace_id=own_workspace_id or get_secret_str("ANTHROPIC_GOOGLE_CLOUD_WORKSPACE_ID"),
            names_its_target=bool(own_project or own_workspace_id),
        )

    def configured_api_base(self, api_base: str | None) -> str | None:
        if api_base or self.names_its_target:
            return api_base
        return get_secret_str("ANTHROPIC_GOOGLE_CLOUD_BASE_URL")

    def required_workspace_id(self, model: str) -> str:
        if self.workspace_id is None:
            raise litellm.AuthenticationError(
                message=(
                    "Missing workspace for Claude on Google Cloud. Pass `workspace_id` in litellm_params "
                    "or set the ANTHROPIC_GOOGLE_CLOUD_WORKSPACE_ID environment variable."
                ),
                llm_provider=ANTHROPIC_GOOGLE_CLOUD,
                model=model,
            )
        return self.workspace_id

    def token_project(self, api_base: str | None) -> str | None:
        return self.project or _project_in_url(self.configured_api_base(api_base))

    def invoke_base(self, project: str, model: str) -> str:
        return (
            f"{ANTHROPIC_GOOGLE_CLOUD_HOST}/v1/projects/{project}/locations/{ANTHROPIC_GOOGLE_CLOUD_LOCATION}"
            f"/workspaces/{self.required_workspace_id(model)}/invoke"
        )


@dataclass(frozen=True, slots=True)
class AnthropicGoogleCloudAuth:
    token_source: GoogleAccessTokenSource

    def access_token(self, api_key: str | None, api_base: str | None, deployment: GoogleCloudDeployment) -> str:
        if api_key:
            return api_key
        return self.token_source.get_access_token(deployment.credentials, deployment.token_project(api_base))[0]

    async def aaccess_token(self, api_key: str | None, api_base: str | None, deployment: GoogleCloudDeployment) -> str:
        if api_key:
            return api_key
        return (
            await self.token_source.get_access_token_async(deployment.credentials, deployment.token_project(api_base))
        )[0]

    def api_base(self, api_base: str | None, deployment: GoogleCloudDeployment, model: str) -> str:
        if configured := deployment.configured_api_base(api_base):
            return configured
        deployment.required_workspace_id(model)
        project: Final = (
            deployment.project or self.token_source.get_access_token(deployment.credentials, deployment.project)[1]
        )
        return deployment.invoke_base(project, model)

    async def aapi_base(self, api_base: str | None, deployment: GoogleCloudDeployment, model: str) -> str:
        if configured := deployment.configured_api_base(api_base):
            return configured
        deployment.required_workspace_id(model)
        project: Final = (
            deployment.project
            or (await self.token_source.get_access_token_async(deployment.credentials, deployment.project))[1]
        )
        return deployment.invoke_base(project, model)

    def messages_url(self, api_base: str | None, deployment: GoogleCloudDeployment, model: str) -> str:
        return _messages_route(self.api_base(api_base, deployment, model))


def without_route_owned_headers(headers: Mapping[str, _HeaderValue]) -> Mapping[str, _HeaderValue]:
    return {name: value for name, value in headers.items() if name.lower() not in _HEADERS_THE_ROUTE_OWNS}


def without_non_request_params(params: Mapping[str, object]) -> Mapping[str, object]:
    return {key: value for key, value in params.items() if key not in ANTHROPIC_GOOGLE_CLOUD_NON_REQUEST_PARAMS}
