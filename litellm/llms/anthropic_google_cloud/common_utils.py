import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, Protocol, TypeVar
from urllib.parse import urlsplit, urlunsplit

import httpx2 as httpx

import litellm
from litellm.exceptions import AuthenticationError
from litellm.litellm_core_utils.attribute_shapes import has_attributes
from litellm.litellm_core_utils.clientside_credential_handler import DISABLE_WORKLOAD_IDENTITY_PARAM
from litellm.llms.vertex_ai.vertex_llm_base import GoogleProjectNotResolvedError, VertexBase
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.vertex_ai import VERTEX_CREDENTIALS_TYPES

ANTHROPIC_GOOGLE_CLOUD: Final = "anthropic_google_cloud"
ANTHROPIC_GOOGLE_CLOUD_HOST: Final = "https://claude.googleapis.com"
_GOOGLE_API_ORIGIN: Final = httpx.URL(ANTHROPIC_GOOGLE_CLOUD_HOST)
ANTHROPIC_GOOGLE_CLOUD_LOCATION: Final = "global"
ANTHROPIC_GOOGLE_CLOUD_NON_REQUEST_PARAMS: Final = frozenset({"workspace_id"})
GOOGLE_CLOUD_DEPLOYMENT_KWARGS: Final = ("vertex_credentials", "vertex_project")
_HEADERS_THE_ROUTE_OWNS: Final = frozenset({"x-api-key", "authorization", "anthropic-workspace-id"})
_PROJECT_IN_URL: Final = re.compile(r"/projects/([^/]+)/")
_MISSING_PROJECT_MESSAGE: Final = (
    "Missing project for Claude on Google Cloud. Pass `vertex_project` in litellm_params, set the "
    "ANTHROPIC_GOOGLE_CLOUD_PROJECT environment variable, or use credentials that name a project."
)
_CLIENT_API_BASE_MESSAGE: Final = (
    "This request chose its own api_base, so LiteLLM won't mint a Google access token from the proxy's "
    "credentials for it. Send your own Google access token as api_key."
)

_HeaderValue = TypeVar("_HeaderValue")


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
    return value if has_attributes(value, dict[str, str], "keys") else None


def _missing_project(model: str) -> AuthenticationError:
    return AuthenticationError(message=_MISSING_PROJECT_MESSAGE, llm_provider=ANTHROPIC_GOOGLE_CLOUD, model=model)


@dataclass(frozen=True, slots=True)
class GoogleCloudDeployment:
    credentials: VERTEX_CREDENTIALS_TYPES | None
    project: str | None
    workspace_id: str | None
    names_its_target: bool
    client_chose_api_base: bool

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
            client_chose_api_base=any(source.get(DISABLE_WORKLOAD_IDENTITY_PARAM) is True for source in sources),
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

    def token_project(self, api_base: str | None, model: str) -> str | None:
        configured: Final = self.configured_api_base(api_base)
        if self.client_chose_api_base:
            raise AuthenticationError(
                message=_CLIENT_API_BASE_MESSAGE, llm_provider=ANTHROPIC_GOOGLE_CLOUD, model=model
            )
        if configured and not _is_google_api_origin(configured):
            raise AuthenticationError(
                message="LiteLLM mints tokens only for the Google Cloud Claude endpoint. "
                "Pass a Google access token as api_key for a custom endpoint.",
                llm_provider=ANTHROPIC_GOOGLE_CLOUD,
                model=model,
            )
        return self.project or _project_in_url(configured)

    def invoke_base(self, project: str, model: str) -> str:
        return (
            f"{ANTHROPIC_GOOGLE_CLOUD_HOST}/v1/projects/{project}/locations/{ANTHROPIC_GOOGLE_CLOUD_LOCATION}"
            f"/workspaces/{self.required_workspace_id(model)}/invoke"
        )


@dataclass(frozen=True, slots=True)
class AnthropicGoogleCloudAuth:
    token_source: GoogleAccessTokenSource

    def access_token(
        self, api_key: str | None, api_base: str | None, deployment: GoogleCloudDeployment, model: str
    ) -> str:
        if api_key:
            return api_key
        return self._mint(deployment, deployment.token_project(api_base, model), model)[0]

    async def aaccess_token(
        self, api_key: str | None, api_base: str | None, deployment: GoogleCloudDeployment, model: str
    ) -> str:
        if api_key:
            return api_key
        return (await self._amint(deployment, deployment.token_project(api_base, model), model))[0]

    def _mint(self, deployment: GoogleCloudDeployment, project: str | None, model: str) -> tuple[str, str]:
        try:
            return self.token_source.get_access_token(deployment.credentials, project)
        except GoogleProjectNotResolvedError as error:
            raise _missing_project(model) from error

    async def _amint(self, deployment: GoogleCloudDeployment, project: str | None, model: str) -> tuple[str, str]:
        try:
            return await self.token_source.get_access_token_async(deployment.credentials, project)
        except GoogleProjectNotResolvedError as error:
            raise _missing_project(model) from error

    def api_base(self, api_base: str | None, deployment: GoogleCloudDeployment, model: str) -> str:
        if configured := deployment.configured_api_base(api_base):
            return configured
        deployment.required_workspace_id(model)
        project: Final = (
            deployment.project or self._mint(deployment, deployment.token_project(api_base, model), model)[1]
        )
        return deployment.invoke_base(project, model)

    async def aapi_base(self, api_base: str | None, deployment: GoogleCloudDeployment, model: str) -> str:
        if configured := deployment.configured_api_base(api_base):
            return configured
        deployment.required_workspace_id(model)
        project: Final = (
            deployment.project or (await self._amint(deployment, deployment.token_project(api_base, model), model))[1]
        )
        return deployment.invoke_base(project, model)

    def messages_url(self, api_base: str | None, deployment: GoogleCloudDeployment, model: str) -> str:
        parts: Final = urlsplit(self.api_base(api_base, deployment, model))
        path: Final = parts.path.rstrip("/")
        if path.endswith("/v1/messages"):
            return urlunsplit(parts._replace(path=path))
        suffix: Final = "/messages" if path.endswith("/v1") else "/v1/messages"
        return urlunsplit(parts._replace(path=path + suffix))


def _is_google_api_origin(api_base: str) -> bool:
    try:
        url: Final = httpx.URL(api_base)
    except httpx.InvalidURL:
        return False
    return (
        not url.userinfo
        and url.scheme == _GOOGLE_API_ORIGIN.scheme
        and url.host == _GOOGLE_API_ORIGIN.host
        and url.port == _GOOGLE_API_ORIGIN.port
    )


def without_route_owned_headers(headers: Mapping[str, _HeaderValue]) -> Mapping[str, _HeaderValue]:
    return {name: value for name, value in headers.items() if name.lower() not in _HEADERS_THE_ROUTE_OWNS}


def without_non_request_params(params: Mapping[str, object]) -> Mapping[str, object]:
    return {key: value for key, value in params.items() if key not in ANTHROPIC_GOOGLE_CLOUD_NON_REQUEST_PARAMS}
