from __future__ import annotations

import json
from collections.abc import AsyncGenerator, AsyncIterator, Mapping
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from typing import Final, Literal
from urllib.parse import urlencode

import anyio
import httpx
from openai._streaming import SSEDecoder
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from litellm.litellm_core_utils.aws_partition import get_aws_dns_suffix
from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM, run_aws_signing, sign_aws_request
from litellm.llms.bedrock.web_identity_session_policy import BEDROCK_CLAUDE_MANAGED_AGENTS_SESSION_POLICY
from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
from litellm.types.llms.bedrock import AwsAuthParams

DEFAULT_PROJECT: Final = "default"


class Registration(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    custom_llm_provider: Literal["bedrock_claude_managed_agents"]
    agent_id: str = Field(pattern=r"^agent_[A-Za-z0-9_-]+$")
    environment_id: str = Field(
        pattern=(
            r"^arn:aws:(bedrock-agentcore:[a-z0-9-]+:[0-9]{12}:runtime/[A-Za-z0-9_-]+"
            r"(/runtime-endpoint/[A-Za-z0-9_-]+)?|bedrock:[a-z0-9-]+:[0-9]{12}:project/"
            r"[A-Za-z0-9_-]+/anthropic-self-hosted)$"
        )
    )
    aws_region_name: str = Field(pattern=r"^[a-z]{2}(-[a-z]+)+-[0-9]+$")
    aws_project_id: str = Field(default=DEFAULT_PROJECT, pattern=r"^[a-zA-Z0-9_:./-]+$")
    litellm_credential_name: str = Field(pattern=r"\S")
    is_public: bool = False
    require_trace_id_on_calls_to_agent: bool = False
    require_trace_id_on_calls_by_agent: bool = False
    max_iterations: int | None = None
    max_budget_per_session: float | None = None
    guardrails: tuple[str, ...] | str | None = None
    cost_per_query: float | None = None
    input_cost_per_token: float | None = None
    output_cost_per_token: float | None = None


class _Session(BaseModel, frozen=True):
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")


class _Status(BaseModel, frozen=True):
    status: str


class Event(BaseModel, frozen=True):
    id: str | None = None
    type: str
    content: object = None
    stop_reason: Mapping[str, object] | None = None
    stop_details: Mapping[str, object] | None = None
    error: Mapping[str, object] | None = None
    evaluated_permission: object = None


class _Events(BaseModel, frozen=True):
    data: tuple[Event, ...]
    next_page: str | None = None


class ManagedAgentError(Exception):
    pass


class RequestRejected(ManagedAgentError):
    pass


_HEADERS: Final = TypeAdapter(dict[str, str])
_ERROR_BODY: Final = TypeAdapter(dict[str, object])


async def _close(response: httpx.Response) -> None:
    with anyio.move_on_after(2, shield=True), suppress(Exception):
        await response.aclose()


async def _message_body(response: httpx.Response) -> bytes:
    if response.is_stream_consumed:
        return response.content
    # HTTPX closes a response at EOF. Decode separately so we can record the outcome before closing the connection.
    decoded: Final = httpx.Response(response.status_code, headers=response.headers, content=response.stream)
    return await decoded.aread()


async def _rejected(response: httpx.Response) -> bool:
    if response.status_code in (401, 403):
        return True
    if response.status_code not in (400, 429):
        return False
    try:
        body: Final = _ERROR_BODY.validate_json(await _message_body(response))
    except ValidationError:
        return False
    if "data" in body or body.get("type", "error") != "error":
        return False
    match response.status_code, body:
        case 400, {"error": {"type": "invalid_request_error"}}:
            return True
        case 429, {"error": {"type": "rate_limit_error"}}:
            return True
        case _:
            return False


def _project_in_region(project: str, region: str) -> bool:
    fields: Final = project.split(":")
    return fields[0].lower() != "arn" or (len(fields) > 3 and fields[3] == region)


def managed_agent_signer() -> BaseAWSLLM:
    return BaseAWSLLM(web_identity_session_policy=BEDROCK_CLAUDE_MANAGED_AGENTS_SESSION_POLICY)


def credential_for(config: Registration) -> AwsAuthParams:
    values: Final = CredentialAccessor.get_credential_values(config.litellm_credential_name)
    auth: Final = AwsAuthParams.model_validate(values)
    if auth.aws_profile_name or auth.aws_sts_endpoint or values.get("api_key"):
        raise ManagedAgentError("Configure a named AWS role or temporary credentials without endpoint overrides")
    if (
        config.environment_id.split(":")[3] != config.aws_region_name
        or values.get("aws_region_name", config.aws_region_name) != config.aws_region_name
        or not _project_in_region(config.aws_project_id, config.aws_region_name)
    ):
        raise ManagedAgentError("The environment, project, credential and agent must use the same AWS region")
    if bool(auth.aws_access_key_id) != bool(auth.aws_secret_access_key):
        raise ManagedAgentError("Incomplete AWS credential")
    if not (auth.aws_role_name or (auth.aws_access_key_id and auth.aws_session_token)):
        raise ManagedAgentError("Configure a named AWS role or temporary AWS credentials for this agent")
    return auth


@dataclass(frozen=True, slots=True)
class BedrockSessions:
    config: Registration
    auth: AwsAuthParams = field(repr=False)
    client: httpx.AsyncClient

    @classmethod
    def connect(cls, config: Registration) -> BedrockSessions:
        return cls(
            config,
            credential_for(config),
            get_async_httpx_client(
                "bedrock_claude_managed_agents", params={"follow_redirects": False, "timeout": 60.0}
            ).client,
        )

    def _sign(self, method: str, url: str, body: bytes, headers: Mapping[str, str]) -> Mapping[str, str]:
        from botocore.credentials import Credentials

        def credentials() -> Credentials:
            if self.auth.aws_role_name:
                return managed_agent_signer().resolve_credentials(self.auth, self.config.aws_region_name)
            if self.auth.aws_access_key_id and self.auth.aws_secret_access_key and self.auth.aws_session_token:
                return Credentials(
                    self.auth.aws_access_key_id, self.auth.aws_secret_access_key, self.auth.aws_session_token
                )
            raise ManagedAgentError("Missing temporary credentials for the managed agent")

        signed: Final = sign_aws_request(
            method, credentials, "bedrock", self.config.aws_region_name, url, body, headers
        )
        return _HEADERS.validate_python(signed.headers)

    async def _prepare(
        self, path: str, payload: Mapping[str, object] | None = None, *, stream: bool = False
    ) -> httpx.Request:
        method: Final = "POST" if payload is not None else "GET"
        region: Final = self.config.aws_region_name
        url: Final = f"https://bedrock.{region}.{get_aws_dns_suffix(region)}/anthropic/v1/sessions{path}"
        body: Final = json.dumps(payload).encode() if payload is not None else b""
        headers: Final = {
            "anthropic-beta": "managed-agents-2026-04-01",
            "anthropic-version": "2023-06-01",
            "anthropic-workspace-id": self.config.aws_project_id,
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if stream else "application/json",
        }
        try:
            signed: Final = await run_aws_signing(self._sign, method, url, body, headers)
            return self.client.build_request(method, url, headers=signed, content=body)
        except Exception:  # noqa: BLE001  # Signing and request errors may contain credentials or private URLs.
            raise RequestRejected("Could not prepare the Bedrock request") from None

    async def _request(
        self, path: str, payload: Mapping[str, object] | None = None, *, stream: bool = False
    ) -> httpx.Response:
        request: Final = await self._prepare(path, payload, stream=stream)
        response: Final = await self.client.send(request, follow_redirects=False, stream=stream)
        if not response.is_success:
            with suppress(Exception):
                await response.aclose()
            raise ManagedAgentError(f"Bedrock managed agent request failed (HTTP {response.status_code})")
        return response

    async def create(self) -> str:
        response: Final = await self._request(
            "", {"agent": self.config.agent_id, "environment_id": self.config.environment_id}
        )
        return _Session.model_validate_json(response.content).id

    async def require_idle(self, session: str) -> None:
        response: Final = await self._request(f"/{session}")
        if _Status.model_validate_json(response.content).status != "idle":
            raise ManagedAgentError("The managed agent session is busy or no longer available")

    async def prepare_message(self, session: str, text: str) -> httpx.Request:
        event: Final = {"type": "user.message", "content": [{"type": "text", "text": text}]}
        return await self._prepare(f"/{session}/events", {"events": [event]})

    @asynccontextmanager
    async def send(self, request: httpx.Request) -> AsyncGenerator[str | RequestRejected, None]:
        try:
            response: Final = await self.client.send(request, follow_redirects=False, stream=True)
        except (httpx.PoolTimeout, httpx.ConnectTimeout, httpx.ConnectError):
            yield RequestRejected("Bedrock connection failed before sending the message")
            return
        try:
            if not response.is_success:
                reason: Final = f"Bedrock managed agent request failed (HTTP {response.status_code})"
                if await _rejected(response):
                    yield RequestRejected(reason)
                    return
                raise ManagedAgentError(reason)
            match _Events.model_validate_json(await _message_body(response)).data:
                case (Event(id=str(event_id), type="user.message"),) if event_id:
                    yield event_id
                case _:
                    raise ManagedAgentError("Bedrock did not confirm the submitted message. Do not retry this turn")
        finally:
            await _close(response)

    @asynccontextmanager
    async def stream(self, session: str) -> AsyncGenerator[AsyncIterator[Event], None]:
        response: Final = await self._request(f"/{session}/events/stream", stream=True)
        try:
            if not dict(response.headers).get("content-type", "").startswith("text/event-stream"):
                raise ManagedAgentError("Bedrock did not open an event stream")
            yield _decode(response)
        finally:
            await _close(response)

    async def _page(self, session: str, cursor: str) -> _Events:
        response: Final = await self._request(f"/{session}/events{cursor}")
        return _Events.model_validate_json(response.content)

    async def history(self, session: str) -> AsyncIterator[Event]:
        cursor: str = ""  # rebind-ok: the provider supplies each subsequent page cursor
        for _ in range(20):
            page = await self._page(session, cursor)
            for event in page.data:
                yield event
            if not page.next_page:
                return
            cursor = "?" + urlencode({"page": page.next_page})
        raise ManagedAgentError("Bedrock event history exceeded the recovery limit")


async def _decode(response: httpx.Response) -> AsyncIterator[Event]:
    async for frame in SSEDecoder().aiter_bytes(response.aiter_bytes()):
        if frame.data and frame.event != "ping":
            yield Event.model_validate_json(frame.data)
