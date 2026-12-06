"""
Boat sandbox provider, over Boat's REST API (https://docs.boat.dev/api/v1).

Boat reports dollars per sandbox, so cost comes from its usage endpoint instead of an estimate.
"""

import time
import uuid
from collections.abc import Mapping
from typing import Final

import httpx
from pydantic import BaseModel, ConfigDict

from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.sandbox.transformation import (
    BaseSandboxConfig,
    CodeExecutionResult,
    ContainerHandle,
    SandboxCost,
    shell_command,
)
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.secret_managers.main import get_secret_str

BOAT_API_BASE: Final = "https://boat.dev/api/v1"
BOAT_DEFAULT_TYPE: Final = "small"
DEFAULT_SANDBOX_TIMEOUT: Final = 300
BOAT_COMMAND_TIMEOUT_SECONDS: Final = 600


class _Sandbox(BaseModel):
    model_config = ConfigDict(extra="ignore", hide_input_in_errors=True, frozen=True)

    id: str
    vcpu: float | None = None
    memoryGB: float | None = None


class _Created(BaseModel):
    model_config = ConfigDict(extra="ignore", hide_input_in_errors=True, frozen=True)

    sandbox: _Sandbox


class _Command(BaseModel):
    model_config = ConfigDict(extra="ignore", hide_input_in_errors=True, frozen=True)

    stdout: str = ""
    stderr: str = ""
    exitCode: int | None = None


class _Usage(BaseModel):
    model_config = ConfigDict(extra="ignore", hide_input_in_errors=True, frozen=True)

    dollars: float
    seconds: float | None = None


class BoatSandboxConfig(BaseSandboxConfig):
    def validate_environment(
        self,
        api_key: str | None = None,
        **kwargs: object,  # kwargs-ok: provider options pass through the shared sandbox entrypoints
    ) -> str:
        key: Final = api_key or get_secret_str("BOAT_API_KEY")
        if not key:
            raise ValueError("Boat API key not set. Set BOAT_API_KEY or pass api_key=...")
        return key

    def _auth(self, container: ContainerHandle | str, api_key: str | None, api_base: str | None) -> tuple[str, str]:
        hidden: Final[Mapping[str, object]] = container.hidden_params if isinstance(container, ContainerHandle) else {}
        key: Final = api_key or hidden.get("api_key") or self.validate_environment()
        return str(key), str(api_base or hidden.get("api_base") or BOAT_API_BASE)

    async def acreate_sandbox(
        self,
        *,
        template: str | None = None,
        timeout: int | None = None,
        allow_internet_access: bool | None = None,
        api_key: str | None = None,
        api_base: str | None = None,
        client: AsyncHTTPHandler | None = None,
        **kwargs: object,  # kwargs-ok: provider options pass through the shared sandbox entrypoints
    ) -> ContainerHandle:
        key: Final = self.validate_environment(api_key=api_key)
        base: Final = api_base or BOAT_API_BASE
        created_at: Final = time.time()
        ttl: Final = timeout if timeout is not None else DEFAULT_SANDBOX_TIMEOUT
        response: Final = await self._http(client).post(
            url=join_api_base(base, "sandboxes"),
            headers={"Authorization": f"Bearer {key}", "Idempotency-Key": uuid.uuid4().hex},
            json={
                "type": template or BOAT_DEFAULT_TYPE,
                "ttlSeconds": ttl,
                "noEnv": True,
                **({"network": {"mode": "deny"}} if allow_internet_access is False else {}),
            },
        )
        sandbox: Final = _Created.model_validate(response.json()).sandbox
        handle: Final = ContainerHandle(
            id=sandbox.id,
            provider="boat",
            created_at=created_at,
            expires_at=created_at + ttl,
            vcpus=sandbox.vcpu,
            memory_gib=sandbox.memoryGB,
        )
        handle.hidden_params = {"api_key": key, "api_base": base}
        return handle

    async def arun_code(
        self,
        *,
        container: ContainerHandle | str,
        code: str,
        api_key: str | None = None,
        api_base: str | None = None,
        language: str = "python",
        client: AsyncHTTPHandler | None = None,
        **kwargs: object,  # kwargs-ok: provider options pass through the shared sandbox entrypoints
    ) -> CodeExecutionResult:
        key, base = self._auth(container, api_key, api_base)
        sandbox_id: Final = container.id if isinstance(container, ContainerHandle) else container
        command: Final = _Command.model_validate(
            await self._post_for_capped_json(
                self._http(client),
                join_api_base(base, f"sandboxes/{sandbox_id}/commands"),
                {"Authorization": f"Bearer {key}"},
                {"command": shell_command(code, language), "timeoutSeconds": BOAT_COMMAND_TIMEOUT_SECONDS},
            )
        )
        return self._shell_result(command.stdout, command.stderr, command.exitCode)

    async def adelete_sandbox(
        self,
        *,
        container: ContainerHandle | str,
        api_key: str | None = None,
        api_base: str | None = None,
        client: AsyncHTTPHandler | None = None,
        **kwargs: object,  # kwargs-ok: provider options pass through the shared sandbox entrypoints
    ) -> bool:
        key, base = self._auth(container, api_key, api_base)
        sandbox_id: Final = container.id if isinstance(container, ContainerHandle) else container
        try:
            response: Final = await self._http(client).delete(
                url=join_api_base(base, f"sandboxes/{sandbox_id}"),
                headers={"Authorization": f"Bearer {key}", "X-Ascii-Confirm-Delete": sandbox_id},
            )
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                return False
            raise
        return 200 <= response.status_code < 300

    async def aget_sandbox_cost(
        self,
        *,
        container: ContainerHandle | str,
        api_key: str | None = None,
        api_base: str | None = None,
        client: AsyncHTTPHandler | None = None,
        **kwargs: object,  # kwargs-ok: provider options pass through the shared sandbox entrypoints
    ) -> SandboxCost:
        key, base = self._auth(container, api_key, api_base)
        sandbox_id: Final = container.id if isinstance(container, ContainerHandle) else container
        response: Final = await self._http(client).get(
            url=join_api_base(base, f"sandboxes/{sandbox_id}/usage"),
            headers={"Authorization": f"Bearer {key}"},
        )
        response.raise_for_status()
        usage: Final = _Usage.model_validate(response.json())
        return SandboxCost(cost_usd=usage.dollars, source="provider", seconds=usage.seconds)
