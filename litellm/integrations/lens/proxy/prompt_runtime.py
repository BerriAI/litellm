import time
from typing import Final

import httpx
from fastapi import HTTPException
from pydantic import TypeAdapter, ValidationError

from litellm.agent_config import AgentConfig, VariableValue, decode_agent_config
from litellm.integrations.lens.proxy.adapter import PUBLIC_CONTRACT, Connection, Identity
from litellm.integrations.lens.proxy.prompt_cache import configured_prompt_cache, prompt_config_id
from litellm.integrations.lens.remote import bounded_response
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth

_CHAT_ROUTES: Final = frozenset(("/chat/completions", "/v1/chat/completions"))
_VARIABLES: Final = TypeAdapter(dict[str, VariableValue])
_METADATA: Final = TypeAdapter(dict[str, object])


async def apply_lens_prompt(route: str, data: dict[str, object], auth: UserAPIKeyAuth) -> dict[str, object] | None:
    if route not in _CHAT_ROUTES:
        return None
    metadata = data.get("metadata")
    if not isinstance(metadata, dict) or "lens_prompt" not in metadata:
        return None
    metadata = _METADATA.validate_python(metadata)
    name = metadata["lens_prompt"]
    if not isinstance(name, str) or not name.strip() or len(name.encode()) > 256:
        raise HTTPException(400, "metadata.lens_prompt must be a prompt name of 1–256 bytes")
    messages = data.get("messages", [])
    if not isinstance(messages, list):
        raise HTTPException(400, "messages must be a list")
    if data.get("prompt_id") is not None:
        raise HTTPException(400, "Use either metadata.lens_prompt or prompt_id, not both")
    try:
        variables = _VARIABLES.validate_python(metadata.get("lens_prompt_variables", {}), strict=True)
    except ValidationError as error:
        raise HTTPException(400, "metadata.lens_prompt_variables must contain scalar values") from error
    connection = Connection.from_env()
    if connection is None:
        raise HTTPException(503, "Lens Prompt Management is not configured")
    identity = Identity(
        user_role=auth.user_role or LitellmUserRoles.INTERNAL_USER,
        user_id=auth.user_id,
        team_id=auth.team_id,
        org_id=auth.org_id,
        token=auth.token,
        models=(),
        log_team_ids=(),
    )
    token = connection.identity_token(identity, int(time.time()))
    if token is None:
        raise HTTPException(403, "Lens Prompt Management requires an authenticated user or key")

    async def fetch() -> AgentConfig:
        async with connection.remote.control_client().stream(
            "GET",
            connection.remote.endpoint("/lens/agents/config"),
            params={"name": name},
            headers={"authorization": f"Bearer {token}", "x-lens-contract": str(PUBLIC_CONTRACT)},
        ) as response:
            response.raise_for_status()
            body = await bounded_response(response, 2 * 1024 * 1024)
        return decode_agent_config(httpx.Response(200, content=body, request=response.request))

    try:
        cache: Final = configured_prompt_cache() if auth.team_id else None
        config = (
            await cache.resolve(prompt_config_id(auth.team_id, name), connection.remote.url, connection.secret, fetch)
            if cache is not None and auth.team_id
            else await fetch()
        )
    except httpx.HTTPStatusError as error:
        if error.response.status_code == 404:
            raise HTTPException(404, "No active production version for this Lens prompt in the key's team") from error
        if error.response.status_code == 403:
            raise HTTPException(403, "The key cannot access this Lens prompt") from error
        raise HTTPException(503, "Could not resolve the active Lens prompt") from error
    except (httpx.RequestError, ValidationError, RuntimeError) as error:
        raise HTTPException(503, "Could not resolve the active Lens prompt") from error
    try:
        managed = config.completion_kwargs("system", **variables)
    except (KeyError, ValueError) as error:
        raise HTTPException(400, "Lens prompt inputs do not match the saved system prompt contract") from error
    return {
        **data,
        **managed,
        "messages": [*managed["messages"], *messages],
        "metadata": {
            **{key: value for key, value in metadata.items() if key not in {"lens_prompt", "lens_prompt_variables"}},
            **config.metadata,
        },
    }
