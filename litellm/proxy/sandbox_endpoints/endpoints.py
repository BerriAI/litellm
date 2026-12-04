"""
Sandbox endpoints: create a sandbox on a connected provider, run code in it, read its cost, and delete it.

The sandbox id handed to the caller is an encrypted token holding the provider's handle and the key that
created it, so the proxy keeps no sandbox state and one key cannot reach another key's sandbox.
"""

import base64
from typing import Final

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, JsonValue, TypeAdapter, ValidationError

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.llms.base_llm.sandbox.transformation import ContainerHandle
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_value_helper, encrypt_value_helper
from litellm.sandbox.main import adelete_sandbox_with_cost
from litellm.sandbox.sandbox_tools import resolve_sandbox_tool, sandbox_tool_with_fallbacks

router: Final = APIRouter()


class CreateSandboxRequest(BaseModel):
    sandbox_tool_name: str
    template: str | None = None
    timeout: int | None = None
    allow_internet_access: bool | None = None


class RunCodeRequest(BaseModel):
    code: str
    language: str | None = None


class _SandboxToken(BaseModel):
    handle: ContainerHandle
    sandbox_tool_name: str
    owner: str
    provider_state: dict[str, JsonValue] = {}


_JSON_VALUE: Final = TypeAdapter(JsonValue)
_NOT_PROVIDER_STATE: Final = frozenset(
    {"api_key", "response_cost", "additional_headers", "litellm_call_id", "_response_ms"}
)


def _is_provider_state(key: str, value: object) -> bool:
    """What the provider needs to reach the sandbox again (its url, access tokens), never the provider API key or what logging attached."""
    if key in _NOT_PROVIDER_STATE:
        return False
    try:
        _JSON_VALUE.validate_python(value, strict=True)
    except ValidationError:
        return False
    return True


def _owner(user_api_key_dict: UserAPIKeyAuth) -> str:
    owner: Final = user_api_key_dict.token or user_api_key_dict.api_key
    if not owner:
        raise HTTPException(status_code=401, detail="A key is required to use sandboxes")
    return owner


def _encode_sandbox_id(token: _SandboxToken) -> str:
    encrypted: Final = encrypt_value_helper(value=token.model_dump_json())
    return base64.urlsafe_b64encode(encrypted.encode()).decode()


def _decode_sandbox_id(sandbox_id: str, user_api_key_dict: UserAPIKeyAuth) -> _SandboxToken:
    not_found: Final = HTTPException(status_code=404, detail="Sandbox not found")
    try:
        decrypted: Final = decrypt_value_helper(
            base64.urlsafe_b64decode(sandbox_id.encode()).decode(), key="sandbox_id", exception_type="debug"
        )
        token: Final = _SandboxToken.model_validate_json(decrypted or "")
    except (ValueError, ValidationError):
        raise not_found
    is_admin: Final = user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN
    if token.owner != _owner(user_api_key_dict) and not is_admin:
        raise not_found
    token.handle.hidden_params.update(token.provider_state)
    return token


def _credentials(sandbox_tool_name: str) -> dict[str, object]:
    tool: Final = resolve_sandbox_tool(sandbox_tool_name)
    if tool is None:
        raise HTTPException(status_code=404, detail=f"Sandbox tool '{sandbox_tool_name}' is no longer connected")
    return tool


async def _logging_kwargs(request: Request, user_api_key_dict: UserAPIKeyAuth) -> dict[str, object]:
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request
    from litellm.proxy.proxy_server import general_settings, proxy_config, version

    data: Final = await add_litellm_data_to_request(
        data={},
        request=request,
        user_api_key_dict=user_api_key_dict,
        proxy_config=proxy_config,
        general_settings=general_settings,
        version=version,
    )
    return {"metadata": data.get("metadata") or data.get("litellm_metadata") or {}}


def _sandbox_response(token: _SandboxToken) -> dict[str, object]:
    return {
        "id": _encode_sandbox_id(token),
        "object": "sandbox",
        "sandbox_tool_name": token.sandbox_tool_name,
        "provider": token.handle.provider,
        "created_at": token.handle.created_at,
        "expires_at": token.handle.expires_at,
    }


@router.post("/v1/sandboxes", tags=["sandboxes"])
@router.post("/sandboxes", tags=["sandboxes"], include_in_schema=False)
async def create_sandbox(
    body: CreateSandboxRequest, request: Request, user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth)
) -> dict[str, object]:
    """
    Create a sandbox on the provider behind `sandbox_tool_name`. If that provider fails, each of the
    tool's `fallbacks` is tried in order. The returned `id` is what the other sandbox routes take.
    """
    candidates: Final = sandbox_tool_with_fallbacks(body.sandbox_tool_name)
    if not candidates:
        raise HTTPException(status_code=404, detail=f"Sandbox tool '{body.sandbox_tool_name}' not found")
    logging_kwargs: Final = await _logging_kwargs(request, user_api_key_dict)
    owner: Final = _owner(user_api_key_dict)
    errors: Final[list[str]] = []  # mutable-ok: collects one failure per provider tried, for the final error
    for name, tool in candidates:
        try:
            handle = await litellm.acreate_sandbox(
                provider=str(tool["sandbox_provider"]),
                template=body.template,
                timeout=body.timeout,
                allow_internet_access=body.allow_internet_access,
                api_key=tool.get("api_key"),
                api_base=tool.get("api_base"),
                **logging_kwargs,
            )
        except Exception as e:
            verbose_proxy_logger.warning("sandbox tool %s failed to create a sandbox: %s", name, type(e).__name__)
            errors.append(f"{name}: {e}")
            continue
        provider_state = {k: v for k, v in handle.hidden_params.items() if _is_provider_state(k, v)}
        return _sandbox_response(
            _SandboxToken(handle=handle, sandbox_tool_name=name, owner=owner, provider_state=provider_state)
        )
    raise HTTPException(status_code=502, detail={"error": "Every sandbox provider failed", "attempts": errors})


@router.post("/v1/sandboxes/{sandbox_id}/run", tags=["sandboxes"])
@router.post("/sandboxes/{sandbox_id}/run", tags=["sandboxes"], include_in_schema=False)
async def run_code_in_sandbox(
    sandbox_id: str,
    body: RunCodeRequest,
    request: Request,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
) -> dict[str, object]:
    token: Final = _decode_sandbox_id(sandbox_id, user_api_key_dict)
    tool: Final = _credentials(token.sandbox_tool_name)
    result: Final = await litellm.arun_code(
        provider=token.handle.provider,
        container=token.handle,
        code=body.code,
        api_key=tool.get("api_key"),
        **({} if body.language is None else {"language": body.language}),
        **await _logging_kwargs(request, user_api_key_dict),
    )
    return result.model_dump()


@router.get("/v1/sandboxes/{sandbox_id}/cost", tags=["sandboxes"])
@router.get("/sandboxes/{sandbox_id}/cost", tags=["sandboxes"], include_in_schema=False)
async def get_sandbox_cost(
    sandbox_id: str, user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth)
) -> dict[str, object]:
    token: Final = _decode_sandbox_id(sandbox_id, user_api_key_dict)
    tool: Final = _credentials(token.sandbox_tool_name)
    cost: Final = await litellm.asandbox_cost(
        provider=token.handle.provider,
        container=token.handle,
        api_key=tool.get("api_key"),
        api_base=tool.get("api_base"),
    )
    return cost.model_dump()


@router.delete("/v1/sandboxes/{sandbox_id}", tags=["sandboxes"])
@router.delete("/sandboxes/{sandbox_id}", tags=["sandboxes"], include_in_schema=False)
async def delete_sandbox(
    sandbox_id: str, request: Request, user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth)
) -> dict[str, object]:
    """Delete the sandbox. Its final cost is returned and written to the calling key's spend."""
    token: Final = _decode_sandbox_id(sandbox_id, user_api_key_dict)
    tool: Final = _credentials(token.sandbox_tool_name)
    deleted: Final = await adelete_sandbox_with_cost(
        provider=token.handle.provider,
        container=token.handle,
        api_key=tool.get("api_key"),
        api_base=tool.get("api_base"),
        **await _logging_kwargs(request, user_api_key_dict),
    )
    return {
        "id": sandbox_id,
        "object": "sandbox.deleted",
        "deleted": True,
        "cost": None if deleted.final_cost is None else deleted.final_cost.model_dump(),
    }
