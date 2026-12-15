import hashlib
import json
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final
from uuid import uuid4

from cachetools import TTLCache
from pydantic import BaseModel, Field, ValidationError

from litellm.a2a_protocol.providers.claude_managed_agents.client import BedrockSessions, ManagedAgentError
from litellm.a2a_protocol.providers.claude_managed_agents.config import GatewayParams
from litellm.a2a_protocol.providers.claude_managed_agents.handler import TURN_SECONDS
from litellm.caching.redis_cache import RedisCache
from litellm.exceptions import BadRequestError
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_bearer_token, encrypt_bearer_token, get_salt_key

_CONTEXT_PREFIX: Final = "cma_v1_"
_CLAIM_SECONDS: Final = TURN_SECONDS + 30
_REPLAY_SECONDS: Final = 86400
_LOCAL_CLAIMS: Final = TTLCache[str, str](maxsize=10000, ttl=_CLAIM_SECONDS)
_LOCAL_MESSAGES: Final = TTLCache[str, str](maxsize=10000, ttl=_REPLAY_SECONDS)
_LOCAL_LOCK: Final = threading.Lock()
_RESERVE: Final = """
if redis.call("exists", KEYS[2]) == 1 then return -1 end
if not redis.call("set", KEYS[1], ARGV[1], "NX", "EX", ARGV[2]) then return 0 end
redis.call("set", KEYS[2], ARGV[1], "EX", ARGV[3])
return 1
"""
_RELEASE: Final = """
for _, key in ipairs(KEYS) do
    if redis.call("get", key) == ARGV[1] then redis.call("del", key) end
end
return 1
"""


class _Context(BaseModel, frozen=True, extra="forbid"):
    scope: str
    conversation: str = Field(pattern="^[a-f0-9]{32}$")
    session: str = Field(pattern="^[A-Za-z0-9_-]+$")


def _digest(*parts: str | None) -> str:
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def _invalid(message: str) -> BadRequestError:
    return BadRequestError(message, model=None, llm_provider="bedrock_claude_managed_agents")


def principal_for(agent_id: str, auth: UserAPIKeyAuth) -> str:
    subject: Final = auth.user_id if auth.authenticated_by_custom_auth else None
    caller: Final = auth.agent_caller
    delegated: Final = auth.managed_agent_context
    if not (auth.api_key or subject or (delegated and delegated.agent_id)):
        raise ManagedAgentError("A verified caller is required to invoke this managed agent")
    return _digest(
        agent_id,
        auth.api_key,
        subject,
        auth.team_id,
        caller.user_id if caller else None,
        caller.team_id if caller else None,
        delegated.agent_id if delegated else None,
        delegated.user_id if delegated else None,
    )


def _resume(token: str, scope: str) -> _Context:
    decoded: Final = decrypt_bearer_token(token, _CONTEXT_PREFIX)
    if decoded:
        try:
            context: Final = _Context.model_validate_json(decoded)
        except ValidationError:
            raise _invalid("Unknown managed agent contextId") from None
        else:
            if context.scope == scope:
                return context
    raise _invalid("Unknown managed agent contextId")


@dataclass(frozen=True, slots=True)
class ManagedTurn:
    scope: str
    conversation: str
    replay: str
    token: str | None
    session: str | None
    redis: RedisCache | None
    owner: str

    async def reserve(self) -> None:
        if self.redis is None:
            with _LOCAL_LOCK:
                if self.replay in _LOCAL_MESSAGES:
                    raise _invalid("This messageId was already submitted")
                if self.conversation in _LOCAL_CLAIMS:
                    raise _invalid("A turn is already in progress")
                if len(_LOCAL_CLAIMS) >= _LOCAL_CLAIMS.maxsize:
                    raise ManagedAgentError("The managed agent turn limit was reached")
                _LOCAL_CLAIMS[self.conversation] = self.owner
                _LOCAL_MESSAGES[self.replay] = self.owner
            return
        result: Final = await self.redis.async_register_script(_RESERVE)(
            keys=[self.conversation, self.replay], args=[self.owner, _CLAIM_SECONDS, _REPLAY_SECONDS]
        )
        if result == -1:
            raise _invalid("This messageId was already submitted")
        if result == 0:
            raise _invalid("A turn is already in progress")
        if result != 1:
            raise ManagedAgentError("Could not reserve a managed agent turn")

    def context_id(self, session: str) -> str:
        if self.token is not None:
            return self.token
        payload: Final = _Context(scope=self.scope, conversation=self.owner, session=session)
        return encrypt_bearer_token(payload.model_dump_json(), _CONTEXT_PREFIX)

    async def complete(self, *, submitted: bool = True) -> None:
        if self.redis is None:
            with _LOCAL_LOCK:
                if _LOCAL_CLAIMS.get(self.conversation) == self.owner:
                    del _LOCAL_CLAIMS[self.conversation]
                if not submitted and _LOCAL_MESSAGES.get(self.replay) == self.owner:
                    del _LOCAL_MESSAGES[self.replay]
            return
        keys: Final = (self.conversation,) if submitted else (self.conversation, self.replay)
        await self.redis.async_register_script(_RELEASE)(keys=keys, args=[self.owner])


def managed_turn(
    principal: str, token: str | None, message: str, client: BedrockSessions, redis: RedisCache | None
) -> ManagedTurn:
    if not get_salt_key():
        raise ManagedAgentError("Configure a shared gateway encryption key to use managed agents")
    config: Final = client.config
    scope: Final = _digest(
        principal,
        config.agent_id,
        config.environment_id,
        config.aws_region_name,
        config.aws_project_id,
        config.litellm_credential_name,
        client.auth.aws_role_name or client.auth.aws_access_key_id,
    )
    previous: Final = _resume(token, scope) if token is not None else None
    owner: Final = uuid4().hex
    prefix: Final = f"litellm:managed-agent:{{{principal}}}"
    return ManagedTurn(
        scope=scope,
        conversation=f"{prefix}:turn:{previous.conversation if previous else owner}",
        replay=f"{prefix}:message:{_digest(message)}",
        token=token,
        session=previous.session if previous else None,
        redis=redis,
        owner=owner,
    )


def bind_managed_agent(params: Mapping[str, object], agent_id: str, auth: UserAPIKeyAuth) -> GatewayParams:
    from litellm.proxy.proxy_server import redis_usage_cache

    principal: Final = principal_for(agent_id, auth)

    def bind(context: str | None, message: str, client: BedrockSessions) -> ManagedTurn:
        return managed_turn(principal, context, message, client, redis_usage_cache)

    return GatewayParams(params, bind)
