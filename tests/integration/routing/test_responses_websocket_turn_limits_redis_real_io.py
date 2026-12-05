import os
import uuid
from datetime import datetime
from typing import Final

import pytest

from litellm.caching.caching import DualCache
from litellm.caching.redis_batch import request_redis_batch_scope
from litellm.caching.redis_cache import RedisCache
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError
from litellm.proxy.hooks.parallel_request_limiter_v3 import (
    PROXY_MaxParallelRequestsHandler_v3,
    claim_request_stash_for_data,
)
from litellm.proxy.utils import InternalUsageCache, hash_token
from litellm.types.responses.streaming_websocket import ResponsesWsTurnHistory
from litellm.types.utils import CallTypes

pytestmark = pytest.mark.asyncio(loop_scope="session")

_TPM_LIMIT: Final = 1000
_MODEL: Final = "gpt-5.4"


def _turn_events(input_tokens: int, output_tokens: int) -> list[dict[str, object]]:
    response: Final = {"id": "resp_ws_turn", "object": "response", "created_at": 1700000000, "model": _MODEL}
    usage: Final = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }
    return [
        {"type": "response.created", "response": {**response, "status": "in_progress", "output": []}},
        {"type": "response.completed", "response": {**response, "status": "completed", "output": [], "usage": usage}},
    ]


async def test_a_responses_websocket_turns_logged_usage_refuses_another_workers_next_turn_at_once() -> None:
    unique: Final = uuid.uuid4()
    auth: Final = UserAPIKeyAuth(api_key=hash_token(f"sk-ws-turn-redis-{unique}"), tpm_limit=_TPM_LIMIT)
    socket_redis: Final = RedisCache(host=os.environ["REDIS_HOST"], port=int(os.environ["REDIS_PORT"]))
    other_worker_redis: Final = RedisCache(host=os.environ["REDIS_HOST"], port=int(os.environ["REDIS_PORT"]))
    socket_cache: Final = DualCache(redis_cache=socket_redis)
    handler: Final = PROXY_MaxParallelRequestsHandler_v3(internal_usage_cache=InternalUsageCache(socket_cache))
    other_worker: Final = PROXY_MaxParallelRequestsHandler_v3(
        internal_usage_cache=InternalUsageCache(DualCache(redis_cache=other_worker_redis))
    )
    socket_open: Final[dict[str, object]] = {"model": _MODEL, "litellm_call_id": f"ws-open-{unique}", "metadata": {}}

    with request_redis_batch_scope():
        _ = claim_request_stash_for_data(socket_open)
        await handler.async_pre_call_hook(
            user_api_key_dict=auth,
            cache=socket_cache,
            data=socket_open,
            call_type=CallTypes.aresponses_websocket.value,
        )
        reservation: Final = await handler.reserve_token_limits_for_turn(
            auth, _MODEL, {"input": "x" * 1600, "max_output_tokens": 100}, ResponsesWsTurnHistory()
        )
        assert reservation is not None
        await handler.async_log_success_event(
            kwargs={
                "call_type": CallTypes.aresponses_websocket.value,
                "litellm_call_id": f"ws-turn-{unique}",
                "model": _MODEL,
                "litellm_params": {"metadata": {"model_group": _MODEL, **reservation.metadata}},
                "standard_logging_object": {"metadata": {"user_api_key_hash": auth.api_key}},
            },
            response_obj=_turn_events(_TPM_LIMIT, _TPM_LIMIT),
            start_time=datetime.now(),
            end_time=datetime.now(),
        )
    with pytest.raises(ProxyRateLimitError) as exc_info:
        await other_worker.enforce_token_limits_for_frame(auth, _MODEL)
    await socket_redis.disconnect()
    await other_worker_redis.disconnect()

    assert handler.rate_limits.has_redis
    assert exc_info.value.status_code == 429
