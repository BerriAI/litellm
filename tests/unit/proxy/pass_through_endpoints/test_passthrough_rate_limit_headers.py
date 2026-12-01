from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import Request
from starlette.datastructures import Headers, QueryParams

from litellm.proxy._types import ProxyException
from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError
from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
    pass_through_request,
)


@pytest.mark.asyncio
async def test_pass_through_request_preserves_rate_limit_headers():
    limiter_429 = ProxyRateLimitError(
        detail="Rate limit exceeded",
        headers={
            "retry-after": "30",
            "rate_limit_type": "requests",
            "reset_at": "2026-09-04 21:53:51 UTC",
        },
    )

    with patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging:
        mock_proxy_logging.pre_call_hook = AsyncMock(side_effect=limiter_429)
        mock_proxy_logging.post_call_failure_hook = AsyncMock()

        mock_request = MagicMock(spec=Request)
        mock_request.method = "POST"
        mock_request.body = AsyncMock(return_value=b'{"model": "claude"}')
        mock_request.headers = Headers({"content-type": "application/json"})
        mock_request.query_params = QueryParams({})

        with pytest.raises(ProxyException) as exc:
            await pass_through_request(
                request=mock_request,
                target="http://test.com/v1/messages",
                custom_headers={},
                user_api_key_dict=MagicMock(),
            )

    assert exc.value.code == "429"
    assert exc.value.headers["retry-after"] == "30"
    assert exc.value.headers["rate_limit_type"] == "requests"
    assert exc.value.headers["reset_at"] == "2026-09-04 21:53:51 UTC"
