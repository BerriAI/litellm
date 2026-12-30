"""
Tests for shared aiohttp session auto-recovery.

When the shared session closes (e.g. network interruption, idle timeout),
add_shared_session_to_data should recreate it instead of permanently
falling back to per-request connections.

Fixes: https://github.com/BerriAI/litellm/issues/23806
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


@pytest.mark.asyncio
async def test_add_shared_session_attaches_open_session():
    """When the shared session is open, it should be attached to data."""
    from litellm.proxy.route_llm_request import add_shared_session_to_data

    mock_session = MagicMock()
    mock_session.closed = False

    with patch("litellm.proxy.proxy_server.shared_aiohttp_session", mock_session):
        data = {}
        await add_shared_session_to_data(data)
        assert data["shared_session"] is mock_session


@pytest.mark.asyncio
async def test_add_shared_session_recreates_closed_session():
    """When the shared session is closed, it should be recreated."""
    import litellm.proxy.route_llm_request as route_module
    from litellm.proxy import proxy_server as proxy_server_module
    from litellm.proxy.route_llm_request import add_shared_session_to_data

    # Reset the module-level lock so each test uses the current event loop
    route_module._shared_session_lock = None

    closed_session = MagicMock()
    closed_session.closed = True

    new_session = MagicMock()
    new_session.closed = False

    with patch.object(
        proxy_server_module,
        "shared_aiohttp_session",
        closed_session,
    ):
        with patch.object(
            proxy_server_module,
            "initialize_shared_aiohttp_session",
            new_callable=AsyncMock,
            return_value=new_session,
        ) as mock_init:
            data = {}
            await add_shared_session_to_data(data)

            mock_init.assert_called_once()
            assert data["shared_session"] is new_session
            assert proxy_server_module.shared_aiohttp_session is new_session


@pytest.mark.asyncio
async def test_add_shared_session_handles_recreation_failure():
    """When recreation fails, data should not contain shared_session."""
    import litellm.proxy.route_llm_request as route_module
    from litellm.proxy import proxy_server as proxy_server_module
    from litellm.proxy.route_llm_request import add_shared_session_to_data

    # Reset the module-level lock so each test uses the current event loop
    route_module._shared_session_lock = None

    closed_session = MagicMock()
    closed_session.closed = True

    with patch.object(
        proxy_server_module,
        "shared_aiohttp_session",
        closed_session,
    ):
        with patch.object(
            proxy_server_module,
            "initialize_shared_aiohttp_session",
            new_callable=AsyncMock,
            return_value=None,
        ):
            data = {}
            await add_shared_session_to_data(data)
            assert "shared_session" not in data


@pytest.mark.asyncio
async def test_add_shared_session_handles_recreation_exception():
    """When _initialize_shared_aiohttp_session raises, data should not contain shared_session."""
    import litellm.proxy.route_llm_request as route_module
    from litellm.proxy import proxy_server as proxy_server_module
    from litellm.proxy.route_llm_request import add_shared_session_to_data

    # Reset the module-level lock so each test uses the current event loop
    route_module._shared_session_lock = None

    closed_session = MagicMock()
    closed_session.closed = True

    with patch.object(
        proxy_server_module,
        "shared_aiohttp_session",
        closed_session,
    ):
        with patch.object(
            proxy_server_module,
            "initialize_shared_aiohttp_session",
            new_callable=AsyncMock,
            side_effect=RuntimeError("connection pool exhausted"),
        ):
            data = {}
            await add_shared_session_to_data(data)
            # Should gracefully handle exception — no shared_session attached
            assert "shared_session" not in data


@pytest.mark.asyncio
async def test_add_shared_session_no_session_available():
    """When no session was ever created, data should not contain shared_session."""
    from litellm.proxy.route_llm_request import add_shared_session_to_data

    with patch("litellm.proxy.proxy_server.shared_aiohttp_session", None):
        data = {}
        await add_shared_session_to_data(data)
        assert "shared_session" not in data


@pytest.mark.asyncio
async def test_add_shared_session_concurrent_recreation_uses_lock():
    """When multiple coroutines detect a closed session concurrently,
    only one should recreate it (double-checked locking via asyncio.Lock)."""
    import litellm.proxy.route_llm_request as route_module
    from litellm.proxy import proxy_server as proxy_server_module
    from litellm.proxy.route_llm_request import add_shared_session_to_data

    # Reset the module-level lock so each test is isolated
    route_module._shared_session_lock = None

    closed_session = MagicMock()
    closed_session.closed = True

    new_session = MagicMock()
    new_session.closed = False

    call_count = 0

    async def mock_init():
        nonlocal call_count
        call_count += 1
        # Simulate some async work
        await asyncio.sleep(0.01)
        return new_session

    with patch.object(
        proxy_server_module,
        "shared_aiohttp_session",
        closed_session,
    ):
        with patch.object(
            proxy_server_module,
            "initialize_shared_aiohttp_session",
            new_callable=AsyncMock,
            side_effect=mock_init,
        ):
            # Launch 5 concurrent calls
            results = [{} for _ in range(5)]
            await asyncio.gather(*(add_shared_session_to_data(d) for d in results))

            # Only 1 coroutine should have called _initialize (the rest see the
            # re-checked session as open under the lock)
            assert call_count == 1, f"Expected 1 init call, got {call_count}"
            # All should have the new session
            for d in results:
                assert d.get("shared_session") is new_session


@pytest.mark.asyncio
async def test_per_deployment_keepalive_timeout_uses_separate_shared_sessions_and_closes_all():
    import litellm.proxy.route_llm_request as route_module
    from litellm.proxy import proxy_server as proxy_server_module
    from litellm.proxy.route_llm_request import add_shared_session_to_data
    from litellm.router import Router

    route_module._shared_session_lock = None
    proxy_server_module.shared_aiohttp_sessions.clear()

    default_session = await proxy_server_module.initialize_shared_aiohttp_session()
    assert default_session is not None
    proxy_server_module.shared_aiohttp_session = default_session
    proxy_server_module.shared_aiohttp_sessions[float(proxy_server_module.AIOHTTP_KEEPALIVE_TIMEOUT)] = default_session

    router = Router(
        model_list=[
            {"model_name": "short-model", "litellm_params": {"model": "openai/gpt-4o", "keepalive_timeout": 2}},
            {
                "model_name": "short-model-2",
                "litellm_params": {"model": "openai/gpt-4o-mini", "keepalive_timeout": 2.0},
            },
            {"model_name": "long-model", "litellm_params": {"model": "openai/gpt-4o", "keepalive_timeout": 45}},
            {"model_name": "zero-model", "litellm_params": {"model": "openai/gpt-4o", "keepalive_timeout": 0}},
            {"model_name": "default-model", "litellm_params": {"model": "openai/gpt-4o"}},
        ]
    )

    try:
        short_data: dict[str, object] = {"model": "short-model"}
        short_data_2: dict[str, object] = {"model": "short-model-2"}
        long_data: dict[str, object] = {"model": "long-model"}
        zero_data: dict[str, object] = {"model": "zero-model"}
        default_data: dict[str, object] = {"model": "default-model"}

        await add_shared_session_to_data(short_data, llm_router=router)
        await add_shared_session_to_data(short_data_2, llm_router=router)
        await add_shared_session_to_data(long_data, llm_router=router)
        await add_shared_session_to_data(zero_data, llm_router=router)
        await add_shared_session_to_data(default_data, llm_router=router)

        short_session = short_data["shared_session"]
        long_session = long_data["shared_session"]
        zero_session = zero_data["shared_session"]

        assert short_session is short_data_2["shared_session"]
        assert short_session is not long_session
        assert short_session is not default_session
        assert long_session is not default_session
        assert zero_session is not default_session
        assert default_data["shared_session"] is default_session
        assert short_session.connector._keepalive_timeout == 2.0
        assert long_session.connector._keepalive_timeout == 45.0
        assert zero_session.connector._keepalive_timeout == 0.0

        await short_session.close()
        recreated_data: dict[str, object] = {"model": "short-model"}
        await add_shared_session_to_data(recreated_data, llm_router=router)
        recreated_session = recreated_data["shared_session"]
        assert recreated_session is not short_session
        assert not recreated_session.closed
        assert recreated_session.connector._keepalive_timeout == 2.0
    finally:
        tracked = list(proxy_server_module.shared_aiohttp_sessions.values())
        await proxy_server_module.close_shared_aiohttp_sessions()
        assert proxy_server_module.shared_aiohttp_session is None or proxy_server_module.shared_aiohttp_session.closed
        assert len(proxy_server_module.shared_aiohttp_sessions) == 0
        for session in tracked:
            assert session.closed


@pytest.mark.asyncio
async def test_untrusted_request_body_keepalive_timeout_does_not_create_session():
    import litellm.proxy.route_llm_request as route_module
    from litellm.proxy import proxy_server as proxy_server_module
    from litellm.proxy.route_llm_request import add_shared_session_to_data
    from litellm.router import Router

    route_module._shared_session_lock = None
    proxy_server_module.shared_aiohttp_sessions.clear()

    default_session = await proxy_server_module.initialize_shared_aiohttp_session()
    assert default_session is not None
    proxy_server_module.shared_aiohttp_session = default_session
    proxy_server_module.shared_aiohttp_sessions[float(proxy_server_module.AIOHTTP_KEEPALIVE_TIMEOUT)] = default_session

    router = Router(
        model_list=[
            {"model_name": "default-model", "litellm_params": {"model": "openai/gpt-4o"}},
        ]
    )

    try:
        forged_data: dict[str, object] = {"model": "default-model", "keepalive_timeout": 999}
        await add_shared_session_to_data(forged_data, llm_router=router)
        assert forged_data["shared_session"] is default_session
        assert 999.0 not in proxy_server_module.shared_aiohttp_sessions
    finally:
        await proxy_server_module.close_shared_aiohttp_sessions()
