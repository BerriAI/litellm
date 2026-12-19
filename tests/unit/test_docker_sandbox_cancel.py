import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from litellm.harness.sandbox.docker import DockerSandbox


@pytest.mark.asyncio
async def test_docker_kills_subprocess_on_cancelled_error() -> None:
    sandbox = DockerSandbox(image="python:3.12-slim")
    handle = MagicMock()
    handle.kill = AsyncMock()

    async def _hang(*args, **kwargs):
        await asyncio.sleep(10)

    with (
        patch.object(sandbox, "_spawn", AsyncMock(return_value=handle)),
        patch("litellm.harness.sandbox.docker._communicate", side_effect=_hang),
    ):
        task = asyncio.create_task(sandbox._docker(["ps"]))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    handle.kill.assert_awaited_once()
