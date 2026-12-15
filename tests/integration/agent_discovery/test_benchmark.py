import asyncio
import json

import httpx
import pytest

from benchmark import compare


@pytest.mark.parametrize("status", [202, 409])
@pytest.mark.parametrize("changed", [False, True])
def test_pilot_requires_a_new_scan(status: int, changed: bool, capsys: pytest.CaptureFixture[str]) -> None:
    active = False

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal active
        if request.url.path.endswith("/sync"):
            return httpx.Response(status)
        if request.url.path.endswith("/completions"):
            return httpx.Response(200, json={"choices": [{"message": {"content": "pong"}}]})
        if request.method == "PUT":
            active = json.loads(request.content)["enabled"]
        advanced = request.method == "GET" and active and changed
        return httpx.Response(200, json={"revision": 1, "active_scan": "new" if advanced else "old", "published_at": 1})

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond), base_url="http://localhost") as api:
            await compare(api, api, 1, seconds=0.02)

    if status == 202 and not changed:
        with pytest.raises(AssertionError, match="old"):
            asyncio.run(run())
        return
    with pytest.raises(SystemExit) as result:
        asyncio.run(run())
    assert result.value.code == 2
    report = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert report["gate"] == "not established"
    assert ("p99_delta" in report) == changed
