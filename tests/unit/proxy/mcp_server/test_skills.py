from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from mcp import MCPError
from mcp.types import PaginatedRequestParams, ServerCapabilities

from litellm.proxy.mcp_server import skills
from litellm.proxy.mcp_server.contracts import OperationContext

VERSION = "2026-07-28"
URI = "skill://example/SKILL.md"


@pytest.mark.asyncio
@pytest.mark.parametrize("servers,version", [(None, VERSION), (("a", "b"), VERSION), (("a",), "2025-11-25")])
async def test_no_aggregate_or_legacy_skills(servers, version, monkeypatch):
    targets = AsyncMock()
    monkeypatch.setattr(skills, "_resource_targets", targets)
    with pytest.raises(MCPError):
        await skills.forward(
            OperationContext(None, mcp_servers=servers, protocol_version=version), PaginatedRequestParams()
        )
    targets.assert_not_called()


@pytest.mark.asyncio
async def test_skills_recheck_access_and_admission(monkeypatch):
    context = OperationContext(None, mcp_servers=("a",), protocol_version=VERSION)
    monkeypatch.setattr(skills, "disabled_capabilities", frozenset)
    targets = AsyncMock(return_value=())
    monkeypatch.setattr(skills, "_resource_targets", targets)
    params = PaginatedRequestParams(cursor="page")
    with pytest.raises(MCPError):
        await skills.forward(context, params)
    session = Mock(server_capabilities=ServerCapabilities(extensions={skills.SKILLS: {}}))
    session.send_request = AsyncMock(return_value=skills.SkillList(skills=[{"uri": URI}], nextCursor="next"))
    client = Mock(run_with_session=lambda send: send(session))
    targets.return_value = (SimpleNamespace(server=Mock(protocol_version=VERSION), client=client),)
    limit = AsyncMock(return_value=object())
    monkeypatch.setattr(skills.operations, "_mcp_server_rate_limit_rejection", limit)
    with pytest.raises(MCPError, match="rate limit"):
        await skills.forward(context, params)
    session.send_request.assert_not_called()
    limit.return_value = None
    listing = await skills.forward(context, params)
    assert listing.cache_scope == "private" and listing.next_cursor == "next"
    assert session.send_request.await_args.args[0].params.cursor == "page"
    session.send_request.return_value = skills.SkillResult(skill={"uri": URI})
    fetched = await skills.forward(context, skills.GetSkillParams(uri=URI))
    assert fetched.skill["uri"] == URI
    assert session.send_request.await_args.args[0].method == "skills/get"
    session.send_request.return_value = skills.SkillResult(skill={"uri": "skill://other/SKILL.md"})
    with pytest.raises(MCPError, match="different skill"):
        await skills.forward(context, skills.GetSkillParams(uri=URI))
    session.server_capabilities = ServerCapabilities()
    with pytest.raises(MCPError, match="unavailable"):
        await skills.forward(context, params)
