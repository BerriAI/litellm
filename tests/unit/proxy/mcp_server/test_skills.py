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


@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["auto", "2025-11-25", "unknown"])
async def test_unsupported_upstream_rejected_before_session(version, monkeypatch):
    context = OperationContext(None, mcp_servers=("demo",), protocol_version=VERSION)
    monkeypatch.setattr(skills, "disabled_capabilities", frozenset)
    target = SimpleNamespace(server=Mock(protocol_version=version), client=Mock())
    monkeypatch.setattr(skills, "_resource_targets", AsyncMock(return_value=(target,)))
    with pytest.raises(MCPError, match="unavailable"):
        await skills.forward(context, PaginatedRequestParams())
    target.client.run_with_session.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "servers,version,advertised", [(("demo",), VERSION, True), (None, VERSION, False), (("demo",), "auto", False)]
)
async def test_discovery_requires_one_explicit_compatible_server(servers, version, advertised, monkeypatch):
    from litellm.proxy.mcp_server import subscriptions

    async def run_with_session(read, **kwargs):
        return await read(Mock(server_capabilities=ServerCapabilities(extensions={skills.SKILLS: {}})))

    target = SimpleNamespace(
        server=Mock(protocol_version=version, transport="http"), client=Mock(run_with_session=run_with_session)
    )
    monkeypatch.setattr(subscriptions, "_targets", AsyncMock(return_value=(target,)))
    monkeypatch.setattr(skills.operations, "_mcp_server_rate_limit_rejection", AsyncMock(return_value=None))
    context = OperationContext(None, mcp_servers=servers, protocol_version=VERSION)
    _, capabilities = await subscriptions.subscription_capabilities(context)
    assert capabilities.extensions == ({skills.SKILLS: {}} if advertised else None)
