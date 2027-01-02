import base64
import hashlib
import os
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, patch

import pytest
from mcp.shared.exceptions import MCPError
from mcp.types import (
    INVALID_PARAMS,
    METHOD_NOT_FOUND,
    BlobResourceContents,
    DiscoverRequest,
    DiscoverResult,
    PaginatedRequestParams,
    ReadResourceRequest,
    ReadResourceRequestParams,
    ReadResourceResult,
    TextResourceContents,
)

from litellm.proxy import proxy_server
from litellm.proxy._types import LiteLLM_ObjectPermissionTable, UserAPIKeyAuth
from litellm.proxy.mcp_server import operations, server
from litellm.proxy.mcp_server.contracts import OperationContext
from litellm.proxy.mcp_server.mcp_context import _mcp_proxy_mode
from litellm.proxy.mcp_server.mcp_server_manager import MCPServerConfig, global_mcp_server_manager
from litellm.proxy.mcp_server.operations import GatewayOperations, prepare_context
from litellm.proxy.mcp_server.skills import (
    GetSkillRequestParams,
    SkillEntry,
    get_skill,
    list_skills,
)

MODERN: Final = "2026-07-28"
EXTENSION: Final = "io.modelcontextprotocol/skills"
SPEC: Final = '{"openapi":"3.0.3","info":{"title":"orders","version":"1"},"paths":{}}'


def _manifest(name: str, extra: str = "") -> str:
    return f"---\nname: {name}\ndescription: How to use {name}\n{extra}---\n\nFollow the steps\n"


def _write(root: Path, files: Mapping[str, str | bytes]) -> Path:
    for path, content in files.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content.encode() if isinstance(content, str) else content)
    return root


def _config(tmp_path: Path, skills: Path, **overrides: object) -> MCPServerConfig:
    (tmp_path / "openapi.json").write_text(SPEC)
    return {
        "url": "http://127.0.0.1:4901",
        "spec_path": str(tmp_path / "openapi.json"),
        "skills_path": str(skills),
        **overrides,
    }


async def _load(tmp_path: Path, **skills: Path) -> None:
    await global_mcp_server_manager.load_servers_from_config(
        {name: _config(tmp_path, folder, server_id=f"{name}-id") for name, folder in skills.items()}
    )


def _context(
    *granted: str, scope: tuple[str, ...] | None = None, version: str = MODERN, client_ip: str | None = None
) -> OperationContext:
    caller: Final = UserAPIKeyAuth(
        api_key="hashed",
        object_permission=LiteLLM_ObjectPermissionTable(object_permission_id="grants", mcp_servers=list(granted)),
    )
    return prepare_context(caller, mcp_servers=scope, protocol_version=version, client_ip=client_ip)


async def _listed(context: OperationContext) -> tuple[SkillEntry, ...]:
    return (await list_skills(context, PaginatedRequestParams())).skills


async def _names(context: OperationContext) -> list[object]:
    return [skill.frontmatter["name"] for skill in await _listed(context)]


async def _read(context: OperationContext, uri: str) -> TextResourceContents | BlobResourceContents:
    result: Final = await GatewayOperations().execute(
        ReadResourceRequest(params=ReadResourceRequestParams(uri=uri)), context
    )
    assert isinstance(result, ReadResourceResult)
    (content,) = result.contents
    return content


async def _get_error(context: OperationContext, uri: str) -> tuple[int, str]:
    with pytest.raises(MCPError) as raised:
        await get_skill(context, GetSkillRequestParams(uri=uri))
    return raised.value.error.code, raised.value.error.message


def _digest(content: bytes) -> str:
    return f"sha256:{hashlib.sha256(content).hexdigest()}"


@pytest.mark.asyncio
async def test_listing_describes_every_file_and_keeps_the_complete_frontmatter(tmp_path: Path) -> None:
    extra: Final = "license: MIT\nmetadata:\n  version: 2\n  tags: [money, 1.5, true, null]\n"
    folder: Final = _write(
        tmp_path / "skills",
        {
            "refund-flow/SKILL.md": _manifest("refund-flow", extra),
            "refund-flow/references/deep/the policy.md": "30 days\n",
            "ship-order/SKILL.md": _manifest("ship-order"),
            "not-a-skill/readme.md": "no manifest here",
        },
    )
    await _load(tmp_path, orders=folder)

    refund, ship = await _listed(_context("orders-id"))

    assert refund.uri == "skill://orders/refund-flow/SKILL.md"
    assert refund.frontmatter == {
        "name": "refund-flow",
        "description": "How to use refund-flow",
        "license": "MIT",
        "metadata": {"version": 2, "tags": ["money", 1.5, True, None]},
    }
    on_disk: Final = {
        "skill://orders/refund-flow/SKILL.md": (folder / "refund-flow/SKILL.md").read_bytes(),
        "skill://orders/refund-flow/references/deep/the%20policy.md": b"30 days\n",
    }
    assert {item.uri: (item.digest, item.size) for item in refund.resources} == {
        uri: (_digest(content), len(content)) for uri, content in on_disk.items()
    }
    assert ship.uri == "skill://orders/ship-order/SKILL.md"
    fetched: Final = await get_skill(_context("orders-id"), GetSkillRequestParams(uri=refund.uri))
    assert fetched.skill == refund
    assert fetched.cache_scope == "private"


@pytest.mark.asyncio
async def test_a_nested_manifest_is_a_supporting_file(tmp_path: Path) -> None:
    folder: Final = _write(
        tmp_path / "skills",
        {"outer/SKILL.md": _manifest("outer"), "outer/inner/SKILL.md": _manifest("inner")},
    )
    await _load(tmp_path, orders=folder)

    (outer,) = await _listed(_context("orders-id"))

    assert [item.uri for item in outer.resources] == [
        "skill://orders/outer/SKILL.md",
        "skill://orders/outer/inner/SKILL.md",
    ]


@pytest.mark.asyncio
async def test_a_file_changed_after_loading_still_matches_its_published_digest(tmp_path: Path) -> None:
    folder: Final = _write(tmp_path / "skills", {"refund/SKILL.md": _manifest("refund"), "refund/policy.md": "old"})
    await _load(tmp_path, orders=folder)
    (folder / "refund/policy.md").write_text("new and longer")

    (skill,) = await _listed(_context("orders-id"))
    policy: Final = next(item for item in skill.resources if item.uri.endswith("policy.md"))
    content: Final = await _read(_context("orders-id"), policy.uri)

    assert isinstance(content, TextResourceContents)
    assert content.text == "old"
    assert (policy.digest, policy.size) == (_digest(b"old"), 3)


@pytest.mark.asyncio
async def test_text_and_binary_files_come_back_byte_for_byte(tmp_path: Path) -> None:
    text: Final = b"\xef\xbb\xbfline one\r\nline two\r\n"
    binary: Final = b"\x89PNG\r\n\x00\xff"
    folder: Final = _write(
        tmp_path / "skills", {"refund/SKILL.md": _manifest("refund"), "refund/notes.md": text, "refund/a.png": binary}
    )
    await _load(tmp_path, orders=folder)

    notes: Final = await _read(_context("orders-id"), "skill://orders/refund/notes.md")
    image: Final = await _read(_context("orders-id"), "skill://orders/refund/a.png")

    assert isinstance(notes, TextResourceContents)
    assert notes.text.encode("utf-8") == text
    assert notes.mime_type == "text/markdown"
    assert isinstance(image, BlobResourceContents)
    assert base64.b64decode(image.blob) == binary
    assert image.mime_type == "image/png"


@pytest.mark.asyncio
async def test_a_configmap_mount_loads_each_file_once(tmp_path: Path) -> None:
    folder: Final = _write(
        tmp_path / "skills",
        {"refund/..2027_01_01/SKILL.md": _manifest("refund"), "refund/..2027_01_01/policy.md": "30 days"},
    )
    (folder / "refund/..data").symlink_to("..2027_01_01")
    (folder / "refund/SKILL.md").symlink_to("..data/SKILL.md")
    (folder / "refund/policy.md").symlink_to("..data/policy.md")
    await _load(tmp_path, orders=folder)

    (skill,) = await _listed(_context("orders-id"))

    assert [item.uri for item in skill.resources] == [
        "skill://orders/refund/SKILL.md",
        "skill://orders/refund/policy.md",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("link", ["refund/leak.md", "refund/leak", "refund/references/leak.md", "leaked"])
async def test_a_symlink_out_of_the_folder_is_refused(
    tmp_path: Path, link: str, caplog: pytest.LogCaptureFixture
) -> None:
    outside: Final = _write(tmp_path / "outside", {"leaked/SKILL.md": _manifest("leaked", "secret: hunter2\n")})
    folder: Final = _write(
        tmp_path / "skills",
        {"refund/SKILL.md": _manifest("refund"), "refund/references/a.md": "a", "valid/SKILL.md": _manifest("valid")},
    )
    (folder / link).symlink_to(outside / ("leaked/SKILL.md" if link.endswith(".md") else "leaked"))
    await _load(tmp_path, orders=folder)

    skills: Final = await _listed(_context("orders-id"))

    assert [skill.frontmatter["name"] for skill in skills] == (["refund", "valid"] if link == "leaked" else ["valid"])
    assert "hunter2" not in repr(skills)
    with pytest.raises(MCPError) as raised:
        await _read(_context("orders-id"), f"skill://orders/{link}")
    assert raised.value.error.code == INVALID_PARAMS
    assert "links outside skills_path" in caplog.text
    assert "hunter2" not in caplog.text


@pytest.mark.asyncio
async def test_a_folder_link_loop_skips_only_that_skill(tmp_path: Path) -> None:
    folder: Final = _write(
        tmp_path / "skills", {"loop/SKILL.md": _manifest("loop"), "valid/SKILL.md": _manifest("valid")}
    )
    (folder / "loop/again").symlink_to("..")
    await _load(tmp_path, orders=folder)

    assert await _names(_context("orders-id")) == ["valid"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "files",
    [
        pytest.param({"SKILL.md": _manifest("other")}, id="name-differs-from-folder"),
        pytest.param({"SKILL.md": "---\nname: broken\n---\n"}, id="missing-description"),
        pytest.param({"SKILL.md": '---\nname: broken\ndescription: " "\n---\n'}, id="blank-description"),
        pytest.param({"SKILL.md": f"---\nname: broken\ndescription: {'x' * 1025}\n---\n"}, id="long-description"),
        pytest.param({"SKILL.md": _manifest("broken", "released: 2026-01-01\n")}, id="unquoted-date"),
        pytest.param({"SKILL.md": _manifest("broken", "ratio: .nan\n")}, id="not-a-number"),
        pytest.param({"SKILL.md": _manifest("broken", 'text: "\\uD800"\n')}, id="lone-surrogate"),
        pytest.param({"SKILL.md": "---\nname: [broken\n---\n"}, id="malformed-yaml"),
        pytest.param({"SKILL.md": "just text"}, id="no-frontmatter"),
        pytest.param({"SKILL.md": b"---\nname: \xff\n---\n"}, id="manifest-is-not-utf8"),
        pytest.param({"SKILL.md/file.md": "manifest is a folder"}, id="manifest-is-a-folder"),
        pytest.param(
            {"SKILL.md": _manifest("broken"), **{f"{number}.txt": "" for number in range(512)}}, id="513-files"
        ),
        pytest.param({"SKILL.md": _manifest("broken"), "big.bin": bytes(16 * 1024 * 1024)}, id="over-16-mib"),
    ],
)
async def test_an_invalid_skill_is_skipped_while_its_neighbor_loads(
    tmp_path: Path, files: Mapping[str, str | bytes], caplog: pytest.LogCaptureFixture
) -> None:
    folder: Final = _write(tmp_path / "skills", {"valid/SKILL.md": _manifest("valid")})
    _write(folder / "broken", files)
    await _load(tmp_path, orders=folder)

    assert await _names(_context("orders-id")) == ["valid"]
    (warning,) = [message for message in caplog.messages if "skipping skill folder" in message]
    assert "orders" in warning
    assert "'broken'" in warning


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["Upper", "two--hyphens", "-lead", "under_score", "a" * 65])
async def test_a_folder_with_an_invalid_skill_name_is_skipped(tmp_path: Path, name: str) -> None:
    await _load(tmp_path, orders=_write(tmp_path / "skills", {f"{name}/SKILL.md": _manifest(name)}))

    assert await _names(_context("orders-id")) == []


@pytest.mark.asyncio
async def test_a_skill_exactly_at_the_limits_loads(tmp_path: Path) -> None:
    name: Final = "a" * 64
    manifest: Final = f"---\nname: {name}\ndescription: {'x' * 1024}\n---\n"
    files: Final = {f"{name}/{number}.txt": "" for number in range(510)}
    padding: Final = bytes(16 * 1024 * 1024 - len(manifest))
    folder: Final = _write(tmp_path / "skills", {f"{name}/SKILL.md": manifest, f"{name}/padding.bin": padding, **files})
    await _load(tmp_path, orders=folder)

    (skill,) = await _listed(_context("orders-id"))

    assert len(skill.resources) == 512
    assert sum(item.size for item in skill.resources) == 16 * 1024 * 1024


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"spec_path": None}, id="no-spec-path"),
        pytest.param({"skills_path": "/does/not/exist"}, id="missing-folder"),
        pytest.param({"skills_path": __file__}, id="path-is-a-file"),
        pytest.param({"skills_path": ""}, id="empty-path"),
    ],
)
async def test_a_bad_skills_path_fails_startup_and_names_the_server(
    tmp_path: Path, overrides: Mapping[str, object]
) -> None:
    config: Final = _config(tmp_path, _write(tmp_path / "skills", {"a/SKILL.md": _manifest("a")}), **overrides)

    with pytest.raises(ValueError, match=r"'orders'.*skills_path"):
        await global_mcp_server_manager.load_servers_from_config({"orders": config})


@pytest.mark.asyncio
async def test_servers_sharing_a_skill_name_stay_separate_on_the_combined_endpoint(tmp_path: Path) -> None:
    await _load(
        tmp_path,
        orders=_write(tmp_path / "one", {"refund/SKILL.md": _manifest("refund", "owner: orders\n")}),
        billing=_write(tmp_path / "two", {"refund/SKILL.md": _manifest("refund", "owner: billing\n")}),
    )

    combined: Final = await _listed(_context("orders-id", "billing-id"))
    scoped: Final = await _listed(_context("orders-id", "billing-id", scope=("billing",)))

    assert {skill.uri: skill.frontmatter["owner"] for skill in combined} == {
        "skill://orders/refund/SKILL.md": "orders",
        "skill://billing/refund/SKILL.md": "billing",
    }
    assert [skill.uri for skill in scoped] == ["skill://billing/refund/SKILL.md"]


@pytest.mark.asyncio
async def test_a_caller_without_access_cannot_tell_that_a_skill_exists(tmp_path: Path) -> None:
    await _load(
        tmp_path,
        orders=_write(tmp_path / "one", {"refund/SKILL.md": _manifest("refund")}),
        billing=_write(tmp_path / "two", {"invoice/SKILL.md": _manifest("invoice")}),
    )
    outsider: Final = _context("billing-id")
    hidden: Final = "skill://orders/refund/SKILL.md"

    assert await _names(outsider) == ["invoice"]
    assert await _listed(_context()) == ()
    assert await _get_error(outsider, hidden) == await _get_error(outsider, "skill://orders/no-such/SKILL.md")
    assert (await _get_error(outsider, hidden))[0] == INVALID_PARAMS
    with patch.object(operations, "mcp_read_resource", AsyncMock(side_effect=MCPError(code=-1, message="upstream"))):
        with pytest.raises(MCPError, match="upstream"):
            await _read(outsider, hidden)


@pytest.mark.asyncio
async def test_an_internal_only_server_hides_its_skills_from_public_addresses(tmp_path: Path) -> None:
    folder: Final = _write(tmp_path / "skills", {"refund/SKILL.md": _manifest("refund")})
    await global_mcp_server_manager.load_servers_from_config(
        {"orders": _config(tmp_path, folder, server_id="orders-id", available_on_public_internet=False)}
    )

    assert await _names(_context("orders-id", client_ip="10.0.0.5")) == ["refund"]
    assert await _names(_context("orders-id", client_ip="8.8.8.8")) == []


@pytest.mark.asyncio
async def test_a_database_server_with_the_same_id_exposes_no_skills(tmp_path: Path) -> None:
    await _load(tmp_path, orders=_write(tmp_path / "skills", {"refund/SKILL.md": _manifest("refund")}))
    replaced: Final = global_mcp_server_manager.config_mcp_servers["orders-id"]
    assert await _names(_context("orders-id")) == ["refund"]

    with patch.dict(global_mcp_server_manager.registry, {"orders-id": replaced}):
        assert await _names(_context("orders-id")) == []


@pytest.mark.asyncio
async def test_reloading_the_config_without_skills_path_drops_the_skills(tmp_path: Path) -> None:
    folder: Final = _write(tmp_path / "skills", {"refund/SKILL.md": _manifest("refund")})
    await _load(tmp_path, orders=folder)
    await global_mcp_server_manager.load_servers_from_config(
        {"orders": _config(tmp_path, folder, server_id="orders-id", skills_path=None)}
    )

    assert await _names(_context("orders-id")) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "version,granted,disabled,advertised",
    [
        pytest.param(MODERN, "orders-id", [], True, id="visible-skill"),
        pytest.param("2025-11-25", "orders-id", [], False, id="older-revision"),
        pytest.param(MODERN, "plain-id", [], False, id="no-visible-skill"),
        pytest.param(MODERN, "orders-id", ["resources"], False, id="resources-disabled"),
    ],
)
async def test_discovery_advertises_skills_only_to_callers_who_can_use_them(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    version: str,
    granted: str,
    disabled: list[str],
    advertised: bool,
) -> None:
    monkeypatch.setitem(proxy_server.general_settings, "mcp_disabled_capabilities", disabled)
    monkeypatch.setitem(proxy_server.general_settings, "mcp_advertised_versions", ["2025-11-25", MODERN])
    await _load(
        tmp_path,
        orders=_write(tmp_path / "skills", {"refund/SKILL.md": _manifest("refund")}),
        plain=_write(tmp_path / "plain", {"readme.md": "no skills"}),
    )

    result: Final = await GatewayOperations().execute(DiscoverRequest(), _context(granted, version=version))

    assert isinstance(result, DiscoverResult)
    assert result.capabilities.extensions == ({EXTENSION: {}} if advertised else None)
    assert (result.capabilities.resources is not None) is advertised


@pytest.mark.asyncio
@pytest.mark.parametrize("version,disabled", [("2025-11-25", []), (MODERN, ["resources"])])
async def test_skill_methods_are_not_found_without_support(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str, disabled: list[str]
) -> None:
    monkeypatch.setitem(proxy_server.general_settings, "mcp_disabled_capabilities", disabled)
    await _load(tmp_path, orders=_write(tmp_path / "skills", {"refund/SKILL.md": _manifest("refund")}))
    context: Final = _context("orders-id", version=version)

    with pytest.raises(MCPError) as raised:
        await list_skills(context, PaginatedRequestParams())
    assert raised.value.error.code == METHOD_NOT_FOUND
    assert (await _get_error(context, "skill://orders/refund/SKILL.md"))[0] == METHOD_NOT_FOUND


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method,params",
    [("skills/list", PaginatedRequestParams()), ("skills/get", GetSkillRequestParams(uri="skill://a/b/SKILL.md"))],
)
async def test_the_proxy_endpoint_rejects_skill_methods(
    method: str, params: PaginatedRequestParams | GetSkillRequestParams
) -> None:
    entry: Final = server.server.get_request_handler(method)
    assert entry is not None
    token: Final = _mcp_proxy_mode.set(True)
    try:
        with pytest.raises(MCPError, match="unavailable on /mcp/proxy") as raised:
            await entry.handler(SimpleNamespace(), params)
    finally:
        _mcp_proxy_mode.reset(token)
    assert raised.value.error.code == METHOD_NOT_FOUND


@pytest.mark.asyncio
async def test_a_cursor_is_rejected(tmp_path: Path) -> None:
    await _load(tmp_path, orders=_write(tmp_path / "skills", {"refund/SKILL.md": _manifest("refund")}))

    with pytest.raises(MCPError) as raised:
        await list_skills(_context("orders-id"), PaginatedRequestParams(cursor="next"))
    assert raised.value.error.code == INVALID_PARAMS


@pytest.mark.asyncio
async def test_reading_a_missing_file_of_a_skill_server_is_invalid_params(tmp_path: Path) -> None:
    await _load(tmp_path, orders=_write(tmp_path / "skills", {"refund/SKILL.md": _manifest("refund")}))

    for uri in ("skill://orders/refund/nope.md", "skill://orders/refund/../../openapi.json"):
        with pytest.raises(MCPError) as raised:
            await _read(_context("orders-id"), uri)
        assert raised.value.error.code == INVALID_PARAMS


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "uri", ["file:///thing", "skill://upstream/refund/SKILL.md", "skill://orders2/refund/SKILL.md"]
)
async def test_a_uri_that_is_not_a_loaded_skill_still_reads_from_the_upstream(tmp_path: Path, uri: str) -> None:
    await _load(tmp_path, orders=_write(tmp_path / "skills", {"refund/SKILL.md": _manifest("refund")}))
    upstream: Final = AsyncMock(
        return_value=ReadResourceResult(contents=[TextResourceContents(uri=uri, text="from upstream")])
    )

    with patch.object(global_mcp_server_manager, "read_resource_from_server", upstream):
        content: Final = await _read(_context("orders-id"), uri)

    assert isinstance(content, TextResourceContents)
    assert content.text == "from upstream"
    assert upstream.await_args.kwargs["url"] == uri


@pytest.mark.asyncio
@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
async def test_a_named_pipe_does_not_hang_loading(tmp_path: Path) -> None:
    folder: Final = _write(
        tmp_path / "skills", {"pipe/SKILL.md": _manifest("pipe"), "valid/SKILL.md": _manifest("valid")}
    )
    os.mkfifo(folder / "pipe/data")
    await _load(tmp_path, orders=folder)

    assert await _names(_context("orders-id")) == ["valid"]
