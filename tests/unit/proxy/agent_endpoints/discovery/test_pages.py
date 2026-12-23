from collections.abc import Mapping
from typing import Final

import pytest

from litellm.proxy.agent_discovery.contracts import Agent, DiscoverySource, Page, ScopeMismatch
from litellm.proxy.agent_discovery.pages import (
    AgentCoreRuntime,
    FoundryObjects,
    check_vertex_project,
    parse,
    unique_fields,
)

FOUNDRY: Final = DiscoverySource(
    provider="azure_foundry", account="Finance", project="Core.Project_1", name="test", credential_name="qa"
)


VERTEX: Final = DiscoverySource(
    provider="vertex_ai",
    project="my-project",
    project_number="123",
    region="us-central1",
    name="test",
    credential_name="qa",
)


BILLING: Final = {"id": "opaque", "name": "Billing", "versions": {"latest": {"version": "3"}}}


def test_rejected_foundry_page_does_not_consume_object_ids():
    objects: Final = FoundryObjects()
    bad: Final = {**BILLING, "id": "asst_invalid", "name": "Other"}
    with pytest.raises(ValueError, match="invalid provider id"):
        parse(FOUNDRY, None, {"data": [BILLING, bad], "has_more": False}, objects)
    page: Final = parse(FOUNDRY, None, {"data": [BILLING], "has_more": False}, objects)
    assert [agent.name for agent in page.agents] == ["Billing"]


def test_foundry_preserves_project_name_and_keeps_cursor_separate():
    assert FOUNDRY.project == "Core.Project_1"
    page: Final = parse(
        FOUNDRY, None, {"data": [{**BILLING, "private": "discard"}], "has_more": True, "last_id": "opaque"}
    )
    assert page == Page(
        agents=(Agent(external_id="azure_foundry/finance/Core.Project_1/Billing", name="Billing", version="3"),),
        cursor="opaque",
    )


@pytest.mark.parametrize(
    "patch",
    [
        {"has_more": True},
        {"has_more": 1},
        {"has_more": True, "last_id": "other"},
        {"data": [BILLING, BILLING]},
        {"data": [BILLING, {**BILLING, "name": "Legal"}]},
        {"data": [{**BILLING, "object": "assistant"}]},
        {"data": [{**BILLING, "id": "asst_example"}]},
        {"data": [{**BILLING, "error": "partial"}]},
        {"data": [{"id": "abc"}]},
        {"data": [{**BILLING, "id": " "}]},
        {"data": [{**BILLING, "versions": {"latest": None}}]},
        {"error": "partial"},
        {"data": {}},
    ],
)
def test_incomplete_foundry_pages_are_not_empty_scans(patch: Mapping[str, object]):
    with pytest.raises(
        ValueError,
        match=r"pagination|last object|duplicate agent|Foundry name|provider id|validation error|invalid listing|provider error",
    ):
        parse(FOUNDRY, None, {"data": [BILLING], "has_more": False, **patch})


@pytest.mark.parametrize("project,region", [("123", "us-west1"), ("456", "us-central1"), ("my-project", "us-central1")])
def test_vertex_rejects_same_short_id_outside_verified_scope(project: str, region: str):
    name: Final = f"projects/{project}/locations/{region}/reasoningEngines/55"
    with pytest.raises(ScopeMismatch):
        parse(VERTEX, None, {"reasoningEngines": [{"name": name}]})


@pytest.mark.parametrize("project_id", [None, 123, "", "123", "bad project", "other"])
def test_vertex_rejects_invalid_project_identity(project_id: object):
    with pytest.raises(ScopeMismatch):
        check_vertex_project(VERTEX, {"name": "projects/123", "projectId": project_id})


def test_vertex_reads_custom_engine_ids_beside_numeric_ones():
    prefix: Final = "projects/123/locations/us-central1/reasoningEngines/"
    names: Final = tuple(prefix + engine for engine in ("billing-agent", "55", "7" + "a" * 62))
    page: Final = parse(VERTEX, None, {"reasoningEngines": [{"name": name} for name in names]})
    assert tuple(agent.external_id for agent in page.agents) == names


@pytest.mark.parametrize("engine", ["", "Billing", "billing/agent", "-billing", "billing_agent", "a" * 64])
def test_vertex_rejects_a_malformed_engine_id(engine: str):
    name: Final = f"projects/123/locations/us-central1/reasoningEngines/{engine}"
    with pytest.raises(ScopeMismatch):
        parse(VERTEX, None, {"reasoningEngines": [{"name": name}]})


def test_vertex_empty_proto_and_repeated_token():
    assert parse(VERTEX, None, {}) == Page(agents=())
    with pytest.raises(ValueError, match="repeated continuation"):
        parse(VERTEX, "again", {"nextPageToken": "again"})
    with pytest.raises(ValueError, match="duplicate field"):
        unique_fields([("reasoningEngines", []), ("reasoningEngines", [])])


@pytest.mark.parametrize("runtime_id", [None, "", " ", 42, "invalid", "A" * 49 + "-abcdefghij"])
def test_aws_rejects_malformed_id_even_when_arn_matches(runtime_id: str | int | None):
    aws: Final = DiscoverySource(
        name="Finance", provider="aws_agentcore", credential_name="qa", account="123456789012", region="us-east-1"
    )
    row: Final[Mapping[str, object]] = {
        **({"agentRuntimeId": runtime_id} if runtime_id is not None else {}),
        "agentRuntimeArn": f"{aws.runtime_prefix}{runtime_id}",
        "agentRuntimeName": "Finance",
        "agentRuntimeVersion": "1",
    }
    with pytest.raises(ValueError, match=r"agentRuntimeId|provider id"):
        parse(aws, None, {"agentRuntimes": [row]})


def test_full_foundry_page_keeps_last_object():
    rows: Final = [{"id": str(i), "name": str(i)} for i in range(100)]
    body: Final = {"data": rows, "has_more": True, "last_id": "99"}
    page: Final = parse(FOUNDRY, None, body)
    assert len(page.agents) == 100
    assert page.cursor == "99"
    assert page.agents[-1] == Agent(external_id=FOUNDRY.scope + "/99", name="99")


@pytest.mark.parametrize(
    "arn",
    [
        "arn:aws:bedrock-agentcore:us-west-2:123456789012:runtime/Billing-abcdefghij",
        "arn:aws:bedrock-agentcore:us-east-1:123456789013:runtime/Billing-abcdefghij",
        "arn:aws-cn:bedrock-agentcore:us-east-1:123456789012:runtime/Billing-abcdefghij",
        "arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/Billing-abcdefghik",
        "arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/Billing-abcdefghij-extra",
    ],
)
def test_aws_rejects_arn_from_another_scope_or_runtime(arn: str):
    aws: Final = DiscoverySource(
        name="Finance", provider="aws_agentcore", credential_name="qa", account="123456789012", region="us-east-1"
    )
    row: Final = {
        "agentRuntimeArn": arn,
        "agentRuntimeId": "Billing-abcdefghij",
        "agentRuntimeName": "Billing",
        "agentRuntimeVersion": "1",
    }
    with pytest.raises(ScopeMismatch):
        parse(aws, None, {"agentRuntimes": [row]})


@pytest.mark.parametrize(
    "field,value",
    [
        ("agentRuntimeName", None),
        ("agentRuntimeVersion", None),
        ("agentRuntimeVersion", "0"),
        ("agentRuntimeVersion", "00001"),
        ("agentRuntimeVersion", "100000"),
        ("agentRuntimeVersion", "fake"),
    ],
)
def test_aws_requires_a_named_version(field: str, value: str | None):
    aws: Final = DiscoverySource(
        name="prod", provider="aws_agentcore", credential_name="qa", account="123456789012", region="us-east-1"
    )
    name: Final = "A" * 48
    runtime_id: Final = name + "-abcdefghij"
    arn: Final = aws.runtime_prefix + runtime_id
    row: Final = {
        "agentRuntimeArn": arn,
        "agentRuntimeId": runtime_id,
        "agentRuntimeName": name,
        "agentRuntimeVersion": "99999",
    }
    assert parse(aws, None, {"agentRuntimes": [row]}).agents == (Agent(external_id=arn, name=name, version="99999"),)
    broken: Final = {key: text for key, text in {**row, field: value}.items() if text is not None}
    with pytest.raises(ValueError, match=field):
        parse(aws, None, {"agentRuntimes": [broken]})


@pytest.mark.parametrize(
    "number,project_id",
    [("123", "other-project"), ("456", "my-project")],
)
def test_vertex_requires_both_project_identifiers(number: str, project_id: str):
    check_vertex_project(VERTEX, {"name": "projects/123", "projectId": "my-project"})
    with pytest.raises(ScopeMismatch):
        check_vertex_project(VERTEX, {"name": f"projects/{number}", "projectId": project_id})


def test_vertex_rejects_a_source_without_a_vertex_project():
    aws: Final = DiscoverySource(
        name="prod", provider="aws_agentcore", credential_name="qa", account="123456789012", region="us-east-1"
    )
    with pytest.raises(ScopeMismatch):
        check_vertex_project(aws, {"name": "projects/None", "projectId": "qa-project"})


def test_agentcore_rejects_a_source_without_an_aws_account():
    runtime: Final = AgentCoreRuntime(
        agentRuntimeArn="arn:aws:bedrock-agentcore:us-central1:None:runtime/Billing-abcdefghij",
        agentRuntimeName="Billing",
        agentRuntimeId="Billing-abcdefghij",
        agentRuntimeVersion="1",
    )
    with pytest.raises(ScopeMismatch):
        runtime.check_scope(VERTEX)


def test_vertex_project_alias_checks_the_full_response():
    numeric: Final = DiscoverySource.model_validate({**VERTEX.model_dump(), "project": "123"})
    metadata: Final = {"name": "projects/123", "projectId": "my-project"}
    check_vertex_project(numeric, metadata)
    assert numeric.scope == VERTEX.scope
    with pytest.raises(ScopeMismatch):
        check_vertex_project(numeric, {**metadata, "error": {"code": 403}})


@pytest.mark.parametrize("token", ["x" * 2048, "x" * 2049, " fake", "a b", "a\t", "a\n"])
def test_agentcore_accepts_only_continuations_it_can_send_back(token: str):
    aws: Final = DiscoverySource(
        name="prod", provider="aws_agentcore", credential_name="qa", account="123456789012", region="us-east-1"
    )
    body: Final[Mapping[str, object]] = {"agentRuntimes": [], "nextToken": token}
    if len(token) == 2048:
        assert parse(aws, None, body).cursor == token
    else:
        with pytest.raises(ValueError, match="invalid continuation"):
            parse(aws, None, body)
