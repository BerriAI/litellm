from collections.abc import Mapping
from typing import Final

import pytest
from pydantic import ValidationError

from litellm.proxy.agent_discovery.contracts import (
    Agent,
    AgentCoreRuntime,
    FoundryObjects,
    Page,
    ScopeMismatch,
    DiscoverySource,
    check_vertex_project,
    parse,
    unique_fields,
)

FOUNDRY: Final = DiscoverySource(
    provider="azure_foundry", account="Finance", project="Core.Project_1", name="test", identity_ref="qa"
)
VERTEX: Final = DiscoverySource(
    provider="vertex_ai",
    project="my-project",
    project_number="123",
    region="us-central1",
    name="test",
    identity_ref="qa",
)
BILLING: Final = {"id": "opaque", "name": "Billing", "versions": {"latest": {"version": "3"}}}


@pytest.mark.parametrize(
    "patch",
    [
        {"name": ""},
        {"name": "\t  "},
        {"project": "1"},
        {"account": "wrong/scope"},
        {"project": "../path"},
        {"region": "us-east-1"},
        {"interval_seconds": 59},
        {"interval_seconds": 604801},
        {"identity_ref": "unlisted/identity"},
        {"token": "fake"},
    ],
)
def test_invalid_source(patch: Mapping[str, object]):
    with pytest.raises(ValidationError):
        DiscoverySource.model_validate({**FOUNDRY.model_dump(), **patch})


def test_page_requires_visible_names_and_text_cursors():
    with pytest.raises(ValidationError, match="name"):
        Page.model_validate({"agents": [{"external_id": "one", "name": "  "}]})
    with pytest.raises(ValidationError, match="cursor"):
        Page.model_validate({"agents": [], "cursor": b"next"})


def test_page_retains_only_inventory_fields_and_rejects_duplicate_agents():
    row: Final = {"external_id": "one", "name": "Billing", "private": "discard"}
    page: Final = Page.model_validate({"agents": [row, {**row, "external_id": "two"}]})
    assert page.model_dump(mode="json") == {
        "agents": [
            {"external_id": "one", "name": "Billing", "version": None},
            {"external_id": "two", "name": "Billing", "version": None},
        ],
        "cursor": None,
    }
    with pytest.raises(ValidationError, match="duplicate agent id"):
        Page.model_validate({"agents": [row, {**row, "version": "2"}]})
    with pytest.raises(ValidationError, match="duplicate agent id"):
        Page.model_validate({"agents": [row, {**row, "name": "Renamed"}]})


@pytest.mark.parametrize("project", ["0123", "456", "1wrong", "short", "a" * 31, "abc-d-"])
def test_vertex_source_requires_a_project_id_or_its_own_number(project: str):
    with pytest.raises(ValidationError, match="invalid Vertex project"):
        DiscoverySource.model_validate({**VERTEX.model_dump(), "project": project})


def test_vertex_number_has_one_canonical_quota():
    numeric: Final = DiscoverySource.model_validate({**VERTEX.model_dump(), "project": "1", "project_number": "1"})
    named: Final = DiscoverySource.model_validate({**VERTEX.model_dump(), "project_number": "1"})
    assert numeric.scope == named.scope
    with pytest.raises(ValidationError, match="project_number"):
        DiscoverySource.model_validate({**VERTEX.model_dump(), "project_number": "0123"})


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


def test_vertex_empty_proto_and_repeated_token():
    assert parse(VERTEX, None, {}) == Page(agents=())
    with pytest.raises(ValueError, match="repeated continuation"):
        parse(VERTEX, "again", {"nextPageToken": "again"})
    with pytest.raises(ValueError, match="duplicate field"):
        unique_fields([("reasoningEngines", []), ("reasoningEngines", [])])


@pytest.mark.parametrize("runtime_id", [None, "", " ", 42, "invalid", "A" * 49 + "-abcdefghij"])
def test_aws_rejects_malformed_id_even_when_arn_matches(runtime_id: str | int | None):
    aws: Final = DiscoverySource(
        name="Finance", provider="aws_agentcore", identity_ref="qa", account="123456789012", region="us-east-1"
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


@pytest.mark.parametrize("account", ["12345678901", "1234567890123", "12345678901a"])
def test_aws_account_requires_twelve_digits(account: str):
    with pytest.raises(ValidationError, match="AWS account number"):
        DiscoverySource(
            name="Finance", provider="aws_agentcore", identity_ref="qa", account=account, region="us-east-1"
        )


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
        name="Finance", provider="aws_agentcore", identity_ref="qa", account="123456789012", region="us-east-1"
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
        name="prod", provider="aws_agentcore", identity_ref="qa", account="123456789012", region="us-east-1"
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
    ("region", "partition"),
    [("us-east-1", "aws"), ("cn-north-1", "aws-cn"), ("us-gov-west-1", "aws-us-gov")],
)
def test_aws_runtime_prefix_uses_region_partition(region: str, partition: str):
    aws: Final = DiscoverySource(
        name="prod", provider="aws_agentcore", identity_ref="qa", account="123456789012", region=region
    )
    assert aws.scope == f"aws_agentcore/123456789012/{region}"
    assert aws.quota == "aws_agentcore/123456789012"
    assert aws.runtime_prefix == f"arn:{partition}:bedrock-agentcore:{region}:123456789012:runtime/"


def test_provider_scopes_and_shared_quotas():
    assert VERTEX.scope == "vertex_ai/123/us-central1"
    assert VERTEX.quota == "vertex_ai/123"
    assert FOUNDRY.scope == "azure_foundry/finance/Core.Project_1"
    assert FOUNDRY.quota == "azure_foundry/finance/core.project_1"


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
        name="prod", provider="aws_agentcore", identity_ref="qa", account="123456789012", region="us-east-1"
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
