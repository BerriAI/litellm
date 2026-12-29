from collections.abc import Mapping
from typing import Final

import pytest
from pydantic import ValidationError

from litellm.proxy.agent_discovery.contracts import (
    DiscoverySource,
    Failed,
    Page,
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
        {"credential_name": "  "},
        {"credential_name": "a\x00b"},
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


@pytest.mark.parametrize("account", ["12345678901", "1234567890123", "12345678901a"])
def test_aws_account_requires_twelve_digits(account: str):
    with pytest.raises(ValidationError, match="AWS account number"):
        DiscoverySource(
            name="Finance", provider="aws_agentcore", credential_name="qa", account=account, region="us-east-1"
        )


@pytest.mark.parametrize(
    ("region", "partition"),
    [("us-east-1", "aws"), ("cn-north-1", "aws-cn"), ("us-gov-west-1", "aws-us-gov")],
)
def test_aws_runtime_prefix_uses_region_partition(region: str, partition: str):
    aws: Final = DiscoverySource(
        name="prod", provider="aws_agentcore", credential_name="qa", account="123456789012", region=region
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
    "patch",
    [{"failure": "unknown"}, {"wait": -1}, {"wait": 86401}, {"wait": "60"}, {"wait": 1.5}, {"agents": []}],
)
def test_failed_is_a_closed_record_with_a_bounded_wait(patch: Mapping[str, object]):
    assert Failed(failure="denied").wait == 60
    assert Failed.model_validate({"failure": "throttled", "wait": 86400}).wait == 86400
    with pytest.raises(ValidationError):
        Failed.model_validate({"failure": "denied", **patch})
