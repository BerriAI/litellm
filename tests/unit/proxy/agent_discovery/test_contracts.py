import pytest
from pydantic import ValidationError

from litellm.proxy.agent_discovery.contracts import Source, parse


def vertex(**overrides):
    return Source.model_validate(
        {
            "provider": "vertex_ai",
            "project": "demo-cloud",
            "region": "us-central1",
            **overrides,
        }
    )


@pytest.mark.parametrize(
    "bad",
    ["../a", "test/a", "a?x", "a%2Fa", "test@a", "a.b", "", "a\n", "á", "a" * 100],
)
@pytest.mark.parametrize("field", ["region", "project"])
def test_cloud_scope_cannot_redirect_a_request(field, bad):
    with pytest.raises(ValidationError):
        vertex(**{field: bad})


@pytest.mark.parametrize(
    "bad",
    [
        {"role_arn": "untrusted"},
        {"account": "x"},
        {"url": "https://example.com"},
        {"interval_seconds": 59},
        {"enabled": "true"},
        {"interval_seconds": True},
    ],
)
def test_source_rejects_ambiguous_or_unbounded_settings(bad):
    with pytest.raises(ValidationError):
        vertex(**bad)


@pytest.mark.parametrize(
    "bad",
    [
        {"unexpected": []},
        {"error": {}},
        {"reasoningEngines": ["bad"]},
        {"reasoningEngines": [{}]},
        {"reasoningEngines": [{"name": "x"}] * 101},
        {"reasoningEngines": [], "nextPageToken": "old"},
        {"reasoningEngines": [], "nextPageToken": "x" * 8193},
        {"reasoningEngines": [{"name": "x"}, {"name": "x"}]},
    ],
)
def test_malformed_listing_cannot_be_published_as_an_empty_catalog(bad):
    with pytest.raises(
        ValueError,
        match=r"invalid listing|missing agent identity|repeated continuation|validation error|duplicate agent id",
    ):
        parse(vertex(), "old", bad)


def test_foundry_requires_a_continuation_when_there_are_more_agents():
    source = Source(provider="azure_foundry", account="foundry", project="blue")
    with pytest.raises(ValueError, match="missing pagination data"):
        parse(source, None, {"data": [], "has_more": True})
    page = parse(
        source,
        None,
        {
            "data": [
                {
                    "id": "agent-123",
                    "name": "support",
                    "versions": {"latest": {"version": "7"}},
                }
            ],
            "has_more": True,
            "last_id": "nxt",
        },
    )
    assert page.cursor == "nxt"
    assert page.agents[0].model_dump() == {
        "external_id": "agent-123",
        "name": "support",
        "version": "7",
    }


def test_vertex_preserves_identity_when_display_name_changes():
    name = "projects/123/locations/us-central1/reasoningEngines/99"
    page = parse(
        vertex(),
        None,
        {
            "reasoningEngines": [{"name": name, "displayName": "Support", "secret": "omit"}],
            "nextPageToken": "",
        },
    )
    assert page.agents[0].model_dump() == {
        "external_id": name,
        "name": "Support",
        "version": None,
    }
    assert page.cursor is None


def test_agentcore_stores_runtime_id_not_invocation_url():
    source = Source(provider="aws_agentcore", region="us-east-1")
    runtime = {
        "agentRuntimeId": "id",
        "agentRuntimeName": "support",
        "agentRuntimeVersion": "4",
    }
    page = parse(source, None, {"agentRuntimes": [runtime], "nextToken": "nxt"})
    assert page.agents[0].model_dump() == {
        "external_id": "id",
        "name": "support",
        "version": "4",
    }
    assert page.cursor == "nxt"


@pytest.mark.parametrize("field", ["name", "displayName", "version", "nextPageToken"])
def test_non_storable_text_is_rejected_before_the_transaction(field):
    row = {"name": "id"}
    result = {"reasoningEngines": [row]}
    target = result if field == "nextPageToken" else row
    target[field] = "ab\x00cd"
    with pytest.raises(ValueError, match="string_pattern_mismatch"):
        parse(vertex(), None, result)


def test_agentcore_role_supports_a_long_path_and_an_independent_name():
    prefix = "arn:aws:iam::123456789012:role/"
    path = "team/" * 102
    name = "a" * 64
    role = prefix + path + name
    assert Source(provider="aws_agentcore", region="us-east-1", role_arn=role).role_arn == role
    for invalid in (prefix + path, prefix + name + "a", prefix + "x" * 511 + "/read"):
        with pytest.raises(ValidationError):
            Source(provider="aws_agentcore", region="us-east-1", role_arn=invalid)


@pytest.mark.parametrize("cursor", [None, "next"])
def test_empty_vertex_listing_may_omit_the_collection(cursor):
    result = parse(vertex(), None, {"nextPageToken": cursor} if cursor else {})
    assert result.agents == ()
    assert result.cursor == cursor


@pytest.mark.parametrize("invalid", [{}, {"ResponseMetadata": {"HTTPStatusCode": 200}}, {"agentRuntimes": None}])
def test_agentcore_requires_explicit_empty_listing(invalid):
    aws = Source(provider="aws_agentcore", region="us-west-2")
    assert parse(aws, None, {"agentRuntimes": []}).agents == ()
    with pytest.raises(ValueError, match="invalid listing"):
        parse(aws, None, invalid)


def test_foundry_requires_explicit_collection():
    with pytest.raises(ValueError, match="invalid listing"):
        parse(Source(provider="azure_foundry", account="example", project="support"), None, {})


@pytest.mark.parametrize("name", ["Finance_US.01", "A-", "A" * 64, "Prod.Project_2"])
def test_foundry_project_preserves_case_and_safe_path_punctuation(name):
    source = Source(provider="azure_foundry", account="example", project=name)
    assert source.project == name
    with pytest.raises(ValidationError):
        vertex(project=name)


@pytest.mark.parametrize("name", ["q", ".project", "a/b", "x" * 65, "a%2fb", "A?b", "aa\n"])
def test_foundry_project_rejects_invalid_path_segments(name):
    with pytest.raises(ValidationError):
        Source(provider="azure_foundry", account="example", project=name)
