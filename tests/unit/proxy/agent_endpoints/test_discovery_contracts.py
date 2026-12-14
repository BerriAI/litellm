import pytest
from pydantic import ValidationError

from litellm.proxy.agent_discovery.contracts import Source, parse


def vertex(**overrides: object) -> Source:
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
def test_cloud_scope_cannot_redirect_a_request(field: str, bad: str) -> None:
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
def test_source_rejects_ambiguous_or_unbounded_settings(bad: dict[str, object]) -> None:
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
def test_malformed_listing_cannot_be_published_as_an_empty_catalog(bad: dict[str, object]) -> None:
    with pytest.raises(
        ValueError,
        match=r"invalid listing|missing agent identity|repeated continuation|validation error|duplicate agent id",
    ):
        parse(vertex(), "old", bad)


def test_foundry_requires_a_continuation_when_there_are_more_agents() -> None:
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


def test_vertex_preserves_identity_when_display_name_changes() -> None:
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


def test_agentcore_stores_runtime_id_not_invocation_url() -> None:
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
def test_non_storable_text_is_rejected_before_the_transaction(field: str) -> None:
    row = {"name": "id"}
    result = {"reasoningEngines": [row]}
    target = result if field == "nextPageToken" else row
    target[field] = "ab\x00cd"
    with pytest.raises(ValueError, match="string_pattern_mismatch"):
        parse(vertex(), None, result)


def test_agentcore_role_supports_a_long_path_and_an_independent_name() -> None:
    prefix = "arn:aws:iam::123456789012:role/"
    path = "team/" * 102
    name = "a" * 64
    role = prefix + path + name
    assert Source(provider="aws_agentcore", region="us-east-1", role_arn=role).role_arn == role
    for invalid in (prefix + path, prefix + name + "a", prefix + "x" * 511 + "/read"):
        with pytest.raises(ValidationError):
            Source(provider="aws_agentcore", region="us-east-1", role_arn=invalid)


@pytest.mark.parametrize("cursor", [None, "next"])
def test_empty_vertex_listing_may_omit_the_collection(cursor: str | None) -> None:
    result = parse(vertex(), None, {"nextPageToken": cursor} if cursor else {})
    assert result.agents == ()
    assert result.cursor == cursor


@pytest.mark.parametrize("invalid", [{}, {"ResponseMetadata": {"HTTPStatusCode": 200}}, {"agentRuntimes": None}])
def test_agentcore_requires_explicit_empty_listing(invalid: dict[str, object]) -> None:
    aws = Source(provider="aws_agentcore", region="us-west-2")
    assert parse(aws, None, {"agentRuntimes": []}).agents == ()
    with pytest.raises(ValueError, match="invalid listing"):
        parse(aws, None, invalid)


def test_foundry_requires_explicit_collection() -> None:
    with pytest.raises(ValueError, match="invalid listing"):
        parse(Source(provider="azure_foundry", account="example", project="support"), None, {})


@pytest.mark.parametrize("name", ["Finance_US.01", "A-", "A" * 64, "Prod.Project_2"])
def test_foundry_project_preserves_case_and_safe_path_punctuation(name: str) -> None:
    source = Source(provider="azure_foundry", account="example", project=name)
    assert source.project == name
    with pytest.raises(ValidationError):
        vertex(project=name)


@pytest.mark.parametrize("name", ["q", ".project", "a/b", "x" * 65, "a%2fb", "A?b", "aa\n"])
def test_foundry_project_rejects_invalid_path_segments(name: str) -> None:
    with pytest.raises(ValidationError):
        Source(provider="azure_foundry", account="example", project=name)


@pytest.mark.parametrize("bad", [" ", "\t", " \n", " ", " id "])
def test_blank_or_padded_provider_fields_cannot_reach_storage(bad: str) -> None:
    azure = Source(provider="azure_foundry", account="example", project="support")
    with pytest.raises(ValidationError):
        parse(azure, None, {"data": [{"id": bad}], "has_more": False})
    with pytest.raises(ValidationError):
        parse(vertex(), None, {"reasoningEngines": [{"name": bad}]})


@pytest.mark.parametrize("value", [False, 0, [], {}])
def test_malformed_optional_name_is_not_a_missing_name(value: object) -> None:
    with pytest.raises(ValidationError):
        parse(vertex(), None, {"reasoningEngines": [{"name": "id", "displayName": value}]})


@pytest.mark.parametrize("partition,region", [("aws-cn", "cn-north-1"), ("aws-us-gov", "us-gov-west-1")])
def test_partition_matches_the_region(partition: str, region: str) -> None:
    role = f"arn:{partition}:iam::123456789012:role/Inventory"
    assert Source(provider="aws_agentcore", region=region, role_arn=role).role_arn == role
    with pytest.raises(ValidationError):
        Source(provider="aws_agentcore", region="us-east-1", role_arn=role)


def test_account_is_case_insensitive_but_project_spelling_is_preserved() -> None:
    source = Source(provider="azure_foundry", account="Shared-AI", project="Prod.A")
    assert source.account == "shared-ai"
    assert source.project == "Prod.A"


@pytest.mark.parametrize("provider", ["azure_foundry", "vertex_ai"])
def test_provider_error_on_an_individual_row_is_not_inventory(provider: str) -> None:
    if provider == "azure_foundry":
        source = Source(provider="azure_foundry", account="example", project="support")
        listing = {"data": [{"id": "a", "error": {"code": "unavailable"}}], "has_more": False}
    else:
        source = vertex()
        listing = {"reasoningEngines": [{"name": "a", "error": {}}]}
    with pytest.raises(ValueError, match="provider error"):
        parse(source, None, listing)


@pytest.mark.parametrize(
    "name",
    [
        "not-a-resource",
        "projects/111/locations/us-east1/reasoningEngines/12",
        "projects/wrong/locations/us-central1/reasoningEngines/12",
        "projects/111/locations/us-central1/reasoningEngines/bad",
    ],
)
def test_vertex_rejects_invalid_resource_scope(name: str) -> None:
    with pytest.raises(ValueError, match="Vertex"):
        parse(vertex(), None, {"reasoningEngines": [{"name": name}]})


def test_numeric_vertex_project_must_match() -> None:
    name = "projects/111/locations/us-central1/reasoningEngines/12"
    listing = {"reasoningEngines": [{"name": name}]}
    assert parse(vertex(project="111"), None, listing).agents[0].external_id == name
    with pytest.raises(ValueError, match="project"):
        parse(vertex(project="222"), None, listing)


def test_vertex_rejects_mixed_project_numbers() -> None:
    rows = [{"name": f"projects/{project}/locations/us-central1/reasoningEngines/12"} for project in [111, 222]]
    with pytest.raises(ValueError, match="project"):
        parse(vertex(), None, {"reasoningEngines": rows})
