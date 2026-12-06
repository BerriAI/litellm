from litellm.proxy.common_utils.models_metadata import (
    warnings_for,
    warnings_for_describedby,
)


def test_a_clean_facts_document_has_no_warnings():
    document = {"layer": "model", "scope": {"provider": "openai", "model": "gpt"}, "limit": {"context": 128000}}
    assert warnings_for(document) == []


def test_outside_the_grammar_is_a_warning_not_an_error():
    document = {"bogus": 1, "rate_limits": {"concurrency": {"scope": "galaxy", "requests": "many"}}}
    paths = [warning["path"] for warning in warnings_for(document)]
    assert paths == ["bogus", "rate_limits.concurrency.scope", "rate_limits.concurrency.requests"]


def test_extension_members_are_always_accepted():
    assert warnings_for({"x-vendor": {"anything": True}}) == []


def test_describedby_checks_only_the_extension():
    extension = [{"mediaType": "application/json", "digest": "sha256:abc", "size": 3, "bogus": 2}]
    warnings = warnings_for_describedby(extension)
    assert [warning["path"] for warning in warnings] == ["describedby.bogus"]


def test_null_is_only_allowed_where_the_schema_says():
    assert warnings_for({"limit": None}) == []
    assert [warning["path"] for warning in warnings_for({"scope": None})] == ["scope"]
    assert [warning["path"] for warning in warnings_for({"layer": None})] == ["layer"]
