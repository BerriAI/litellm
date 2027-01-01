import pytest

from litellm.exceptions import MidStreamFallbackError, RateLimitError, Timeout
from litellm.router_rust.invoke.walk import WalkMetadata


def _no_base_model(_model_id: str) -> str | None:
    return None


@pytest.mark.parametrize("field", ["metadata", "litellm_metadata"])
def test_hop_kwargs_keep_the_requests_key_labels_under_the_walk_stamps(field: str) -> None:
    """The fallback loggers (prometheus' fallback counters) read the caller's key and team off
    the hop's metadata, so a hop keeps the request's bucket and lays its own stamps over it."""
    request = {
        "model": "primary",
        field: {
            "user_api_key_hash": "hashed-key",
            "user_api_key_alias": "key-alias",
            "user_api_key_team_id": "team-id",
            "user_api_key_team_alias": "team-alias",
            "attempted_fallbacks": "stale",
        },
    }
    walk = WalkMetadata(request, field, _no_base_model)
    walk.hop({"parent": 0, "scope": 1, "from": "primary", "to": "fallback", "depth": 1, "max_fallbacks": 5})

    kwargs = walk.hop_kwargs({"scope": 1, "to": "fallback"})

    assert kwargs["model"] == "fallback"
    metadata = kwargs[field]
    assert isinstance(metadata, dict)
    assert metadata["user_api_key_hash"] == "hashed-key"
    assert metadata["user_api_key_alias"] == "key-alias"
    assert metadata["user_api_key_team_id"] == "team-id"
    assert metadata["user_api_key_team_alias"] == "team-alias"
    assert metadata["model_group"] == "fallback"
    assert metadata["original_model_group"] == "primary"
    assert metadata["attempted_fallbacks"] == 1
    assert request[field]["attempted_fallbacks"] == "stale"
    assert "model_group" not in request[field]


def test_hop_kwargs_without_request_metadata_hold_the_walk_stamps() -> None:
    walk = WalkMetadata({"model": "primary"}, "metadata", _no_base_model)
    walk.hop({"parent": 0, "scope": 1, "from": "primary", "to": "fallback", "depth": 1, "max_fallbacks": 5})

    metadata = walk.hop_kwargs({"scope": 1, "to": "fallback"})["metadata"]

    assert metadata == {"original_model_group": "primary", "model_group": "fallback", "attempted_fallbacks": 1}


def _stream_envelope(original: Exception | None) -> MidStreamFallbackError:
    return MidStreamFallbackError("the stream failed", "primary", "anthropic", original_exception=original)


@pytest.mark.parametrize(
    ("error", "expected_type"),
    [
        (_stream_envelope(RateLimitError("rate limited", "anthropic", "primary")), "RateLimitError"),
        (_stream_envelope(Timeout("timed out", "primary", "anthropic")), "Timeout"),
        (_stream_envelope(None), "MidStreamFallbackError"),
        (RateLimitError("rate limited", "anthropic", "primary"), "RateLimitError"),
    ],
)
def test_previous_models_names_the_provider_error_behind_a_stream_fallback(error: Exception, expected_type: str) -> None:
    walk = WalkMetadata({"model": "primary"}, "litellm_metadata", _no_base_model)
    walk.log_retry({"scope": 0, "model": "primary"}, error)
    walk.hop({"parent": 0, "scope": 1, "from": "primary", "to": "backup", "depth": 1})

    metadata = walk.hop_kwargs({"scope": 1, "to": "backup"})["litellm_metadata"]

    assert isinstance(metadata, dict)
    (record,) = metadata["previous_models"]
    assert record["model_group"] == "primary"
    assert record["exception_type"] == expected_type
    assert record["exception_string"] == str(error)


def test_attempted_fallbacks_counts_every_hop_across_sibling_fallback_chain() -> None:
    """Regression test for #58485: all siblings in primary -> [hop-a, hop-b, hop-c] share
    depth=1, so attempted_fallbacks must count each fallback hop rather than copying depth."""
    walk = WalkMetadata({"model": "primary"}, "metadata", _no_base_model)
    for scope, target in enumerate(("hop-a", "hop-b", "hop-c"), start=1):
        walk.hop({"parent": 0, "scope": scope, "from": "primary", "to": target, "depth": 1, "max_fallbacks": 5})

    assert walk.attempted_fallbacks == 3
    kwargs = walk.hop_kwargs({"scope": 3, "to": "hop-c"})
    assert kwargs["fallback_depth"] == 1
    assert isinstance(kwargs["metadata"], dict)
    assert kwargs["metadata"]["attempted_fallbacks"] == 3
    assert kwargs["metadata"]["model_group"] == "hop-c"
    assert kwargs["metadata"]["original_model_group"] == "primary"


def test_attempted_fallbacks_accumulates_from_reentrant_hop_metadata() -> None:
    from litellm.router_utils.fallback_event_handlers import AttemptedFallbackTargets

    request = {
        "model": "hop-b",
        "attempted_targets": AttemptedFallbackTargets(),
        "metadata": {"attempted_fallbacks": 2, "original_model_group": "primary"},
    }
    walk = WalkMetadata(request, "metadata", _no_base_model)
    walk.hop({"parent": 0, "scope": 1, "from": "hop-b", "to": "hop-c", "depth": 1, "max_fallbacks": 5})

    assert walk.attempted_fallbacks == 3
    metadata = walk.hop_kwargs({"scope": 1, "to": "hop-c"})["metadata"]
    assert isinstance(metadata, dict)
    assert metadata["attempted_fallbacks"] == 3
    assert metadata["original_model_group"] == "primary"
