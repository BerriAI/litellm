#### What this tests ####
# This tests litellm router


import logging
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final, Literal

import pytest

import litellm
from litellm._logging import verbose_logger
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.router_strategy.tag_based_routing import get_deployments_for_tag
from litellm.types.router import RouterErrors, RouterRateLimitError


async def _routed_model_ids(
    router: litellm.Router, tags: list[str], remaining: frozenset[str], attempts: int = 100
) -> frozenset[str]:
    if not remaining or attempts == 0:
        return frozenset()
    response: Final = await router.acompletion(
        model="gpt-4", messages=[{"role": "user", "content": "hi"}], metadata={"tags": tags}, mock_response="hi"
    )
    seen: Final = frozenset({response._hidden_params["model_id"]})
    return seen | await _routed_model_ids(router, tags, remaining - seen, attempts - 1)


@pytest.mark.asyncio()
async def test_router_free_paid_tier():
    """
    Pass list of orgs in 1 model definition,
    expect a unique deployment for each to be created
    """
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["free"],
                },
                "model_info": {"id": "very-cheap-model"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["paid"],
                },
                "model_info": {"id": "very-expensive-model"},
            },
        ],
        enable_tag_filtering=True,
    )

    for _ in range(5):
        # this should pick model with id == very-cheap-model
        response = await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "Tell me a joke."}],
            metadata={"tags": ["free"]},
            mock_response="Tell me a joke.",
        )

        response_extra_info = response._hidden_params

        assert response_extra_info["model_id"] == "very-cheap-model"

    for _ in range(5):
        # this should pick model with id == very-cheap-model
        response = await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "Tell me a joke."}],
            metadata={"tags": ["paid"]},
            mock_response="Tell me a joke.",
        )

        response_extra_info = response._hidden_params

        assert response_extra_info["model_id"] == "very-expensive-model"


@pytest.mark.asyncio()
async def test_router_free_paid_tier_embeddings():
    """
    Pass list of orgs in 1 model definition,
    expect a unique deployment for each to be created
    """
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["free"],
                    "mock_response": ["1", "2", "3"],
                },
                "model_info": {"id": "very-cheap-model"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["paid"],
                    "mock_response": ["1", "2", "3"],
                },
                "model_info": {"id": "very-expensive-model"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["default"],
                    "mock_response": ["1", "2", "3"],
                },
                "model_info": {"id": "default-model"},
            },
        ],
        enable_tag_filtering=True,
    )

    for _ in range(5):
        # this should pick model with id == very-cheap-model
        response = await router.aembedding(
            model="gpt-4",
            input="Tell me a joke.",
            metadata={"tags": ["free"]},
            mock_response=[1, 2, 3],
        )

        response_extra_info = response._hidden_params

        assert response_extra_info["model_id"] == "very-cheap-model"

    for _ in range(5):
        # this should pick model with id == very-expensive-model
        response = await router.aembedding(
            model="gpt-4",
            input="Tell me a joke.",
            metadata={"tags": ["paid"]},
            mock_response=[1, 2, 3],
        )

        response_extra_info = response._hidden_params

        assert response_extra_info["model_id"] == "very-expensive-model"


@pytest.mark.asyncio()
async def test_default_tagged_deployments():
    """
    - only use default deployment for untagged requests
    - if a request has tag "default", use default deployment
    """

    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["default"],
                },
                "model_info": {"id": "default-model"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                },
                "model_info": {"id": "default-model-2"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["teamA"],
                },
                "model_info": {"id": "very-expensive-model"},
            },
        ],
        enable_tag_filtering=True,
    )

    for _ in range(5):
        # Untagged request, this should pick model with id == "default-model"
        response = await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "Tell me a joke."}],
            mock_response="Tell me a joke.",
        )

        response_extra_info = response._hidden_params

        assert response_extra_info["model_id"] == "default-model"

    for _ in range(5):
        # requests tagged with "default", this should pick model with id == "default-model"
        response = await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "Tell me a joke."}],
            metadata={"tags": ["default"]},
            mock_response="Tell me a joke.",
        )

        response_extra_info = response._hidden_params

        assert response_extra_info["model_id"] == "default-model"

    for _ in range(5):
        # requests with invalid tags, this should pick model with id == "default-model"
        response = await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "Tell me a joke."}],
            metadata={"tags": ["invalid-tag"]},
            mock_response="Tell me a joke.",
        )

        response_extra_info = response._hidden_params

        assert response_extra_info["model_id"] == "default-model"


@pytest.mark.asyncio()
async def test_error_from_tag_routing():
    """
    Tests the correct error raised when no deployments found for tag
    """
    verbose_logger.setLevel(logging.DEBUG)
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                },
                "model_info": {"id": "default-model"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                },
                "model_info": {"id": "default-model-2"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["teamA"],
                },
                "model_info": {"id": "very-expensive-model"},
            },
        ],
        enable_tag_filtering=True,
    )

    from litellm.types.router import RouterErrors

    with pytest.raises(Exception, match=RouterErrors.no_deployments_with_tag_routing.value):
        await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "Tell me a joke."}],
            metadata={"tags": ["paid"]},
            mock_response="Tell me a joke.",
        )


def _sync_tag_router(default_tag: str) -> litellm.Router:
    return litellm.Router(
        model_list=[
            {
                "model_name": model_name,
                "litellm_params": {"model": model, "mock_response": mock_response, "tags": [tag]},
                "model_info": {"id": f"{model_name}-{tag}"},
            }
            for model_name, model, mock_response, tag in (
                ("chat", "gpt-4o", "hi", default_tag),
                ("chat", "gpt-4o", "hi", "paid"),
                ("embed", "text-embedding-3-small", [0.1], default_tag),
                ("embed", "text-embedding-3-small", [0.1], "paid"),
            )
        ],
        enable_tag_filtering=True,
    )


def _sync_routed_id(router: litellm.Router, call: str, metadata: dict[str, list[str]]) -> str:
    match call:
        case "completion":
            return router.completion("chat", [{"role": "user", "content": "hi"}], metadata=metadata)._hidden_params[
                "model_id"
            ]
        case "completion_stream":
            stream: Final = router.completion(
                "chat", [{"role": "user", "content": "hi"}], metadata=metadata, stream=True
            )
            return next(iter(stream))._hidden_params["model_id"]
        case "text_completion":
            return router.text_completion("chat", "hi", metadata=metadata)._hidden_params["model_id"]
        case _:
            return router.embedding("embed", ["hi"], metadata=metadata)._hidden_params["model_id"]


SYNC_CALLS: Final = ("completion", "completion_stream", "text_completion", "embedding")


@pytest.mark.parametrize("call", SYNC_CALLS)
@pytest.mark.parametrize(
    ("metadata", "expected_tag"),
    [({"tags": ["paid"]}, "paid"), ({}, "default")],
)
def test_sync_calls_route_by_tag(call: str, metadata: dict[str, list[str]], expected_tag: str) -> None:
    router: Final = _sync_tag_router(default_tag="default")
    group: Final = "embed" if call == "embedding" else "chat"

    routed: Final = frozenset(_sync_routed_id(router, call, metadata) for _ in range(20))

    assert routed == {f"{group}-{expected_tag}"}


@pytest.mark.parametrize("call", SYNC_CALLS)
def test_sync_calls_refuse_a_tag_no_deployment_serves(call: str) -> None:
    router: Final = _sync_tag_router(default_tag="free")

    with pytest.raises(ValueError, match=RouterErrors.no_deployments_with_tag_routing.value):
        _sync_routed_id(router, call, {"tags": ["nope"]})


@pytest.mark.asyncio
async def test_sync_completion_routes_by_tag_inside_a_running_event_loop() -> None:
    router: Final = _sync_tag_router(default_tag="default")

    routed: Final = frozenset(_sync_routed_id(router, "completion", {"tags": ["paid"]}) for _ in range(20))

    assert routed == {"chat-paid"}


def _tagged_deployment(
    model_name: str,
    model: str,
    tag: str,
    *,
    model_info: Mapping[str, object] = MappingProxyType({}),
    **litellm_params: object,
) -> dict[str, object]:
    return {
        "model_name": model_name,
        "litellm_params": {"model": model, "tags": [tag], **litellm_params},
        "model_info": {"id": f"{model_name}-{tag}", **model_info},
    }


def test_sync_embedding_refuses_a_batch_only_out_of_tag_cooled_deployments_could_take() -> None:
    router: Final = litellm.Router(
        model_list=[
            _tagged_deployment(
                "embed",
                "text-embedding-3-small",
                "paid",
                mock_response=[0.1],
                model_info={"max_embedding_batch_size": 1},
            ),
            _tagged_deployment("embed", "text-embedding-3-small", "free", mock_response=[0.1]),
        ],
        enable_tag_filtering=True,
    )
    _cool_down(router, "embed-free")

    with pytest.raises(litellm.BadRequestError, match="max_embedding_batch_size=1"):
        router.embedding("embed", ["a", "b"], metadata={"tags": ["paid"]})


def test_sync_completion_over_every_tag_deployment_tpm_refuses_though_an_out_of_tag_one_fits() -> None:
    router: Final = litellm.Router(
        model_list=[
            _tagged_deployment("chat", "gpt-4o", "paid", mock_response="hi", tpm=5),
            _tagged_deployment("chat", "gpt-4o", "free", mock_response="hi", tpm=1_000_000),
        ],
        enable_tag_filtering=True,
        routing_strategy="usage-based-routing-v2",
    )

    with pytest.raises(litellm.RequestOverDeploymentTpmError, match="over the largest tpm limit of 5"):
        router.completion("chat", [{"role": "user", "content": "hello there " * 50}], metadata={"tags": ["paid"]})


def test_tag_routing_with_list_of_tags():
    """
    Test that the router can handle a list of tags with match_any behavior
    """
    from litellm.router_strategy.tag_based_routing import is_valid_deployment_tag

    assert is_valid_deployment_tag(["teamA", "teamB"], ["teamA"])
    assert is_valid_deployment_tag(["teamA", "teamB"], ["teamA", "teamB"])
    assert is_valid_deployment_tag(["teamA", "teamB"], ["teamA", "teamC"])
    assert is_valid_deployment_tag(["teamA"], ["teamA", "teamB"])
    assert not is_valid_deployment_tag(["teamA", "teamB"], ["teamC"])
    assert not is_valid_deployment_tag(["teamA", "teamB"], [])
    assert not is_valid_deployment_tag(["default"], ["teamA"])


def test_tag_routing_with_list_of_tags_match_all():
    """
    Test that the router can handle a list of tags with match_all behavior
    """
    from litellm.router_strategy.tag_based_routing import is_valid_deployment_tag

    assert is_valid_deployment_tag(["teamA", "teamB"], ["teamA"], match_any=False)
    assert is_valid_deployment_tag(["teamA", "teamB"], ["teamA", "teamB"], match_any=False)
    assert not is_valid_deployment_tag(["teamA", "teamB", "teamC"], ["teamA", "teamD"], match_any=False)
    assert not is_valid_deployment_tag(["teamA"], ["teamA", "teamB"], match_any=False)
    assert not is_valid_deployment_tag(["teamA", "teamB"], ["teamA", "teamC"], match_any=False)
    assert not is_valid_deployment_tag(["teamA", "teamB"], [], match_any=False)
    assert not is_valid_deployment_tag(["default"], ["teamA"], match_any=False)


def test_strict_tag_routing_without_request_tags_blocks_header_regex_fallback():
    """
    When tag_filtering_match_any=False, deployments with plain tags must require
    those request tags before header regex can match. A spoofed User-Agent must
    not route to a tagged deployment when the request has no tags.
    """
    from litellm.router_strategy.tag_based_routing import _match_deployment

    deployment = {
        "model_name": "restricted-model",
        "litellm_params": {
            "model": "gpt-4o",
            "tags": ["internal"],
            "tag_regex": ["^User-Agent: internal-tool"],
        },
    }

    assert (
        _match_deployment(
            deployment=deployment,
            request_tags=None,
            header_strings=["User-Agent: internal-tool"],
            match_any=False,
        )
        is None
    )


@pytest.mark.asyncio()
async def test_router_free_paid_tier_with_responses_api():
    """
    Pass list of orgs in 1 model definition,
    expect a unique deployment for each to be created
    """
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["free"],
                },
                "model_info": {"id": "very-cheap-model"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["paid"],
                },
                "model_info": {"id": "very-expensive-model"},
            },
        ],
        enable_tag_filtering=True,
    )

    for _ in range(5):
        # this should pick model with id == very-cheap-model
        response = await router.aresponses(
            model="gpt-4",
            input="Tell me a joke.",
            litellm_metadata={"tags": ["free"]},
            mock_response="Tell me a joke.",
        )

        response_extra_info = response._hidden_params

        assert response_extra_info["model_id"] == "very-cheap-model"

    for _ in range(5):
        # this should pick model with id == very-cheap-model
        response = await router.aresponses(
            model="gpt-4",
            input="Tell me a joke.",
            litellm_metadata={"tags": ["paid"]},
            mock_response="Tell me a joke.",
        )

        response_extra_info = response._hidden_params

        assert response_extra_info["model_id"] == "very-expensive-model"


def test_get_tags_from_request_kwargs_none():
    from litellm.router_strategy.tag_based_routing import get_tags_from_request_kwargs

    # None request kwargs should safely return empty list
    assert get_tags_from_request_kwargs(None) == []


def test_get_tags_from_request_kwargs_various_inputs():
    from litellm.router_strategy.tag_based_routing import get_tags_from_request_kwargs

    # Direct "metadata" path
    assert get_tags_from_request_kwargs({"metadata": {"tags": ["free"]}}) == ["free"]
    assert get_tags_from_request_kwargs({"metadata": {"tags": []}}) == []
    assert get_tags_from_request_kwargs({"metadata": {"tags": None}}) == []
    assert get_tags_from_request_kwargs({"metadata": {}}) == []
    assert get_tags_from_request_kwargs({"metadata": None}) == []

    # Indirect via "litellm_params" - metadata inside
    assert get_tags_from_request_kwargs({"litellm_params": {"metadata": {"tags": ["paid"]}}}) == ["paid"]
    assert get_tags_from_request_kwargs({"litellm_params": {"metadata": None}}) == []
    assert get_tags_from_request_kwargs({"litellm_params": {}}) == []

    # Alternate metadata variable name: "litellm_metadata"
    assert get_tags_from_request_kwargs(
        {"litellm_metadata": {"tags": ["alt"]}},
        metadata_variable_name="litellm_metadata",
    ) == ["alt"]
    assert get_tags_from_request_kwargs(
        {"litellm_params": {"litellm_metadata": {"tags": ["nested-alt"]}}},
        metadata_variable_name="litellm_metadata",
    ) == ["nested-alt"]

    # No relevant keys present
    assert get_tags_from_request_kwargs({"foo": "bar"}) == []


@pytest.mark.parametrize(
    "request_kwargs",
    [
        {"metadata": "not-a-dict"},
        {"litellm_metadata": "not-a-dict"},
        {"litellm_metadata": ["not", "a", "dict"]},
        {"litellm_params": "not-a-dict"},
        {"litellm_params": {"metadata": "not-a-dict"}},
        {"metadata": {"tags": "free"}},
        {"metadata": {"tags": {"free": "paid"}}},
    ],
)
def test_get_tags_from_request_kwargs_reads_no_tags_from_a_non_dict_shape(request_kwargs):
    """Metadata and `tags` are request-controlled, so a client can send either as a
    string, a list or null. Every shape that cannot hold string tags reads as untagged
    instead of raising, because callers run on the hot request path."""
    from litellm.router_strategy.tag_based_routing import get_tags_from_request_kwargs

    assert get_tags_from_request_kwargs(request_kwargs) == []


@pytest.mark.parametrize(
    "modern_metadata, expected",
    [
        ({"user_api_key_user_id": "auth-user"}, ["region-b"]),
        ({}, ["region-b"]),
        ({"tags": ["region-a"]}, ["region-a"]),
        ({"tags": []}, []),
        ({"tags": None}, []),
        ({"tags": "region-a"}, []),
        ({"inherited_tags": [], "user_agent": "client"}, []),
        (None, []),
        ([], []),
    ],
)
def test_auth_metadata_does_not_hide_legacy_tags(modern_metadata: object, expected: list[str]) -> None:
    from litellm.router_strategy.tag_based_routing import get_tags_from_request_kwargs

    request_kwargs: Final = {
        "metadata": {"tags": ["region-b"], "inherited_tags": []},
        "litellm_metadata": modern_metadata,
    }

    assert get_tags_from_request_kwargs(request_kwargs) == expected
    assert get_tags_from_request_kwargs(request_kwargs, metadata_variable_name="metadata") == ["region-b"]
    assert get_tags_from_request_kwargs(request_kwargs, metadata_variable_name="litellm_metadata") == (
        expected if isinstance(modern_metadata, dict) and "tags" in modern_metadata else []
    )


def test_auth_metadata_does_not_turn_baggage_tags_into_routing_tags() -> None:
    from litellm.router_strategy.tag_based_routing import get_routing_tags_from_request_kwargs

    metadata: Final = _baggage_mapped_metadata(["region-b"], [])
    request_kwargs: Final = {"metadata": metadata, "litellm_metadata": {"user_api_key_user_id": "auth-user"}}

    assert tuple(get_routing_tags_from_request_kwargs(request_kwargs)) == ("region-b",)


@pytest.mark.asyncio
@pytest.mark.parametrize("tags", [["region-b"], ["&region-b"], ["!region-a"]])
@pytest.mark.parametrize("inherited", [False, True])
async def test_tag_filter_uses_policy_metadata_after_guardrail_enrichment(tags: list[str], inherited: bool) -> None:
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "chat",
                "litellm_params": {"model": "openai/gpt-4o-mini", "tags": ["default", "region-a"], "order": 1},
                "model_info": {"id": "deployment-a"},
            },
            {
                "model_name": "chat",
                "litellm_params": {"model": "openai/gpt-4o-mini", "tags": ["default", "region-b"], "order": 2},
                "model_info": {"id": "deployment-b"},
            },
        ],
        enable_tag_filtering=True,
    )
    deployment: Final = await router.async_get_available_deployment(
        model="chat",
        request_kwargs={
            "metadata": {"tags": tags, "inherited_tags": tags if inherited else []},
            "litellm_metadata": {"user_api_key_user_id": "auth-user"},
        },
        messages=[{"role": "user", "content": "hello"}],
    )

    assert deployment["model_info"]["id"] == "deployment-b"


def test_get_tags_from_request_kwargs_keeps_only_string_tags():
    from litellm.router_strategy.tag_based_routing import get_tags_from_request_kwargs

    assert get_tags_from_request_kwargs({"metadata": {"tags": ["free", 7, None, "paid"]}}) == ["free", "paid"]


# --- _split_tags unit tests ---


def test_split_tags_positive_only():
    from litellm.router_strategy.tag_based_routing import _split_tags

    required, positive, excluded = _split_tags(["paid", "teamA"])
    assert required == ()
    assert positive == ["paid", "teamA"]
    assert excluded == ()


def test_split_tags_negation_only():
    from litellm.router_strategy.tag_based_routing import _split_tags

    required, positive, excluded = _split_tags(["!provider:anthropic"])
    assert required == ()
    assert positive == []
    assert excluded == ("provider:anthropic",)


def test_split_tags_required_only():
    from litellm.router_strategy.tag_based_routing import _split_tags

    required, positive, excluded = _split_tags(["&reasoning_type:high", "&provider:anthropic"])
    assert required == ("reasoning_type:high", "provider:anthropic")
    assert positive == []
    assert excluded == ()


def test_split_tags_mixed():
    from litellm.router_strategy.tag_based_routing import _split_tags

    required, positive, excluded = _split_tags(
        ["paid", "!provider:anthropic", "!inference:cerebras", "&reasoning_type:high"]
    )
    assert required == ("reasoning_type:high",)
    assert positive == ["paid"]
    assert len(excluded) == 2


def test_split_tags_bare_bang_and_amp_skipped():
    from litellm.router_strategy.tag_based_routing import _split_tags

    # A bare "!" or "&" with nothing after it is not a valid tag; skip it
    required, positive, excluded = _split_tags(["paid", "!", "&"])
    assert required == ()
    assert positive == ["paid"]
    assert excluded == ()


def test_split_tags_empty():
    from litellm.router_strategy.tag_based_routing import _split_tags

    required, positive, excluded = _split_tags([])
    assert required == ()
    assert positive == []
    assert excluded == ()


# --- get_deployments_for_tag negation integration tests ---


@pytest.mark.asyncio()
async def test_negation_excludes_matching_deployments():
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["provider:anthropic", "model:claude-sonnet-4-6"],
                },
                "model_info": {"id": "anthropic-model"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["provider:openai", "model:gpt-4o"],
                },
                "model_info": {"id": "openai-model"},
            },
        ],
        enable_tag_filtering=True,
    )

    for _ in range(5):
        response = await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["!provider:anthropic"]},
            mock_response="hi",
        )
        assert response._hidden_params["model_id"] == "openai-model"


@pytest.mark.asyncio()
async def test_negation_multiple_tags_exclude_multiple_providers():
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["provider:anthropic"],
                },
                "model_info": {"id": "anthropic-model"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["provider:openai"],
                },
                "model_info": {"id": "openai-model"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["provider:vertex"],
                },
                "model_info": {"id": "vertex-model"},
            },
        ],
        enable_tag_filtering=True,
    )

    for _ in range(5):
        response = await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["!provider:anthropic", "!provider:openai"]},
            mock_response="hi",
        )
        assert response._hidden_params["model_id"] == "vertex-model"


@pytest.mark.asyncio()
async def test_negation_with_positive_tag():
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["paid", "provider:anthropic"],
                },
                "model_info": {"id": "anthropic-paid"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["paid", "provider:openai"],
                },
                "model_info": {"id": "openai-paid"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["free", "provider:openai"],
                },
                "model_info": {"id": "openai-free"},
            },
        ],
        enable_tag_filtering=True,
    )

    for _ in range(5):
        response = await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["paid", "!provider:anthropic"]},
            mock_response="hi",
        )
        assert response._hidden_params["model_id"] == "openai-paid"


@pytest.mark.asyncio()
async def test_negation_all_excluded_raises():
    router = litellm.Router(
        num_retries=0,
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["provider:anthropic"],
                },
                "model_info": {"id": "anthropic-model"},
            },
        ],
        enable_tag_filtering=True,
    )

    with pytest.raises(Exception, match="Not allowed to access model due to tags configuration\\.") as exc_info:
        await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["!provider:anthropic"]},
            mock_response="hi",
        )

    from litellm.types.router import RouterErrors

    assert RouterErrors.no_deployments_with_tag_routing.value in str(exc_info.value)


@pytest.mark.asyncio()
async def test_negation_ban_only_cannot_escape_default_pool():
    # A ban-only request must not route to tagged deployments outside the default pool.
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["default"],
                },
                "model_info": {"id": "default-model"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["paid"],
                },
                "model_info": {"id": "paid-model"},
            },
        ],
        enable_tag_filtering=True,
    )

    # Sending only "!default" must NOT route to the paid deployment.
    # The base pool for ban-only is the default pool; banning the only
    # default deployment should raise rather than falling through to paid.
    with pytest.raises(Exception, match="Not allowed to access model due to tags configuration\\.") as exc_info:
        await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["!default"]},
            mock_response="hi",
        )

    from litellm.types.router import RouterErrors

    assert RouterErrors.no_deployments_with_tag_routing.value in str(exc_info.value)


@pytest.mark.asyncio()
async def test_negation_ban_only_respects_default_pool():
    # A ban-only request stays within the default pool; non-default deployments
    # remain unreachable even when the negation tag is unrelated to the default.
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["default"],
                },
                "model_info": {"id": "default-model"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["paid"],
                },
                "model_info": {"id": "paid-model"},
            },
        ],
        enable_tag_filtering=True,
    )

    # "!paid" bans the paid deployment, but the base pool for ban-only is
    # already restricted to defaults; default-model must still be returned.
    for _ in range(5):
        response = await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["!paid"]},
            mock_response="hi",
        )
        assert response._hidden_params["model_id"] == "default-model"


@pytest.mark.asyncio()
async def test_negation_untagged_deployment_kept():
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["provider:anthropic"],
                },
                "model_info": {"id": "anthropic-model"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                },
                "model_info": {"id": "untagged-model"},
            },
        ],
        enable_tag_filtering=True,
    )

    for _ in range(5):
        response = await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["!provider:anthropic"]},
            mock_response="hi",
        )
        assert response._hidden_params["model_id"] == "untagged-model"


@pytest.mark.asyncio()
async def test_negation_literal_only_no_partial_match():
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["provider:anthropic-haiku"],
                },
                "model_info": {"id": "anthropic-haiku-model"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["provider:openai"],
                },
                "model_info": {"id": "openai-model"},
            },
        ],
        enable_tag_filtering=True,
    )

    # "!provider:anthropic" should NOT match "provider:anthropic-haiku" — exact tag match only
    for _ in range(5):
        response = await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["!provider:anthropic"]},
            mock_response="hi",
        )
        assert response._hidden_params["model_id"] in (
            "anthropic-haiku-model",
            "openai-model",
        )


@pytest.mark.asyncio()
async def test_negation_regex_pattern_treated_as_literal():
    # "!provider:(anthropic|openai)" looks like a regex but is treated as a literal string.
    # It does NOT exclude deployments tagged "provider:anthropic" or "provider:openai".
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["provider:anthropic"],
                },
                "model_info": {"id": "anthropic-model"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["provider:openai"],
                },
                "model_info": {"id": "openai-model"},
            },
        ],
        enable_tag_filtering=True,
    )

    # The regex-like string matches no deployment tag literally, so all
    # candidates survive and both model IDs are reachable.
    expected: Final = frozenset({"anthropic-model", "openai-model"})
    routed_ids: Final = await _routed_model_ids(router, ["!provider:(anthropic|openai)"], expected)

    assert routed_ids == expected


@pytest.mark.asyncio()
async def test_positive_tags_unchanged_by_negation():
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["free"],
                },
                "model_info": {"id": "free-model"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["paid"],
                },
                "model_info": {"id": "paid-model"},
            },
        ],
        enable_tag_filtering=True,
    )

    for _ in range(5):
        response = await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["free"]},
            mock_response="hi",
        )
        assert response._hidden_params["model_id"] == "free-model"


@pytest.mark.asyncio()
async def test_negation_skips_banned_group_and_uses_fallback():
    router = litellm.Router(
        num_retries=0,
        model_list=[
            {
                "model_name": "primary",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["provider:anthropic"],
                },
                "model_info": {"id": "anthropic-primary"},
            },
            {
                "model_name": "fallback",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["provider:openai"],
                },
                "model_info": {"id": "openai-fallback"},
            },
        ],
        fallbacks=[{"primary": ["fallback"]}],
        enable_tag_filtering=True,
    )

    response = await router.acompletion(
        model="primary",
        messages=[{"role": "user", "content": "hi"}],
        metadata={"tags": ["!provider:anthropic"]},
        mock_response="hi",
    )
    assert response._hidden_params["model_id"] == "openai-fallback"


@pytest.mark.asyncio()
async def test_negation_exhausts_entire_fallback_chain():
    router = litellm.Router(
        num_retries=0,
        model_list=[
            {
                "model_name": "primary",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["provider:anthropic"],
                },
                "model_info": {"id": "anthropic-primary"},
            },
            {
                "model_name": "fallback",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["provider:anthropic"],
                },
                "model_info": {"id": "anthropic-fallback"},
            },
        ],
        fallbacks=[{"primary": ["fallback"]}],
        enable_tag_filtering=True,
    )

    with pytest.raises(Exception, match="Not allowed to access model due to tags configuration\\.") as exc_info:
        await router.acompletion(
            model="primary",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["!provider:anthropic"]},
            mock_response="hi",
        )

    from litellm.types.router import RouterErrors

    assert RouterErrors.no_deployments_with_tag_routing.value in str(exc_info.value)


@pytest.mark.asyncio()
async def test_tag_regex_survives_when_negation_removes_other_deployment():
    # Negation removes a plain-tagged deployment; the surviving tag_regex deployment
    # is still matched by User-Agent and selected.
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tag_regex": ["^User-Agent: claude-code\\/"],
                },
                "model_info": {"id": "claude-code-deployment"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["provider:anthropic"],
                },
                "model_info": {"id": "anthropic-deployment"},
            },
        ],
        enable_tag_filtering=True,
        tag_filtering_match_any=True,
    )

    for _ in range(5):
        response = await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["!provider:anthropic"], "user_agent": "claude-code/1.2.3"},
            mock_response="hi",
        )
        assert response._hidden_params["model_id"] == "claude-code-deployment"


@pytest.mark.asyncio()
async def test_negation_removes_tag_regex_deployment_falls_to_ban_only():
    # When a negation tag removes the only tag_regex deployment, no regex deployments
    # remain in the candidate pool. has_tag_filter becomes False, ban_only fires,
    # and the remaining plain-tagged deployment is returned via the ban-only path.
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tag_regex": ["^User-Agent: claude-code\\/"],
                    "tags": ["group:claude"],
                },
                "model_info": {"id": "claude-code-deployment"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["provider:openai"],
                },
                "model_info": {"id": "openai-deployment"},
            },
        ],
        enable_tag_filtering=True,
        tag_filtering_match_any=True,
    )

    # !group:claude removes the tag_regex deployment from candidates, so no regex
    # deployments remain. The ban-only path fires and returns the openai deployment.
    for _ in range(5):
        response = await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["!group:claude"], "user_agent": "claude-code/1.2.3"},
            mock_response="hi",
        )
        assert response._hidden_params["model_id"] == "openai-deployment"


@pytest.mark.asyncio()
async def test_request_level_enable_tag_filtering_applies_when_global_off():
    """
    A request carrying enable_tag_filtering=True (set by the proxy from key/team
    router_settings) must activate tag filtering even when the router-level flag
    is off. Without this, a team's "Enable Tag Filtering" toggle saved in the UI
    is silently ignored at request time.
    """
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["teamA"],
                },
                "model_info": {"id": "team-a-deployment"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["teamB"],
                },
                "model_info": {"id": "team-b-deployment"},
            },
        ],
        enable_tag_filtering=False,
    )

    for _ in range(5):
        response = await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["teamA"]},
            enable_tag_filtering=True,
            mock_response="hi",
        )
        assert response._hidden_params["model_id"] == "team-a-deployment"

    for _ in range(5):
        response = await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["teamB"]},
            enable_tag_filtering=True,
            mock_response="hi",
        )
        assert response._hidden_params["model_id"] == "team-b-deployment"


@pytest.mark.asyncio()
async def test_request_level_enable_tag_filtering_false_cannot_disable_global():
    """
    A request-level enable_tag_filtering=False must not bypass a router-level
    True: tag filtering can be an operator-level restriction on which
    deployments a caller may reach, so per-request settings may only scope
    down, never escape the global policy.
    """
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["teamA"],
                },
                "model_info": {"id": "team-a-deployment"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["teamB"],
                },
                "model_info": {"id": "team-b-deployment"},
            },
        ],
        enable_tag_filtering=True,
    )

    for _ in range(5):
        response = await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["teamA"]},
            enable_tag_filtering=False,
            mock_response="hi",
        )
        assert response._hidden_params["model_id"] == "team-a-deployment"


# --- model_info.enable_tag_filtering per-chain override ---


def _chain_override_router(*model_infos: dict) -> litellm.Router:
    return litellm.Router(
        model_list=[
            {"model_name": "gpt-4", "litellm_params": {"model": "gpt-4"}, "model_info": {"id": f"gpt-4-{i}", **info}}
            for i, info in enumerate(model_infos)
        ]
    )


def test_chain_tag_filtering_override_reads_any_member():
    from litellm.router_strategy.tag_based_routing import _chain_tag_filtering_override

    router = _chain_override_router({}, {"enable_tag_filtering": False})
    deployments = router.registry().deployments("gpt-4", source="all")
    assert _chain_tag_filtering_override(router._core_ctx, "gpt-4", deployments) is False


def test_chain_tag_filtering_override_none_when_unset_anywhere():
    from litellm.router_strategy.tag_based_routing import _chain_tag_filtering_override

    router = _chain_override_router({}, {})
    deployments = router.registry().deployments("gpt-4", source="all")
    assert _chain_tag_filtering_override(router._core_ctx, "gpt-4", deployments) is None


def test_chain_tag_filtering_override_survives_the_overriding_member_going_unhealthy():
    # Regression: the per-group override must be resolved from every deployment
    # configured for the model, not just the ones that survived cooldown/health
    # filtering. async_get_healthy_deployments filters cooldowns before calling
    # into get_deployments_for_tag, so healthy_deployments alone can be missing
    # the one deployment that carries the group's only explicit override.
    from litellm.router_strategy.tag_based_routing import _chain_tag_filtering_override

    router = _chain_override_router({"enable_tag_filtering": True}, {})
    all_deployments = router.registry().deployments("gpt-4", source="all")
    # The overriding deployment (index 0) is cooled down and absent from
    # healthy_deployments -- the override must still be found via the full-group
    # lookup, not silently lost.
    healthy_deployments = [all_deployments[1]]
    assert _chain_tag_filtering_override(router._core_ctx, "gpt-4", healthy_deployments) is True


def test_chain_tag_filtering_override_falls_back_to_healthy_deployments_on_lookup_error():
    from litellm.router_strategy.tag_based_routing import _chain_tag_filtering_override

    class _BrokenRegistry:
        def deployments(self, model_name, *, source):
            raise RuntimeError("model group not found")

    class _BrokenCtx:
        def registry(self):
            return _BrokenRegistry()

    healthy_deployments = [{"model_info": {"enable_tag_filtering": False}}]
    assert _chain_tag_filtering_override(_BrokenCtx(), "gpt-4", healthy_deployments) is False


@pytest.mark.asyncio()
async def test_get_deployments_for_tag_without_a_model_keeps_the_router_wide_setting():
    # model=None names no group, so no group-level enable_tag_filtering applies: the router-wide
    # setting (off here) decides, even when a healthy deployment opts in on its own
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {"model": "gpt-4o", "api_key": "sk-test", "tags": ["teamA"]},
                "model_info": {"id": "a", "enable_tag_filtering": True},
            }
        ]
    )
    healthy_deployments = router.registry().deployments("gpt-4", source="all")

    picked = await get_deployments_for_tag(
        router._core_ctx,
        None,  # pyright: ignore[reportArgumentType]  # a direct caller passing no model
        healthy_deployments,
        request_kwargs={"metadata": {"tags": ["zzz"]}},
        request_deployments=healthy_deployments,
    )

    assert [d["model_info"]["id"] for d in picked] == ["a"]


@pytest.mark.asyncio()
async def test_chain_enable_tag_filtering_true_overrides_router_level_false():
    # Router-wide tag filtering is off; this model group opts in on its own via
    # model_info.enable_tag_filtering, so tags still apply to requests for it.
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["teamA"],
                },
                "model_info": {"id": "team-a-deployment", "enable_tag_filtering": True},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["teamB"],
                },
                "model_info": {"id": "team-b-deployment", "enable_tag_filtering": True},
            },
        ],
        enable_tag_filtering=False,
    )

    for _ in range(5):
        response = await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["teamA"]},
            mock_response="hi",
        )
        assert response._hidden_params["model_id"] == "team-a-deployment"


@pytest.mark.asyncio()
async def test_chain_enable_tag_filtering_false_overrides_router_level_true():
    # Router-wide tag filtering is on, but this model group opts itself out via
    # model_info.enable_tag_filtering: tags are ignored for requests to this group,
    # so an untagged-style request just gets ordinary load-balanced routing.
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["teamA"],
                },
                "model_info": {"id": "team-a-deployment", "enable_tag_filtering": False},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["teamB"],
                },
                "model_info": {"id": "team-b-deployment", "enable_tag_filtering": False},
            },
        ],
        enable_tag_filtering=True,
    )

    expected: Final = frozenset({"team-a-deployment", "team-b-deployment"})
    routed_ids: Final = await _routed_model_ids(router, ["teamA"], expected)

    assert routed_ids == expected


@pytest.mark.asyncio()
async def test_request_level_enable_tag_filtering_still_wins_over_chain_level_false():
    # A key/team's own request-level enable_tag_filtering=True must still win over
    # a chain that opted itself out, exactly as it already wins over the router
    # default: request-level escalation is the highest-precedence layer.
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["teamA"],
                },
                "model_info": {"id": "team-a-deployment", "enable_tag_filtering": False},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["teamB"],
                },
                "model_info": {"id": "team-b-deployment", "enable_tag_filtering": False},
            },
        ],
        enable_tag_filtering=False,
    )

    for _ in range(5):
        response = await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["teamA"]},
            enable_tag_filtering=True,
            mock_response="hi",
        )
        assert response._hidden_params["model_id"] == "team-a-deployment"


# --- _require_all_tags / _chain_allows_fail_open unit tests ---


def test_require_all_tags_empty_required_set_is_noop():
    from litellm.router_strategy.tag_based_routing import _require_all_tags

    deployments = [{"litellm_params": {"tags": ["a"]}}, {"litellm_params": {"tags": []}}]
    assert _require_all_tags(deployments, frozenset()) == tuple(deployments)


def test_require_all_tags_keeps_only_deployments_with_every_required_tag():
    from litellm.router_strategy.tag_based_routing import _require_all_tags

    has_both = {"litellm_params": {"tags": ["reasoning_type:high", "provider:anthropic"]}}
    has_one = {"litellm_params": {"tags": ["reasoning_type:high"]}}
    has_neither = {"litellm_params": {"tags": ["provider:openai"]}}

    result = _require_all_tags(
        [has_both, has_one, has_neither], frozenset({"reasoning_type:high", "provider:anthropic"})
    )
    assert result == (has_both,)


def test_chain_allows_fail_open_true_when_any_member_sets_flag():
    from litellm.router_strategy.tag_based_routing import _chain_allows_fail_open

    deployments = [
        {"model_info": {}, "litellm_params": {"tags": ["provider:anthropic"]}},
        {"model_info": {"allow_fail_open": True}, "litellm_params": {"tags": ["provider:openai"]}},
    ]
    assert (
        _chain_allows_fail_open(deployments, deployments, frozenset(), frozenset({"provider:anthropic"}), frozenset())
        is True
    )


def test_chain_allows_fail_open_false_by_default():
    from litellm.router_strategy.tag_based_routing import _chain_allows_fail_open

    deployments = [{"model_info": {}}, {}]
    assert _chain_allows_fail_open(deployments, deployments, frozenset(), frozenset(), frozenset()) is False


def test_chain_allows_fail_open_true_when_no_required_tag_is_known_at_all():
    # An entirely-invented required tag with nothing else known to compare against
    # has no narrower answer to hide; a single-deployment catch-all fallback is a
    # legitimate use of allow_fail_open, not something to deny.
    from litellm.router_strategy.tag_based_routing import _chain_allows_fail_open

    deployments = [
        {"model_info": {"allow_fail_open": True}, "litellm_params": {"tags": ["default", "reasoning_type:low"]}},
    ]
    assert (
        _chain_allows_fail_open(deployments, deployments, frozenset(), frozenset({"reasoning_type:high"}), frozenset())
        is True
    )


def test_unknown_required_tag_hides_an_answer_denies_fail_open():
    from litellm.router_strategy.tag_based_routing import _chain_allows_fail_open

    deployments = [
        {
            "model_info": {},
            "litellm_params": {"tags": ["provider:anthropic", "region:us-east"]},
        },
        {
            "model_info": {"allow_fail_open": True},
            "litellm_params": {"tags": ["default", "provider:openai"]},
        },
    ]
    # region:us-east is real and satisfiable on the first deployment; the invented tag
    # alone forces emptiness. Dropping it reveals a specific, non-default answer, so
    # fail-open must be denied even though the flag is set on the group.
    assert (
        _chain_allows_fail_open(
            deployments,
            deployments,
            frozenset(),
            frozenset({"region:us-east", "totally-invented-tag-nobody-has"}),
            frozenset(),
        )
        is False
    )


def test_unknown_required_tag_allows_fail_open_when_no_answer_is_hidden():
    from litellm.router_strategy.tag_based_routing import _chain_allows_fail_open

    deployments = [
        {
            "model_info": {"allow_fail_open": True},
            "litellm_params": {"tags": ["provider:anthropic", "region:us-east"]},
        },
        {
            "model_info": {"allow_fail_open": True},
            "litellm_params": {"tags": ["provider:eu", "region:eu"]},
        },
        {
            "model_info": {"allow_fail_open": True},
            "litellm_params": {"tags": ["default", "provider:openai"]},
        },
    ]
    # region:us-east and region:eu are both real, known tags; no single deployment
    # carries both, so this is a genuinely unsatisfiable combination, not an invented
    # tag masking a narrower answer. Fail-open must proceed normally.
    assert (
        _chain_allows_fail_open(
            deployments, deployments, frozenset(), frozenset({"region:us-east", "region:eu"}), frozenset()
        )
        is True
    )


# --- _strip_routing_prefix / _bare_tag_value unit tests ---


def test_strip_routing_prefix_empty_prefix_is_noop():
    from litellm.router_strategy.tag_based_routing import _strip_routing_prefix

    tags = ["provider:anthropic", "&region:eu", "!region:us"]
    rewritten, confirmed = _strip_routing_prefix(tags, "")
    assert rewritten == tuple(tags)
    assert confirmed == frozenset()


def test_strip_routing_prefix_splits_routed_from_other():
    from litellm.router_strategy.tag_based_routing import _strip_routing_prefix

    rewritten, confirmed = _strip_routing_prefix(["feature:demo", "route:!provider:openai"], "route:")
    assert rewritten == ("feature:demo", "!provider:openai")
    assert confirmed == frozenset({"provider:openai"})


def test_strip_routing_prefix_confirmed_matches_bare_required_and_excluded_values():
    # Regression: confirmed must carry the same bare (marker-stripped) form that
    # _split_tags produces for required_set/excluded_set downstream. A prior bug
    # left the "&"/"!" marker in `confirmed`, so `required_set & routing_confirmed`
    # never intersected for any prefixed "&"/"!" tag -- the entire "trusted,
    # caller-declared required/excluded tag" mechanism silently no-opped.
    from litellm.router_strategy.tag_based_routing import _strip_routing_prefix

    _, confirmed = _strip_routing_prefix(["route:&provider:anthropic", "route:!region:eu"], "route:")
    assert confirmed == frozenset({"provider:anthropic", "region:eu"})


def test_strip_routing_prefix_lone_marker_confirms_nothing():
    from litellm.router_strategy.tag_based_routing import _strip_routing_prefix

    # A lone "&"/"!" with nothing after it parses to nothing in required_set,
    # excluded_set, or positive_tags (see test_split_tags_bare_bang_and_amp_skipped);
    # confirmed must not invent a value for it either.
    _, confirmed = _strip_routing_prefix(["route:&", "route:!"], "route:")
    assert confirmed == frozenset()


def test_chain_allows_fail_open_true_when_prefixed_unknown_required_tag_is_confirmed():
    # Regression for the same bug: a required tag no deployment carries is normally
    # treated as invented noise that can hide a narrower answer (see
    # test_unknown_required_tag_hides_an_answer_denies_fail_open) -- but once the
    # caller has explicitly marked it via the routing prefix, it counts as a known,
    # honest ask, and fail-open must proceed rather than get denied.
    from litellm.router_strategy.tag_based_routing import _chain_allows_fail_open

    deployments = [
        {
            "model_info": {"allow_fail_open": True},
            "litellm_params": {"tags": ["default", "provider:anthropic"]},
        },
    ]
    required_set = frozenset({"provider:anthropic", "typo-tag"})
    assert _chain_allows_fail_open(deployments, deployments, frozenset(), required_set, frozenset()) is False
    assert _chain_allows_fail_open(deployments, deployments, frozenset(), required_set, required_set) is True


# --- get_deployments_for_tag required-AND ("&") integration tests ---


@pytest.mark.asyncio()
async def test_required_and_matches_deployment_with_all_tags():
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["reasoning_type:high", "provider:anthropic"],
                },
                "model_info": {"id": "high-reasoning-anthropic"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["reasoning_type:high", "provider:openai"],
                },
                "model_info": {"id": "high-reasoning-openai"},
            },
        ],
        enable_tag_filtering=True,
    )

    for _ in range(5):
        response = await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["&reasoning_type:high", "&provider:anthropic"]},
            mock_response="hi",
        )
        assert response._hidden_params["model_id"] == "high-reasoning-anthropic"


@pytest.mark.asyncio()
async def test_required_and_excludes_deployment_missing_one_tag():
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["reasoning_type:high", "provider:anthropic"],
                },
                "model_info": {"id": "high-reasoning-anthropic"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["reasoning_type:low", "provider:anthropic"],
                },
                "model_info": {"id": "low-reasoning-anthropic"},
            },
        ],
        enable_tag_filtering=True,
    )

    for _ in range(5):
        response = await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["&reasoning_type:high", "&provider:anthropic"]},
            mock_response="hi",
        )
        assert response._hidden_params["model_id"] == "high-reasoning-anthropic"


@pytest.mark.asyncio()
async def test_required_and_composes_with_negation():
    # &reasoning_type:high requires the tag; !provider:anthropic bans that provider.
    # Negation applies first, so the anthropic deployment is excluded even though
    # it satisfies the required tag.
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["reasoning_type:high", "provider:anthropic"],
                },
                "model_info": {"id": "high-reasoning-anthropic"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["reasoning_type:high", "provider:openai"],
                },
                "model_info": {"id": "high-reasoning-openai"},
            },
        ],
        enable_tag_filtering=True,
    )

    for _ in range(5):
        response = await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["&reasoning_type:high", "!provider:anthropic"]},
            mock_response="hi",
        )
        assert response._hidden_params["model_id"] == "high-reasoning-openai"


@pytest.mark.asyncio()
async def test_required_and_combines_with_positive_or_preference():
    # &reasoning_type:high is a hard requirement; provider:anthropic/provider:openai
    # is a preference (OR) applied on top of the survivors.
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["reasoning_type:high", "provider:anthropic"],
                },
                "model_info": {"id": "high-reasoning-anthropic"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["reasoning_type:high", "provider:vertex"],
                },
                "model_info": {"id": "high-reasoning-vertex"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["reasoning_type:low", "provider:anthropic"],
                },
                "model_info": {"id": "low-reasoning-anthropic"},
            },
        ],
        enable_tag_filtering=True,
    )

    for _ in range(5):
        response = await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["&reasoning_type:high", "provider:anthropic", "provider:openai"]},
            mock_response="hi",
        )
        assert response._hidden_params["model_id"] == "high-reasoning-anthropic"


@pytest.mark.asyncio()
async def test_required_and_single_tag_matches_trivially():
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["reasoning_type:high"],
                },
                "model_info": {"id": "high-reasoning"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["reasoning_type:low"],
                },
                "model_info": {"id": "low-reasoning"},
            },
        ],
        enable_tag_filtering=True,
    )

    for _ in range(5):
        response = await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["&reasoning_type:high"]},
            mock_response="hi",
        )
        assert response._hidden_params["model_id"] == "high-reasoning"


@pytest.mark.asyncio()
async def test_required_and_unmatched_raises_by_default():
    # allow_fail_open unset -> unmatched required-AND raises, same as today's "!" behavior.
    router = litellm.Router(
        num_retries=0,
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["reasoning_type:low"],
                },
                "model_info": {"id": "low-reasoning"},
            },
        ],
        enable_tag_filtering=True,
    )

    with pytest.raises(Exception, match="Not allowed to access model due to tags configuration\\.") as exc_info:
        await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["&reasoning_type:high"]},
            mock_response="hi",
        )

    from litellm.types.router import RouterErrors

    assert RouterErrors.no_deployments_with_tag_routing.value in str(exc_info.value)


@pytest.mark.asyncio()
async def test_required_and_combined_with_positive_unmatched_raises_by_default():
    # &A eliminates every candidate before the positive-tag preference even runs;
    # this must be gated by allow_fail_open too, not just the required-AND-only path.
    router = litellm.Router(
        num_retries=0,
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["reasoning_type:low", "provider:anthropic"],
                },
                "model_info": {"id": "low-reasoning-anthropic"},
            },
        ],
        enable_tag_filtering=True,
    )

    with pytest.raises(Exception, match="Not allowed to access model due to tags configuration\\.") as exc_info:
        await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["&reasoning_type:high", "provider:anthropic"]},
            mock_response="hi",
        )

    from litellm.types.router import RouterErrors

    assert RouterErrors.no_deployments_with_tag_routing.value in str(exc_info.value)


# --- get_deployments_for_tag allow_fail_open integration tests ---


def _fail_open_router(opted_in_group: str | None = "chat", route: str = "model") -> litellm.Router:
    model_name: Final = "chat-*" if route == "wildcard" else "chat"
    team_info: Final = {"team_id": "team-a", "team_public_model_name": "public-chat"} if route == "team" else {}
    return litellm.Router(
        model_list=[
            {
                "model_name": model_name if opted_in_group in (None, "chat") else opted_in_group,
                "litellm_params": {"model": "openai/gpt-6.1-sol", "api_key": "unused", "tags": ["vision"]},
                "model_info": {"id": "opted-in", "allow_fail_open": opted_in_group is not None, **team_info},
            },
            {
                "model_name": model_name,
                "litellm_params": {"model": "openai/gpt-6.1-sol", "api_key": "unused", "tags": ["region:eu"]},
                "model_info": {"id": "remaining", **team_info},
            },
        ],
        routing_groups=(
            [{"group_name": "public-chat", "models": ["chat"], "routing_strategy": "simple-shuffle"}]
            if route == "routing_group"
            else None
        ),
        model_group_alias={"public-chat": "chat"} if route == "alias" else {},
        enable_tag_filtering=True,
        optional_pre_call_checks=["responses_api_deployment_check"],
    )


def _response_id_for_remaining_deployment() -> str:
    return ResponsesAPIRequestUtils._build_responses_api_response_id(
        custom_llm_provider="openai", model_id="remaining", response_id="resp_previous"
    )


@pytest.mark.asyncio()
@pytest.mark.parametrize("narrowing", ("affinity", "cooldown"))
@pytest.mark.parametrize("tags", (("component:chat-search",), ("&vision",), ("!region:eu",)))
@pytest.mark.parametrize("route", ("model", "routing_group", "wildcard", "team", "alias"))
async def test_tag_fail_open_survives_deployment_narrowing(
    narrowing: Literal["affinity", "cooldown"], tags: tuple[str, ...], route: str
) -> None:
    router: Final = _fail_open_router(route=route)
    requested_model: Final = "chat" if route == "model" else "chat-test" if route == "wildcard" else "public-chat"
    if narrowing == "cooldown":
        router.cooldown_cache.add_deployment_to_cooldown(
            model_id="opted-in",
            original_exception=RuntimeError("unavailable"),
            exception_status=500,
            cooldown_time=60,
        )
    candidates: Final = await router.async_get_healthy_deployments(
        model=requested_model,
        request_kwargs={
            "litellm_metadata": {"tags": list(tags), "inherited_tags": [], "user_api_key_team_id": "team-a"},
            **({"previous_response_id": _response_id_for_remaining_deployment()} if narrowing == "affinity" else {}),
        },
    )
    assert isinstance(candidates, (list, tuple))
    assert tuple(deployment["model_info"]["id"] for deployment in candidates) == ("remaining",)


@pytest.mark.asyncio()
@pytest.mark.parametrize("route", ("routing_group", "wildcard", "team", "alias"))
async def test_tag_fail_open_resolves_public_model_names(route: str) -> None:
    router: Final = _fail_open_router(route=route)
    candidates: Final = await router.async_get_healthy_deployments(
        model="chat-test" if route == "wildcard" else "public-chat",
        request_kwargs={
            "litellm_metadata": {"tags": ["component:chat-search"], "user_api_key_team_id": "team-a"},
        },
    )
    assert isinstance(candidates, (list, tuple))
    assert {deployment["model_info"]["id"] for deployment in candidates} == {"opted-in", "remaining"}


@pytest.mark.asyncio()
@pytest.mark.parametrize("opted_in_group", (None, "other-group"))
async def test_tag_fail_open_requires_opt_in_in_the_requested_group(opted_in_group: str | None) -> None:
    router: Final = _fail_open_router(opted_in_group)
    with pytest.raises(ValueError, match=RouterErrors.no_deployments_with_tag_routing.value):
        await router.async_get_healthy_deployments(
            model="chat",
            request_kwargs={
                "previous_response_id": _response_id_for_remaining_deployment(),
                "litellm_metadata": {"tags": ["component:chat-search"], "inherited_tags": []},
            },
        )


@pytest.mark.asyncio()
async def test_tag_fail_open_does_not_use_another_teams_opt_in() -> None:
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "chat",
                "litellm_params": {"model": "openai/gpt-6.1-sol", "api_key": "unused"},
                "model_info": {
                    "id": team_id,
                    "team_id": team_id,
                    "team_public_model_name": "public-chat",
                    "allow_fail_open": team_id == "team-a",
                },
            }
            for team_id in ("team-a", "team-b")
        ],
        enable_tag_filtering=True,
    )
    with pytest.raises(ValueError, match=RouterErrors.no_deployments_with_tag_routing.value):
        await router.async_get_healthy_deployments(
            model="public-chat",
            request_kwargs={
                "litellm_metadata": {"tags": ["component:chat-search"], "user_api_key_team_id": "team-b"},
            },
        )


@pytest.mark.asyncio()
@pytest.mark.parametrize("inherited_tag", ("&vision", "!region:eu"))
async def test_tag_fail_open_preserves_inherited_policy_after_affinity(inherited_tag: str) -> None:
    router: Final = _fail_open_router()
    with pytest.raises(ValueError, match=RouterErrors.no_deployments_with_tag_routing.value):
        await router.async_get_healthy_deployments(
            model="chat",
            request_kwargs={
                "previous_response_id": _response_id_for_remaining_deployment(),
                "litellm_metadata": {
                    "tags": [inherited_tag, "component:chat-search"],
                    "inherited_tags": [inherited_tag],
                },
            },
        )


@pytest.mark.asyncio()
async def test_allow_fail_open_required_and_unmatched_falls_back_to_default_pool():
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["default", "reasoning_type:low"],
                },
                "model_info": {"id": "default-model", "allow_fail_open": True},
            },
        ],
        enable_tag_filtering=True,
    )

    for _ in range(5):
        response = await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["&reasoning_type:high"]},
            mock_response="hi",
        )
        assert response._hidden_params["model_id"] == "default-model"


@pytest.mark.asyncio()
async def test_allow_fail_open_negation_eliminates_everything_includes_banned_deployment():
    # The core backwards-compatibility risk: once allow_fail_open opts a chain in,
    # a "!" ban that eliminates every deployment falls back to the full default
    # pool, INCLUDING the deployment the request tried to ban. This must never
    # silently disappear (still raise) nor silently reappear on chains without
    # the flag set (see test_negation_all_excluded_raises).
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["provider:anthropic"],
                },
                "model_info": {"id": "anthropic-model", "allow_fail_open": True},
            },
        ],
        enable_tag_filtering=True,
    )

    for _ in range(5):
        response = await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["!provider:anthropic"]},
            mock_response="hi",
        )
        assert response._hidden_params["model_id"] == "anthropic-model"


@pytest.mark.asyncio()
async def test_allow_fail_open_prefers_default_tagged_deployment_on_fallback():
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["provider:anthropic"],
                },
                "model_info": {"id": "anthropic-model", "allow_fail_open": True},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["provider:anthropic", "default"],
                },
                "model_info": {"id": "anthropic-default-model", "allow_fail_open": True},
            },
        ],
        enable_tag_filtering=True,
    )

    for _ in range(5):
        response = await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["!provider:anthropic"]},
            mock_response="hi",
        )
        assert response._hidden_params["model_id"] == "anthropic-default-model"


@pytest.mark.asyncio()
async def test_allow_fail_open_per_hop_across_fallback_chain():
    # required-AND fail-open must be re-evaluated fresh on every hop, the same
    # per-hop guarantee the negation feature already established.
    router = litellm.Router(
        num_retries=0,
        model_list=[
            {
                "model_name": "primary",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["reasoning_type:low"],
                },
                "model_info": {"id": "primary-low-reasoning"},
            },
            {
                "model_name": "fallback",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["default", "reasoning_type:low"],
                },
                "model_info": {"id": "fallback-model", "allow_fail_open": True},
            },
        ],
        fallbacks=[{"primary": ["fallback"]}],
        enable_tag_filtering=True,
    )

    response = await router.acompletion(
        model="primary",
        messages=[{"role": "user", "content": "hi"}],
        metadata={"tags": ["&reasoning_type:high"]},
        mock_response="hi",
    )
    assert response._hidden_params["model_id"] == "fallback-model"


@pytest.mark.asyncio()
async def test_allow_fail_open_resolves_locally_without_triggering_external_fallback():
    # allow_fail_open on the primary group's own default deployment absorbs the
    # exhaustion internally (_resolve_or_fail_open returns a non-empty pool, so
    # get_deployments_for_tag never raises); router.async_function_with_fallbacks
    # only invokes the configured "fallbacks" chain on an exception, so a
    # separate, unrelated fallback group must never be touched even though one is
    # configured. A fallback deployment that would trivially satisfy the request
    # tag if it were ever consulted makes this a meaningful negative assertion,
    # not a vacuous one.
    router = litellm.Router(
        model_list=[
            {
                "model_name": "primary",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["reasoning_type:high"],
                },
                "model_info": {"id": "primary-high-reasoning"},
            },
            {
                "model_name": "primary",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["default", "reasoning_type:low"],
                },
                "model_info": {"id": "primary-default", "allow_fail_open": True},
            },
            {
                "model_name": "fallback",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["region:eu"],
                },
                "model_info": {"id": "fallback-should-never-be-used"},
            },
        ],
        fallbacks=[{"primary": ["fallback"]}],
        enable_tag_filtering=True,
    )

    response = await router.acompletion(
        model="primary",
        messages=[{"role": "user", "content": "hi"}],
        metadata={"tags": ["&region:eu"]},
        mock_response="hi",
    )
    assert response._hidden_params["model_id"] == "primary-default"


# --- allow_fail_open must also gate "!" exhaustion combined with a plain positive tag ---


@pytest.mark.asyncio()
async def test_negation_combined_with_positive_unmatched_raises_by_default():
    router = litellm.Router(
        num_retries=0,
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["provider:anthropic", "paid"],
                },
                "model_info": {"id": "anthropic-paid"},
            },
        ],
        enable_tag_filtering=True,
    )

    with pytest.raises(Exception, match="Not allowed to access model due to tags configuration\\.") as exc_info:
        await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["!provider:anthropic", "paid"]},
            mock_response="hi",
        )

    from litellm.types.router import RouterErrors

    assert RouterErrors.no_deployments_with_tag_routing.value in str(exc_info.value)


@pytest.mark.asyncio()
async def test_negation_combined_with_positive_unmatched_falls_open_when_allowed():
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["provider:anthropic", "paid", "default"],
                },
                "model_info": {"id": "anthropic-paid", "allow_fail_open": True},
            },
        ],
        enable_tag_filtering=True,
    )

    for _ in range(5):
        response = await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["!provider:anthropic", "paid"]},
            mock_response="hi",
        )
        assert response._hidden_params["model_id"] == "anthropic-paid"


# --- a required-AND-only request must not be diluted by incidental regex/header preference ---


@pytest.mark.asyncio()
async def test_required_and_only_returns_every_matching_deployment_despite_regex_header():
    # Deployment A satisfies &reasoning_type:high and also happens to carry a tag_regex
    # that matches the caller's User-Agent. Deployment B also satisfies the required tag
    # but has no tag_regex at all. A required-AND-only request (no plain positive tags)
    # must be free to route to either survivor, not be narrowed down to only the one
    # that happens to match the incidental regex/header preference.
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["reasoning_type:high"],
                    "tag_regex": ["^User-Agent: claude-code\\/"],
                },
                "model_info": {"id": "high-reasoning-with-regex"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["reasoning_type:high"],
                },
                "model_info": {"id": "high-reasoning-no-regex"},
            },
        ],
        enable_tag_filtering=True,
    )

    seen_ids = set()
    for _ in range(30):
        response = await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["&reasoning_type:high"], "user_agent": "claude-code/1.2.3"},
            mock_response="hi",
        )
        seen_ids.add(response._hidden_params["model_id"])

    assert seen_ids == {"high-reasoning-with-regex", "high-reasoning-no-regex"}


@pytest.mark.asyncio()
async def test_required_and_only_excludes_regex_deployment_missing_the_required_tag():
    # The tag_regex deployment matches the caller's User-Agent but does NOT carry the
    # required tag; a required-AND-only request must not let it through on the strength
    # of the regex/header match alone.
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["reasoning_type:low"],
                    "tag_regex": ["^User-Agent: claude-code\\/"],
                },
                "model_info": {"id": "low-reasoning-with-regex"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["reasoning_type:high"],
                },
                "model_info": {"id": "high-reasoning-no-regex"},
            },
        ],
        enable_tag_filtering=True,
    )

    for _ in range(5):
        response = await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["&reasoning_type:high"], "user_agent": "claude-code/1.2.3"},
            mock_response="hi",
        )
        assert response._hidden_params["model_id"] == "high-reasoning-no-regex"


# --- allow_fail_open must also gate exhaustion after a non-empty required-AND survivor
# set fails to match a plain preference tag, not just full !/& exhaustion ---


@pytest.mark.asyncio()
async def test_mixed_constraint_survivor_unmatched_by_positive_tag_raises_by_default():
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["reasoning_type:high", "provider:anthropic"],
                },
                "model_info": {"id": "high-reasoning-anthropic"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["default", "reasoning_type:low"],
                },
                "model_info": {"id": "default-fallback"},
            },
        ],
        enable_tag_filtering=True,
    )

    with pytest.raises(Exception, match="Not allowed to access model due to tags configuration\\.") as exc_info:
        await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["&reasoning_type:high", "provider:openai"]},
            mock_response="hi",
        )

    from litellm.types.router import RouterErrors

    assert RouterErrors.no_deployments_with_tag_routing.value in str(exc_info.value)


@pytest.mark.asyncio()
async def test_mixed_constraint_survivor_unmatched_by_positive_tag_falls_open_when_allowed():
    # &reasoning_type:high survives to a non-empty candidate set (the anthropic
    # deployment), but the plain preference tag provider:openai matches none of the
    # survivors, and the surviving deployment itself is not "default"-tagged (so the
    # pre-existing in-loop default-collection escape hatch can't mask the fix). Greptile
    # flagged this exact path as bypassing allow_fail_open by raising unconditionally;
    # it must instead fall back to the group's actual default-tagged deployment, which
    # is a different deployment than the one &reasoning_type:high matched.
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["reasoning_type:high", "provider:anthropic"],
                },
                "model_info": {"id": "high-reasoning-anthropic", "allow_fail_open": True},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["default", "reasoning_type:low"],
                },
                "model_info": {"id": "default-fallback", "allow_fail_open": True},
            },
        ],
        enable_tag_filtering=True,
    )

    for _ in range(5):
        response = await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["&reasoning_type:high", "provider:openai"]},
            mock_response="hi",
        )
        assert response._hidden_params["model_id"] == "default-fallback"


# --- allow_fail_open must not be triggerable by an invented tag the chain has never
# carried; a caller-supplied garbage tag must not be able to force an otherwise-
# satisfiable constraint (e.g. one inherited from the key/team) to be discarded ---


@pytest.mark.asyncio()
async def test_allow_fail_open_denied_when_request_includes_unknown_tag():
    # region:us-east is a real, satisfiable constraint on anthropic-deployment. Adding
    # a single invented tag no deployment in this group has ever carried empties the
    # required-AND set regardless of region:us-east's own satisfiability. allow_fail_open
    # is set on the default deployment, but must not fire here: none of the *other*
    # deployments carry the invented tag either, so it is unknown to the chain, and
    # falling back would silently discard the still-satisfiable region:us-east ask.
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["provider:anthropic", "region:us-east"],
                },
                "model_info": {"id": "anthropic-deployment"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["default", "provider:openai"],
                },
                "model_info": {"id": "openai-default", "allow_fail_open": True},
            },
        ],
        enable_tag_filtering=True,
    )

    with pytest.raises(Exception, match="Not allowed to access model due to tags configuration\\.") as exc_info:
        await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["&region:us-east", "&totally-invented-tag-nobody-has"]},
            mock_response="hi",
        )

    from litellm.types.router import RouterErrors

    assert RouterErrors.no_deployments_with_tag_routing.value in str(exc_info.value)


@pytest.mark.asyncio()
async def test_allow_fail_open_still_fires_when_every_requested_tag_is_known():
    # region:us-east and region:eu are both real tags this chain uses; no single
    # deployment carries both, so the combination is genuinely unsatisfiable, not
    # invented. allow_fail_open must still fall back normally in this case.
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["provider:anthropic", "region:us-east"],
                },
                "model_info": {"id": "anthropic-deployment", "allow_fail_open": True},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["provider:eu", "region:eu"],
                },
                "model_info": {"id": "eu-deployment", "allow_fail_open": True},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["default", "provider:openai"],
                },
                "model_info": {"id": "openai-default", "allow_fail_open": True},
            },
        ],
        enable_tag_filtering=True,
    )

    for _ in range(5):
        response = await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["&region:us-east", "&region:eu"]},
            mock_response="hi",
        )
        assert response._hidden_params["model_id"] == "openai-default"


# --- required-AND, allow_fail_open, and the unknown-tag denial across fallback
# chains spanning multiple model groups ---


@pytest.mark.asyncio()
async def test_required_and_exhausts_primary_group_falls_through_to_fallback_group():
    # &reasoning_type:high matches nothing on "primary" (raises internally, same as
    # negation's own fallback-chain behavior), so the router advances to "fallback"
    # where the tag is satisfiable. No allow_fail_open involved; this is the plain
    # fallback-chain mechanics already established for "!" extended to "&".
    router = litellm.Router(
        num_retries=0,
        model_list=[
            {
                "model_name": "primary",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["reasoning_type:low"],
                },
                "model_info": {"id": "primary-low-reasoning"},
            },
            {
                "model_name": "fallback",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["reasoning_type:high"],
                },
                "model_info": {"id": "fallback-high-reasoning"},
            },
        ],
        fallbacks=[{"primary": ["fallback"]}],
        enable_tag_filtering=True,
    )

    response = await router.acompletion(
        model="primary",
        messages=[{"role": "user", "content": "hi"}],
        metadata={"tags": ["&reasoning_type:high"]},
        mock_response="hi",
    )
    assert response._hidden_params["model_id"] == "fallback-high-reasoning"


@pytest.mark.asyncio()
async def test_required_and_negation_and_allow_fail_open_combine_across_three_model_groups():
    # A single request routes through three independent model groups via two
    # fallback hops, exercising "!", "&", and allow_fail_open together at each hop:
    # - "primary" is banned outright by "!provider:anthropic" -> raises, advances.
    # - "secondary" satisfies the negation but not &reasoning_type:high, and has no
    #   allow_fail_open -> raises exactly as today, advances.
    # - "tertiary" has reasoning_type:high, but only on the deployment the same
    #   "!provider:anthropic" also bans; the tag is known to the chain but its only
    #   carrier is legitimately excluded, not hidden behind an invented tag, so the
    #   opted-in allow_fail_open falls back to the group's own default deployment.
    router = litellm.Router(
        num_retries=0,
        model_list=[
            {
                "model_name": "primary",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["provider:anthropic", "reasoning_type:high"],
                },
                "model_info": {"id": "primary-anthropic"},
            },
            {
                "model_name": "secondary",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["provider:openai", "reasoning_type:low"],
                },
                "model_info": {"id": "secondary-openai"},
            },
            {
                "model_name": "tertiary",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["provider:anthropic", "reasoning_type:high", "region:eu"],
                },
                "model_info": {"id": "tertiary-anthropic-high-reasoning"},
            },
            {
                "model_name": "tertiary",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["default", "provider:openai", "reasoning_type:low"],
                },
                "model_info": {"id": "tertiary-default", "allow_fail_open": True},
            },
        ],
        fallbacks=[{"primary": ["secondary"]}, {"secondary": ["tertiary"]}],
        enable_tag_filtering=True,
    )

    response = await router.acompletion(
        model="primary",
        messages=[{"role": "user", "content": "hi"}],
        metadata={"tags": ["!provider:anthropic", "&reasoning_type:high"]},
        mock_response="hi",
    )
    assert response._hidden_params["model_id"] == "tertiary-default"


@pytest.mark.asyncio()
async def test_unknown_tag_denial_is_scoped_per_hop_not_leaked_across_fallback_groups():
    # On "primary": region:us-east is real and satisfiable there, but the invented
    # tag masks it -> denies fail-open -> raises -> advances to "fallback".
    # On "fallback": neither region:us-east nor the invented tag is known to this
    # entirely different, unrelated group at all, so there's no answer for the
    # invented tag to hide -> falls open normally. Each hop must independently
    # discover what its own group knows; a deny decision from a prior hop's group
    # must not leak forward and block a later hop that has no relevant knowledge.
    router = litellm.Router(
        num_retries=0,
        model_list=[
            {
                "model_name": "primary",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["region:us-east"],
                },
                "model_info": {"id": "primary-us-east", "allow_fail_open": True},
            },
            {
                "model_name": "fallback",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["default", "provider:openai"],
                },
                "model_info": {"id": "fallback-default", "allow_fail_open": True},
            },
        ],
        fallbacks=[{"primary": ["fallback"]}],
        enable_tag_filtering=True,
    )

    response = await router.acompletion(
        model="primary",
        messages=[{"role": "user", "content": "hi"}],
        metadata={"tags": ["&region:us-east", "&totally-invented-tag-nobody-has"]},
        mock_response="hi",
    )
    assert response._hidden_params["model_id"] == "fallback-default"


@pytest.mark.asyncio()
async def test_required_and_only_finds_compliant_non_default_deployment_over_noncompliant_default():
    # A required-AND-only request must be checked against every deployment in the
    # group, not just the one tagged "default". A compliant, healthy deployment that
    # simply isn't the operator's default must win over routing to a noncompliant
    # default just because allow_fail_open happened to be set.
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["provider:anthropic", "region:us-east"],
                },
                "model_info": {"id": "anthropic-us-east"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["default", "provider:openai"],
                },
                "model_info": {"id": "openai-default", "allow_fail_open": True},
            },
        ],
        enable_tag_filtering=True,
    )

    for _ in range(5):
        response = await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["&region:us-east"]},
            mock_response="hi",
        )
        assert response._hidden_params["model_id"] == "anthropic-us-east"


# --- plain positive-tag exhaustion must not be masked by a universally-applied
# "default" tag; allow_fail_open must still be consulted (or hard-fail without it) ---


def _quality_high_cost_low_router():
    return litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["default", "quality:high"],
                },
                "model_info": {"id": "quality-high-1"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["default", "quality:high"],
                },
                "model_info": {"id": "quality-high-2"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["default", "cost:low"],
                },
                "model_info": {"id": "cost-low-1"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["default", "cost:low"],
                },
                "model_info": {"id": "cost-low-2"},
            },
        ],
        enable_tag_filtering=True,
    )


def _cool_down(router: litellm.Router, *model_ids: str) -> None:
    for model_id in model_ids:
        router.cooldown_cache.add_deployment_to_cooldown(
            model_id=model_id, original_exception=RuntimeError("unavailable"), exception_status=500, cooldown_time=60
        )


@pytest.mark.asyncio()
async def test_cooled_tag_probe_does_not_mutate_the_policy_bucket():
    router: Final = _quality_high_cost_low_router()
    _cool_down(router, "quality-high-1", "quality-high-2", "cost-low-1", "cost-low-2")
    metadata: Final = {"tags": ["quality:high"], "inherited_tags": []}

    with pytest.raises(RouterRateLimitError) as exc_info:
        await router.async_get_available_deployment(
            model="gpt-4",
            request_kwargs={"metadata": metadata, "litellm_metadata": {"user_api_key_user_id": "auth-user"}},
            messages=[{"role": "user", "content": "hello"}],
        )

    assert metadata == {"tags": ["quality:high"], "inherited_tags": []}
    assert exc_info.value.cooldown_deployments is not None
    assert {deployment["model_id"] for deployment in exc_info.value.cooldown_deployments} == {
        "quality-high-1",
        "quality-high-2",
    }


def _sync_call_on_cooled_group(router: litellm.Router, call: str, metadata: dict[str, list[str]]) -> object:
    messages: Final = [{"role": "user", "content": "hello"}]
    match call:
        case "completion":
            return router.completion("gpt-4", messages, metadata=metadata, mock_response="hi")
        case "completion_with_retries":
            return router.completion("gpt-4", messages, metadata=metadata, mock_response="hi", num_retries=1)
        case "embedding":
            return router.embedding("gpt-4", ["hello"], metadata=metadata, mock_response=[0.1])
        case _:
            return router.get_available_deployment(
                model="gpt-4", request_kwargs={"metadata": metadata}, messages=messages
            )


@pytest.mark.parametrize("call", ("completion", "completion_with_retries", "embedding", "get_available_deployment"))
def test_sync_rate_limit_error_names_only_the_cooled_deployments_the_tags_route_to(call: str) -> None:
    router: Final = _quality_high_cost_low_router()
    _cool_down(router, "quality-high-1", "quality-high-2", "cost-low-1", "cost-low-2")

    with pytest.raises(RouterRateLimitError) as exc_info:
        _sync_call_on_cooled_group(router, call, {"tags": ["quality:high"]})

    assert exc_info.value.cooldown_deployments is not None
    assert {deployment["model_id"] for deployment in exc_info.value.cooldown_deployments} == {
        "quality-high-1",
        "quality-high-2",
    }


@pytest.mark.asyncio()
async def test_modern_route_keeps_header_regex_metadata_separate_from_provider_metadata():
    from tests.unit.router_strategy.test_router_tag_regex_routing import ALL_DEPLOYMENTS

    router: Final = litellm.Router(model_list=ALL_DEPLOYMENTS, enable_tag_filtering=True)
    deployment: Final = await router.async_get_available_deployment(
        model="claude-sonnet",
        request_kwargs={
            "metadata": {"user_id": "provider-user", "tags": ["wrong"], "inherited_tags": ["wrong"]},
            "litellm_metadata": {"user_agent": "claude-code/1.2.3", "inherited_tags": []},
        },
        messages=[{"role": "user", "content": "hello"}],
    )

    assert deployment["model_info"]["id"] == "claude-code-deployment"


@pytest.mark.asyncio()
async def test_plain_tag_exhaustion_with_universal_default_tag_raises_by_default():
    # Every deployment in the group is tagged "default" (a legitimate cross-cutting
    # safety-net pattern), so default_deployments is never empty on its own. With
    # the quality:high deployments unhealthy, a request asking for quality:high
    # must still hard-fail, not silently get served by a cost:low deployment just
    # because it happens to also carry "default".
    router = _quality_high_cost_low_router()
    _cool_down(router, "quality-high-1", "quality-high-2")

    with pytest.raises(Exception, match="Not allowed to access model due to tags configuration\\.") as exc_info:
        await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["quality:high"]},
            mock_response="hi",
        )

    from litellm.types.router import RouterErrors

    assert RouterErrors.no_deployments_with_tag_routing.value in str(exc_info.value)


@pytest.mark.asyncio()
async def test_plain_tag_exhaustion_with_universal_default_tag_falls_open_when_allowed():
    router = _quality_high_cost_low_router()
    for deployment in router.model_list:
        deployment["model_info"]["allow_fail_open"] = True

    _cool_down(router, "quality-high-1", "quality-high-2")

    response = await router.acompletion(
        model="gpt-4",
        messages=[{"role": "user", "content": "hi"}],
        metadata={"tags": ["quality:high"]},
        mock_response="hi",
    )

    assert response._hidden_params["model_id"] in ("cost-low-1", "cost-low-2")


@pytest.mark.asyncio()
async def test_plain_tag_unknown_to_group_still_falls_back_silently_unconditionally():
    # A tag that no deployment in this group has ever carried (foreign to this
    # group entirely, e.g. an attribution tag meant for an unrelated mechanism
    # sharing the same request-tags list) must keep falling back to the
    # "default"-tagged pool unconditionally, exactly like today, regardless of
    # allow_fail_open. Only a tag that IS part of this group's real vocabulary
    # triggers the new hard-fail/fail-open gate.
    router = _quality_high_cost_low_router()

    for _ in range(5):
        response = await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["llm-preference-include:some-unrelated-mechanism"]},
            mock_response="hi",
        )
        assert response._hidden_params["model_id"] in (
            "quality-high-1",
            "quality-high-2",
            "cost-low-1",
            "cost-low-2",
        )


def test_tag_known_to_group_true_for_real_tag():
    from litellm.router_strategy.tag_based_routing import _tag_known_to_group

    router = _quality_high_cost_low_router()
    assert _tag_known_to_group(router._core_ctx, "gpt-4", ["quality:high"], frozenset()) is True


def test_tag_known_to_group_false_for_foreign_tag():
    from litellm.router_strategy.tag_based_routing import _tag_known_to_group

    router = _quality_high_cost_low_router()
    assert _tag_known_to_group(router._core_ctx, "gpt-4", ["llm-preference-include:unrelated"], frozenset()) is False


def test_inherited_constraint_sets_none_when_inherited_tags_absent():
    from litellm.router_strategy.tag_based_routing import _inherited_constraint_sets

    assert _inherited_constraint_sets(None, "") == (None, None)


def test_inherited_constraint_sets_splits_required_and_excluded():
    from litellm.router_strategy.tag_based_routing import _inherited_constraint_sets

    inherited_required_set, inherited_excluded_set = _inherited_constraint_sets(
        ["&region:eu", "!region:us", "plain"], ""
    )
    assert inherited_required_set == frozenset({"region:eu"})
    assert inherited_excluded_set == frozenset({"region:us"})


def test_inherited_constraint_sets_none_for_non_sequence_value():
    from litellm.router_strategy.tag_based_routing import _inherited_constraint_sets

    # A malformed/unexpected inherited_tags value (anything but a list/tuple) must
    # be treated the same as "no origin information", never as "nothing is
    # inherited" -- the two are not interchangeable, see _trusted_only_pool.
    assert _inherited_constraint_sets("not-a-sequence", "") == (None, None)


def test_trusted_only_pool_discards_everything_when_inherited_sets_are_none():
    from litellm.router_strategy.tag_based_routing import _trusted_only_pool

    deployments = ({"litellm_params": {"tags": ["region:us"]}},)
    # No origin info at all -> reproduce the pre-provenance unconditional
    # fall-open: the trusted-only pool ignores excluded_set/required_set entirely.
    assert (
        _trusted_only_pool(deployments, frozenset({"region:eu"}), frozenset({"region:apac"}), None, None) == deployments
    )


def test_trusted_only_pool_keeps_constraint_backed_by_inherited_tags():
    from litellm.router_strategy.tag_based_routing import _trusted_only_pool

    eu = {"litellm_params": {"tags": ["region:eu"]}}
    us = {"litellm_params": {"tags": ["region:us"]}}
    # required_set={"region:eu"} IS in inherited_required_set -> protected, kept.
    result = _trusted_only_pool((eu, us), frozenset(), frozenset({"region:eu"}), frozenset(), frozenset({"region:eu"}))
    assert result == (eu,)


def test_trusted_only_pool_discards_a_value_with_no_inherited_backing_even_if_the_caller_also_sent_it():
    # Regression for the value-collision bypass Greptile and veria-ai both
    # flagged: a value with zero inherited backing is discardable even when it
    # happens to be the exact value the caller submitted -- there is nothing here
    # to distinguish "caller-only" from "caller happened to guess a real policy
    # value" at this function's level, which is exactly why protection must be
    # keyed off presence in inherited_required_set, never absence from a
    # caller-supplied set (see the router-level regression below for the full
    # bypass this replaces).
    from litellm.router_strategy.tag_based_routing import _trusted_only_pool

    eu = {"litellm_params": {"tags": ["region:eu"]}}
    us = {"litellm_params": {"tags": ["region:us"]}}
    result = _trusted_only_pool((eu, us), frozenset(), frozenset({"region:eu"}), frozenset(), frozenset())
    assert result == (eu, us)


def _eu_region_router():
    # eu-1 deliberately carries no "default" tag, and us-default is the only
    # "default"-tagged deployment -- this keeps _default_tagged_pool's outcome a
    # single, deterministic deployment id in every scenario below, regardless of
    # which of the two candidate pools (trusted-only vs fully-unconstrained) a
    # given code path resolves to.
    return litellm.Router(
        model_list=[
            {
                "model_name": "chat",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["region:eu"],
                },
                "model_info": {"id": "eu-1", "allow_fail_open": True},
            },
            {
                "model_name": "chat",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                    "tags": ["region:us", "default"],
                },
                "model_info": {"id": "us-default", "allow_fail_open": True},
            },
        ],
        enable_tag_filtering=True,
    )


@pytest.mark.asyncio()
async def test_allow_fail_open_preserves_inherited_constraint_when_caller_tag_causes_exhaustion():
    # &region:eu simulates a key/team-inherited hard requirement, captured in
    # inherited_tags (a snapshot taken before the caller's own tags are merged
    # in); !region:eu simulates the caller's own tag. Combined they exhaust the
    # pool (nothing can both carry and not carry region:eu), but allow_fail_open
    # must fall back to what still satisfies the inherited requirement, not the
    # fully-unconstrained default pool (us-default), and not raise either.
    router = _eu_region_router()

    response = await router.acompletion(
        model="chat",
        messages=[{"role": "user", "content": "hi"}],
        metadata={
            "tags": ["&region:eu", "!region:eu"],
            "inherited_tags": ["&region:eu"],
            "caller_tags": ["!region:eu"],
        },
        mock_response="hi",
    )

    assert response._hidden_params["model_id"] == "eu-1"


@pytest.mark.asyncio()
async def test_allow_fail_open_stays_protected_when_caller_duplicates_the_inherited_tag():
    # Regression for the value-collision bypass Greptile and veria-ai both
    # flagged: a caller who resubmits the exact value of an inherited "&" tag
    # (here alongside a conflicting "!" for the same value) must not be able to
    # strip that value's protection just because it now also appears in
    # caller_tags. Protection is keyed off presence in inherited_tags, not
    # absence from caller_tags -- if it were the latter, subtracting
    # caller_required_set={"region:eu"} from required_set would zero out the
    # inherited requirement entirely and this would incorrectly resolve to
    # us-default instead of eu-1.
    router = _eu_region_router()

    response = await router.acompletion(
        model="chat",
        messages=[{"role": "user", "content": "hi"}],
        metadata={
            "tags": ["&region:eu", "!region:eu"],
            "inherited_tags": ["&region:eu"],
            "caller_tags": ["&region:eu", "!region:eu"],
        },
        mock_response="hi",
    )

    assert response._hidden_params["model_id"] == "eu-1"


@pytest.mark.asyncio()
async def test_allow_fail_open_raises_when_inherited_constraint_alone_is_unsatisfiable():
    # Both region:eu and region:us are known to the group (so the unknown-tag
    # masking guard does not apply), but no single deployment carries both, and
    # inherited_tags confirms the entire required-AND set traces back to policy.
    # allow_fail_open must not paper over an inherited requirement that is
    # unsatisfiable on its own; it should raise exactly as it would with
    # allow_fail_open unset.
    router = _eu_region_router()

    with pytest.raises(Exception, match="Not allowed to access model due to tags configuration\\.") as exc_info:
        await router.acompletion(
            model="chat",
            messages=[{"role": "user", "content": "hi"}],
            metadata={
                "tags": ["&region:eu", "&region:us"],
                "inherited_tags": ["&region:eu", "&region:us"],
                "caller_tags": [],
            },
            mock_response="hi",
        )

    from litellm.types.router import RouterErrors

    assert RouterErrors.no_deployments_with_tag_routing.value in str(exc_info.value)


@pytest.mark.asyncio()
async def test_allow_fail_open_unconditional_discard_when_inherited_tags_key_absent():
    # No "inherited_tags" key at all (e.g. a direct SDK Router call that never
    # went through the proxy's litellm_pre_call_utils.py) must reproduce the exact
    # pre-provenance behavior: unconditional fall-open to the default pool, even
    # though region:eu here would otherwise look like an inherited requirement.
    router = _eu_region_router()

    response = await router.acompletion(
        model="chat",
        messages=[{"role": "user", "content": "hi"}],
        metadata={"tags": ["&region:eu", "!region:eu"]},
        mock_response="hi",
    )

    assert response._hidden_params["model_id"] == "us-default"


# --- tag_routing_prefix must be configurable through every settings-update
# path the router already supports for its sibling enable_tag_filtering, not
# just the config.yaml constructor argument ---


def test_router_update_settings_applies_tag_routing_prefix():
    # Regression: tag_routing_prefix was missing from Router.update_settings's
    # _allowed_settings, so an operator configuring it via the DB-backed
    # router_settings path (proxy_server.py's _add_router_settings_from_db_config,
    # which calls update_settings directly) had the value silently ignored.
    router = litellm.Router(model_list=[{"model_name": "x", "litellm_params": {"model": "openai/gpt-4o-mini"}}])
    assert router.tag_routing_prefix == ""

    router.update_settings(tag_routing_prefix="route:")

    assert router.tag_routing_prefix == "route:"


def test_router_get_settings_includes_tag_routing_prefix():
    router = litellm.Router(model_list=[{"model_name": "x", "litellm_params": {"model": "openai/gpt-4o-mini"}}])
    router.update_settings(tag_routing_prefix="route:")

    assert router.get_settings()["tag_routing_prefix"] == "route:"


def test_update_router_config_schema_includes_tag_routing_prefix():
    # The Admin UI's POST /config/update path validates through
    # UpdateRouterConfig before calling update_settings; a field missing here
    # causes model_dump(exclude_none=True) to silently drop it before
    # update_settings is ever called -- the same bug shape LIT-3152 fixed for
    # retry_policy (see tests/unit/test_router_retry_policy_update.py).
    from litellm.types.router import UpdateRouterConfig

    config = UpdateRouterConfig(tag_routing_prefix="route:")
    assert config.model_dump(exclude_none=True)["tag_routing_prefix"] == "route:"


# --- issue #36621: the request tags that selected a tagged pre-routing strategy
# (e.g. an auto_router marker) are consumed by that selection and must not
# re-apply to the routed tier's model group; key/team-inherited constraints
# must keep applying there ---


class _RewriteToTierStrategy:
    def __init__(self, rewrite_to: str):
        self.rewrite_to = rewrite_to

    async def async_pre_routing_hook(
        self, model, request_kwargs, messages=None, input=None, specific_deployment=False, call_type=None
    ):
        from litellm.types.router import PreRoutingHookResponse

        return PreRoutingHookResponse(model=self.rewrite_to, messages=messages)


def _tagged_marker_router(tier_tags=None):
    from litellm.types.router import TaggedPreRoutingStrategy

    tier_params = {"model": "gemini/gemini-3.6-flash"}
    if tier_tags is not None:
        tier_params["tags"] = tier_tags
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt4o",
                "litellm_params": {"model": "openai/gpt-4o"},
                "model_info": {"id": "plain-gpt4o"},
            },
            {
                "model_name": "gemini-flash",
                "litellm_params": tier_params,
                "model_info": {"id": "tier-gemini-flash"},
            },
        ],
        enable_tag_filtering=True,
        num_retries=0,
    )
    router.auto_routers = {
        "gpt4o": [TaggedPreRoutingStrategy(tags=("route",), strategy=_RewriteToTierStrategy("gemini-flash"))]
    }
    return router


@pytest.mark.asyncio()
async def test_router_selecting_tag_is_not_reapplied_to_the_routed_tier():
    # The exact request the auto-router exists to serve: tags=["route"] selects
    # the tagged marker, the strategy rewrites to gemini-flash, and the untagged
    # tier deployment must serve it instead of 401ing on the already-spent tag.
    router = _tagged_marker_router()

    response = await router.acompletion(
        model="gpt4o",
        messages=[{"role": "user", "content": "What is the capital of France?"}],
        metadata={"tags": ["route"], "inherited_tags": []},
        mock_response="Paris",
    )

    assert response._hidden_params["model_id"] == "tier-gemini-flash"


@pytest.mark.asyncio()
@pytest.mark.parametrize("shadowed", [False, True])
async def test_router_selecting_tag_is_consumed_on_litellm_metadata_shaped_requests(shadowed: bool):
    # /v1/messages (and other litellm_metadata endpoints) store proxy metadata,
    # including x-litellm-tags header tags, under "litellm_metadata"; consumption
    # must read and stamp that same bucket instead of only "metadata".
    router = _tagged_marker_router()

    deployment = await router.async_get_available_deployment(
        model="gpt4o",
        request_kwargs=(
            {
                "metadata": {"tags": ["route"], "inherited_tags": []},
                "litellm_metadata": {"user_api_key_user_id": "auth-user"},
            }
            if shadowed
            else {"litellm_metadata": {"tags": ["route"], "inherited_tags": []}}
        ),
        messages=[{"role": "user", "content": "What is the capital of France?"}],
    )

    assert deployment["model_info"]["id"] == "tier-gemini-flash"


@pytest.mark.asyncio()
async def test_tagged_request_direct_to_plain_group_still_rejected():
    # Sent straight to the tier, no router selection consumed the tag, so strict
    # tag filtering must reject exactly as before.
    router = _tagged_marker_router()

    with pytest.raises(Exception, match="Not allowed to access model due to tags configuration\\.") as exc_info:
        await router.acompletion(
            model="gemini-flash",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["route"], "inherited_tags": []},
            mock_response="hi",
        )

    from litellm.types.router import RouterErrors

    assert RouterErrors.no_deployments_with_tag_routing.value in str(exc_info.value)


@pytest.mark.asyncio()
async def test_caller_forged_consumption_stamp_is_neutralized_by_the_hook():
    # A caller pre-loading the stamp in metadata must not unlock a plain group:
    # the pre-routing hook writes-or-clears the stamp on every attempt, and this
    # group has no registered strategy, so the forged value is cleared before
    # tag filtering runs.
    router = _tagged_marker_router()

    with pytest.raises(Exception, match="Not allowed to access model due to tags configuration\\.") as exc_info:
        await router.acompletion(
            model="gemini-flash",
            messages=[{"role": "user", "content": "hi"}],
            metadata={
                "tags": ["route"],
                "inherited_tags": [],
                "_consumed_request_tags": {"model_group": "gemini-flash", "tags": ["route"]},
            },
            mock_response="hi",
        )

    from litellm.types.router import RouterErrors

    assert RouterErrors.no_deployments_with_tag_routing.value in str(exc_info.value)


@pytest.mark.asyncio()
async def test_inherited_constraint_still_applies_to_the_routed_tier():
    # &region:eu comes from key/team policy (present in inherited_tags):
    # consuming the router-selecting "route" tag must not also discard the
    # inherited requirement, so a tier without the tag still raises...
    with pytest.raises(Exception, match="Not allowed to access model due to tags configuration\\.") as exc_info:
        await _tagged_marker_router().acompletion(
            model="gpt4o",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"tags": ["route", "&region:eu"], "inherited_tags": ["&region:eu"]},
            mock_response="hi",
        )

    from litellm.types.router import RouterErrors

    assert RouterErrors.no_deployments_with_tag_routing.value in str(exc_info.value)

    # ...and a tier carrying it serves the request even though it lacks "route".
    response = await _tagged_marker_router(tier_tags=["region:eu"]).acompletion(
        model="gpt4o",
        messages=[{"role": "user", "content": "hi"}],
        metadata={"tags": ["route", "&region:eu"], "inherited_tags": ["&region:eu"]},
        mock_response="hi",
    )

    assert response._hidden_params["model_id"] == "tier-gemini-flash"


def test_request_tags_after_router_consumption_scopes_to_the_stamped_group():
    from litellm.constants import CONSUMED_REQUEST_TAGS_METADATA_KEY
    from litellm.router_strategy.tag_based_routing import _request_tags_after_router_consumption
    from litellm.types.router import ConsumedRequestTagsStamp

    metadata = {
        "tags": ["route", "&region:eu"],
        "inherited_tags": ["&region:eu"],
        CONSUMED_REQUEST_TAGS_METADATA_KEY: ConsumedRequestTagsStamp(model_group="gemini-flash", tags=("route",)),
    }
    assert _request_tags_after_router_consumption(metadata, "gemini-flash") == ("&region:eu",)
    assert _request_tags_after_router_consumption(metadata, "other-group") == ["route", "&region:eu"]


def test_request_tags_after_router_consumption_drops_only_the_consumed_tags():
    from litellm.constants import CONSUMED_REQUEST_TAGS_METADATA_KEY
    from litellm.router_strategy.tag_based_routing import _request_tags_after_router_consumption
    from litellm.types.router import ConsumedRequestTagsStamp

    fully_consumed = {
        "tags": ["route"],
        CONSUMED_REQUEST_TAGS_METADATA_KEY: ConsumedRequestTagsStamp(model_group="gemini-flash", tags=("route",)),
    }
    assert _request_tags_after_router_consumption(fully_consumed, "gemini-flash") is None

    partially_consumed = {
        "tags": ["route", "deploy:us"],
        "inherited_tags": [],
        CONSUMED_REQUEST_TAGS_METADATA_KEY: ConsumedRequestTagsStamp(model_group="gemini-flash", tags=("route",)),
    }
    assert _request_tags_after_router_consumption(partially_consumed, "gemini-flash") == ("deploy:us",)


def test_request_tags_after_router_consumption_ignores_tags_merged_from_prior_deployments():
    from litellm.constants import CONSUMED_REQUEST_TAGS_METADATA_KEY, ROUTING_REQUEST_TAGS_METADATA_KEY
    from litellm.router_strategy.tag_based_routing import _request_tags_after_router_consumption
    from litellm.types.router import ConsumedRequestTagsStamp

    metadata = {
        "tags": ["route", "&region:eu", "free"],
        ROUTING_REQUEST_TAGS_METADATA_KEY: ("route", "&region:eu"),
        "inherited_tags": ["&region:eu"],
        CONSUMED_REQUEST_TAGS_METADATA_KEY: ConsumedRequestTagsStamp(model_group="gemini-flash", tags=("route",)),
    }
    assert _request_tags_after_router_consumption(metadata, "gemini-flash") == ("&region:eu",)
    assert _request_tags_after_router_consumption(metadata, "other-group") == ["route", "&region:eu"]


@pytest.mark.asyncio()
async def test_non_router_tags_still_pick_the_matching_tier_deployment():
    # tags=["route", "deploy:us"]: "route" picks the router and is spent there,
    # but "deploy:us" must keep constraining deployment choice inside the routed
    # group instead of being dropped with it.
    from litellm.types.router import TaggedPreRoutingStrategy

    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt4o",
                "litellm_params": {"model": "openai/gpt-4o"},
                "model_info": {"id": "plain-gpt4o"},
            },
            {
                "model_name": "gemini-flash",
                "litellm_params": {"model": "gemini/gemini-3.6-flash", "tags": ["deploy:us"]},
                "model_info": {"id": "tier-gemini-flash-us"},
            },
            {
                "model_name": "gemini-flash",
                "litellm_params": {"model": "gemini/gemini-3.6-flash", "tags": ["deploy:eu"]},
                "model_info": {"id": "tier-gemini-flash-eu"},
            },
        ],
        enable_tag_filtering=True,
    )
    router.auto_routers = {
        "gpt4o": [TaggedPreRoutingStrategy(tags=("route",), strategy=_RewriteToTierStrategy("gemini-flash"))]
    }

    response = await router.acompletion(
        model="gpt4o",
        messages=[{"role": "user", "content": "hi"}],
        metadata={"tags": ["route", "deploy:us"], "inherited_tags": []},
        mock_response="hi",
    )

    assert response._hidden_params["model_id"] == "tier-gemini-flash-us"


def _chat_completions_request_mock():
    from unittest.mock import MagicMock

    from fastapi import Request

    request_mock = MagicMock(spec=Request)
    request_mock.url = MagicMock()
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"
    return request_mock


def _team_a_and_default_router():
    return litellm.Router(
        model_list=[
            {
                "model_name": "gpt-5.4-mini",
                "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "mock", "tags": ["team-a"]},
                "model_info": {"id": "team-a-deployment"},
            },
            {
                "model_name": "gpt-5.4-mini",
                "litellm_params": {"model": "openai/gpt-5.4-nano", "api_key": "mock", "tags": ["default"]},
                "model_info": {"id": "default-deployment"},
            },
        ],
        enable_tag_filtering=True,
    )


@pytest.mark.asyncio()
@pytest.mark.parametrize(
    "team_metadata,body_extra",
    [
        ({"tags": ["team-a"]}, {}),
        ({}, {"tags": ["team-a"]}),
    ],
    ids=["team-tags", "body-tags"],
)
async def test_chat_request_carrying_litellm_metadata_still_routes_on_proxy_merged_tags(team_metadata, body_extra):
    from unittest.mock import MagicMock

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    router = _team_a_and_default_router()
    data = {
        "model": "gpt-5.4-mini",
        "messages": [{"role": "user", "content": "hi"}],
        "litellm_metadata": {"trace_id": "abc"},
        **body_extra,
    }

    request_kwargs = await add_litellm_data_to_request(
        data=data,
        request=_chat_completions_request_mock(),
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key", metadata={}, team_metadata=team_metadata),
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )
    deployment = await router.async_get_available_deployment(
        model="gpt-5.4-mini",
        request_kwargs=request_kwargs,
        messages=request_kwargs["messages"],
    )

    assert deployment["model_info"]["id"] == "team-a-deployment"


def _baggage_mapped_metadata(client_tags: list[str], inherited_tags: list[str]) -> dict:
    from types import SimpleNamespace
    from typing import cast

    from fastapi import Request

    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup

    request = cast(Request, SimpleNamespace(state=SimpleNamespace(litellm_baggage_mapped_tags=("usecase:a",))))
    data = {"metadata": {"tags": client_tags, "inherited_tags": inherited_tags}}
    LiteLLMProxyRequestSetup.apply_authenticated_baggage_tags(request, data)
    return data["metadata"]


@pytest.mark.asyncio()
@pytest.mark.parametrize(
    "client_tags,inherited_tags,expected_model_id",
    [
        ([], [], "default-deployment"),
        (["usecase:a"], [], "usecase-deployment"),
        ([], ["usecase:a"], "usecase-deployment"),
    ],
)
async def test_baggage_mapped_tags_classify_spend_without_selecting_deployments(
    client_tags, inherited_tags, expected_model_id
):
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {"model": "gpt-4o", "tags": ["usecase:a"]},
                "model_info": {"id": "usecase-deployment"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {"model": "gpt-4o-mini", "tags": ["default"]},
                "model_info": {"id": "default-deployment"},
            },
        ],
        enable_tag_filtering=True,
    )
    metadata = _baggage_mapped_metadata(client_tags, inherited_tags)
    assert "usecase:a" in metadata["tags"]
    for _ in range(5):
        response = await router.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "hi"}],
            metadata=dict(metadata),
            mock_response="hi",
        )
        assert response._hidden_params["model_id"] == expected_model_id


@pytest.mark.asyncio()
@pytest.mark.parametrize(
    "client_tags,inherited_tags,expected_model_id",
    [
        ([], [], "tier-b"),
        (["usecase:a"], [], "tier-a"),
        ([], ["usecase:a"], "tier-a"),
    ],
)
async def test_baggage_mapped_tags_never_select_a_tagged_pre_routing_strategy(
    client_tags, inherited_tags, expected_model_id
):
    from litellm.types.router import TaggedPreRoutingStrategy

    router = litellm.Router(
        model_list=[
            {
                "model_name": "smart",
                "litellm_params": {"model": "openai/gpt-4o"},
                "model_info": {"id": "plain-smart"},
            },
            {
                "model_name": "tier-a",
                "litellm_params": {"model": "openai/gpt-4o"},
                "model_info": {"id": "tier-a"},
            },
            {
                "model_name": "tier-b",
                "litellm_params": {"model": "openai/gpt-4o-mini"},
                "model_info": {"id": "tier-b"},
            },
        ],
        num_retries=0,
    )
    router.auto_routers = {
        "smart": [
            TaggedPreRoutingStrategy(tags=("usecase:b",), strategy=_RewriteToTierStrategy("tier-b")),
            TaggedPreRoutingStrategy(tags=("usecase:a",), strategy=_RewriteToTierStrategy("tier-a")),
        ]
    }
    metadata = _baggage_mapped_metadata(client_tags, inherited_tags)
    assert "usecase:a" in metadata["tags"]

    response = await router.acompletion(
        model="smart",
        messages=[{"role": "user", "content": "hi"}],
        metadata=dict(metadata),
        mock_response="hi",
    )

    assert response._hidden_params["model_id"] == expected_model_id


def _tag_router(model_list: list[dict[str, object]], tag_routing_prefix: str = "route:") -> litellm.Router:
    return litellm.Router(model_list=model_list, enable_tag_filtering=True, tag_routing_prefix=tag_routing_prefix)


def _deployment(model_id: str, tags: list[str]) -> dict[str, object]:
    return {
        "model_name": "chat",
        "litellm_params": {
            "model": "gpt-4o",
            "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
            **({"tags": tags} if tags else {}),
        },
        "model_info": {"id": model_id},
    }


async def _routed_to(router: litellm.Router, metadata: dict[str, object]) -> str:
    response: Final = await router.acompletion(
        model="chat", messages=[{"role": "user", "content": "hi"}], metadata=metadata, mock_response="hi"
    )
    return response._hidden_params["model_id"]


async def _pool(router: litellm.Router, metadata: dict[str, object]) -> frozenset[str]:
    request_deployments: Final = router.get_model_list(model_name="chat")
    deployments: Final = await get_deployments_for_tag(
        ctx=router._core_ctx,
        model="chat",
        healthy_deployments=request_deployments,
        request_deployments=request_deployments,
        request_kwargs={"metadata": metadata},
    )
    return frozenset(deployment["model_info"]["id"] for deployment in deployments)


@pytest.mark.asyncio()
@pytest.mark.parametrize("tags", [["user_id:234"], ["&region:nowhere"]])
async def test_tag_routing_prefix_ignores_unprefixed_caller_tags_on_an_untagged_group(tags):
    router = _tag_router([_deployment("untagged", [])])

    assert await _routed_to(router, {"tags": tags}) == "untagged"


@pytest.mark.asyncio()
@pytest.mark.parametrize("tags", [["region:eu"], ["!region:eu"], ["&region:eu"], ["user_id:234"]])
async def test_tag_routing_prefix_ignores_unprefixed_caller_tags_on_a_tagged_group(tags):
    router = _tag_router([_deployment("eu-1", ["region:eu"]), _deployment("us-1", ["region:us"])])

    assert await _pool(router, {"tags": tags}) == {"eu-1", "us-1"}


@pytest.mark.asyncio()
@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        ({"tags": ["user_id:234", "route:region:us"]}, "us-1"),
        ({"tags": ["route:region:eu", "!region:eu"]}, "eu-1"),
        ({"tags": ["&region:eu", "user_id:234"], "inherited_tags": ["&region:eu"]}, "eu-1"),
        ({"tags": ["!region:eu", "user_id:234"], "inherited_tags": ["!region:eu"]}, "us-1"),
        ({"tags": ["user_id:234", "region:us"], "inherited_tags": ["region:us"]}, "us-1"),
    ],
    ids=["prefixed-caller-tag", "unprefixed-twin-ignored", "policy-require", "policy-exclude", "policy-positive"],
)
async def test_tag_routing_prefix_routes_on_prefixed_and_policy_tags(metadata, expected):
    router = _tag_router([_deployment("eu-1", ["region:eu"]), _deployment("us-1", ["region:us"])])

    assert await _pool(router, metadata) == {expected}


@pytest.mark.asyncio()
async def test_tag_routing_prefix_caller_cannot_route_around_a_policy_requirement():
    router = _tag_router([_deployment("eu-1", ["region:eu"]), _deployment("us-1", ["region:us"])])

    with pytest.raises(ValueError, match=RouterErrors.no_deployments_with_tag_routing.value):
        await _routed_to(router, {"tags": ["&region:eu", "route:region:us"], "inherited_tags": ["&region:eu"]})


@pytest.mark.asyncio()
async def test_without_tag_routing_prefix_an_unknown_caller_tag_still_refuses_an_untagged_group():
    router = _tag_router([_deployment("untagged", [])], tag_routing_prefix="")

    with pytest.raises(ValueError, match=RouterErrors.no_deployments_with_tag_routing.value):
        await _routed_to(router, {"tags": ["user_id:234"]})


@pytest.mark.asyncio()
@pytest.mark.parametrize(("tags", "expected"), [(["region:eu"], {"eu-1"}), (["!region:eu"], {"us-1"})])
async def test_without_tag_routing_prefix_unprefixed_caller_tags_still_route(tags, expected):
    router = _tag_router(
        [_deployment("eu-1", ["region:eu"]), _deployment("us-1", ["region:us"])], tag_routing_prefix=""
    )

    assert await _pool(router, {"tags": tags}) == expected


def test_litellm_provisioned_tags_are_not_routing_tags() -> None:
    from litellm.router_strategy.tag_based_routing import get_routing_tags_from_request_kwargs

    request_kwargs: Final = {
        "metadata": {"tags": ["region-b", "LITELLM_AI_TOOL:cursor:team:platform", "litellm:ai-tool:cursor"]}
    }

    assert tuple(get_routing_tags_from_request_kwargs(request_kwargs)) == ("region-b",)
