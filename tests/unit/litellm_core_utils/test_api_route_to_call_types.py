"""
Tests for route -> CallTypes resolution (api_route_to_call_types).

Regression coverage for the guardrail route table bugs:
- placeholder segments with a literal suffix ({model}:generateContent) never matched
- the /v1beta generateContent routes were missing from the table
- /llm_passthrough listed the sync call type first, resolving consumers that
  take call_types[0] to a handler-less type
"""

import re
from typing import Final

import pytest

from litellm.litellm_core_utils.api_route_to_call_types import (
    get_call_types_for_route,
)
from litellm.types.utils import API_ROUTE_TO_CALL_TYPES, CallTypes


class TestGenerateContentRouteResolution:
    def test_bare_generate_content_route_resolves(self):
        call_types = get_call_types_for_route("/models/gemini-2.5-flash:generateContent")
        assert call_types is not None
        assert list(call_types) == [CallTypes.agenerate_content, CallTypes.generate_content]

    def test_v1beta_generate_content_route_resolves(self):
        call_types = get_call_types_for_route("/v1beta/models/gemini-2.5-flash:generateContent")
        assert call_types is not None
        assert list(call_types) == [CallTypes.agenerate_content, CallTypes.generate_content]

    def test_bare_stream_generate_content_route_resolves(self):
        call_types = get_call_types_for_route("/models/gemini-2.5-flash:streamGenerateContent")
        assert call_types is not None
        assert list(call_types) == [
            CallTypes.agenerate_content_stream,
            CallTypes.generate_content_stream,
        ]

    def test_v1beta_stream_generate_content_route_resolves(self):
        call_types = get_call_types_for_route("/v1beta/models/gemini-2.5-flash:streamGenerateContent")
        assert call_types is not None
        assert list(call_types) == [
            CallTypes.agenerate_content_stream,
            CallTypes.generate_content_stream,
        ]

    @pytest.mark.parametrize(
        "route, expected",
        [
            ("/v1/models/gemini-2.5-flash:generateContent", [CallTypes.agenerate_content, CallTypes.generate_content]),
            (
                "/v1/models/gemini/gemini-2.5-flash:streamGenerateContent",
                [CallTypes.agenerate_content_stream, CallTypes.generate_content_stream],
            ),
        ],
    )
    def test_v1_generate_content_routes_resolve_like_v1beta(self, route, expected):
        assert list(get_call_types_for_route(route) or ()) == expected

    def test_slash_containing_model_name_resolves(self):
        call_types = get_call_types_for_route("/v1beta/models/gemini/gemini-2.5-flash:generateContent")
        assert call_types is not None
        assert list(call_types) == [CallTypes.agenerate_content, CallTypes.generate_content]

    def test_empty_model_name_resolves_like_the_router(self):
        for route in ("/models/:generateContent", "/v1beta/models/:generateContent"):
            call_types = get_call_types_for_route(route)
            assert call_types is not None
            assert list(call_types) == [CallTypes.agenerate_content, CallTypes.generate_content]

    def test_unrelated_model_action_does_not_match(self):
        assert get_call_types_for_route("/models/gemini-2.5-flash:countTokens") is None


class TestPassthroughRouteOrdering:
    def test_llm_passthrough_lists_async_call_type_first(self):
        call_types = get_call_types_for_route("/llm_passthrough")
        assert call_types is not None
        assert list(call_types) == [
            CallTypes.allm_passthrough_route,
            CallTypes.llm_passthrough_route,
        ]

    def test_v1_llm_passthrough_lists_async_call_type_first(self):
        call_types = get_call_types_for_route("/v1/llm_passthrough")
        assert call_types is not None
        assert list(call_types) == [
            CallTypes.allm_passthrough_route,
            CallTypes.llm_passthrough_route,
        ]


class TestFirstCallTypeHasTranslationHandler:
    def test_first_call_type_is_translatable_whenever_any_is(self):
        """
        Consumers (unified guardrail post-call and streaming resolution) take
        call_types[0]. A route whose first call type lacks a guardrail
        translation handler while a later one has it silently skips guardrail
        scanning, so the table must list a handler-backed call type first.
        """
        from litellm.llms import load_guardrail_translation_mappings

        mappings = load_guardrail_translation_mappings()
        misordered = {
            route: [call_type.value for call_type in call_types]
            for route, call_types in API_ROUTE_TO_CALL_TYPES.items()
            if call_types
            and call_types[0] not in mappings
            and any(call_type in mappings for call_type in call_types)
        }
        assert misordered == {}


class TestExistingRouteResolutionUnchanged:
    def test_exact_route_still_resolves(self):
        call_types = get_call_types_for_route("/chat/completions")
        assert call_types is not None
        assert CallTypes.acompletion in call_types

    def test_single_segment_placeholder_still_resolves(self):
        call_types = get_call_types_for_route("/a2a/my-agent/message/send")
        assert call_types is not None
        assert list(call_types) == [CallTypes.asend_message, CallTypes.send_message]

    def test_single_segment_placeholder_message_stream_resolves(self):
        call_types: Final = get_call_types_for_route("/a2a/my-agent/message/stream")
        assert call_types is not None
        assert list(call_types) == [CallTypes.asend_message, CallTypes.send_message]

    def test_v1_single_segment_placeholder_message_stream_resolves(self):
        call_types: Final = get_call_types_for_route("/v1/a2a/my-agent/message/stream")
        assert call_types is not None
        assert list(call_types) == [CallTypes.asend_message, CallTypes.send_message]

    def test_longer_route_does_not_collapse_into_bare_placeholder_pattern(self):
        call_types = get_call_types_for_route("/responses/resp_123/input_items")
        assert call_types is not None
        assert list(call_types) == [CallTypes.alist_input_items]

    def test_unknown_route_returns_none(self):
        assert get_call_types_for_route("/not/a/real/route") is None


_CHAT_CALL_TYPES: Final = [CallTypes.acompletion, CallTypes.completion]


class TestPathConverterRouteResolution:
    @pytest.mark.parametrize(
        "route",
        [
            "/openai/deployments/team/astra/chat/completions",
            "/engines/team/astra/chat/completions",
            "/openai/deployments/org/team/astra/chat/completions",
        ],
    )
    def test_slash_named_model_on_a_chat_route_resolves_to_chat(self, route: str) -> None:
        assert list(get_call_types_for_route(route) or ()) == _CHAT_CALL_TYPES

    @pytest.mark.parametrize("prefix", ["/openai/deployments", "/engines"])
    def test_chat_and_text_completion_routes_stay_apart_for_a_slash_named_model(self, prefix: str) -> None:
        assert list(get_call_types_for_route(f"{prefix}/team/m/chat/completions") or ()) == _CHAT_CALL_TYPES
        assert list(get_call_types_for_route(f"{prefix}/team/m/completions") or ()) == [
            CallTypes.atext_completion,
            CallTypes.text_completion,
        ]

    @pytest.mark.parametrize(
        ("route", "expected"),
        [
            ("/v1/files/team/f/content", [CallTypes.afile_content, CallTypes.file_content]),
            (
                "/v1/files/team/f",
                [CallTypes.afile_retrieve, CallTypes.file_retrieve, CallTypes.afile_delete, CallTypes.file_delete],
            ),
            ("/v1/batches/team/b/cancel", [CallTypes.acancel_batch, CallTypes.cancel_batch]),
            ("/v1/batches/team/b", [CallTypes.aretrieve_batch, CallTypes.retrieve_batch]),
            (
                "/v1/fine_tuning/jobs/team/j/cancel",
                [CallTypes.acancel_fine_tuning_job, CallTypes.cancel_fine_tuning_job],
            ),
            (
                "/v1/fine_tuning/jobs/team/j",
                [CallTypes.aretrieve_fine_tuning_job, CallTypes.retrieve_fine_tuning_job],
            ),
            ("/v1/vector_stores/team/vs/search", [CallTypes.avector_store_search, CallTypes.vector_store_search]),
        ],
    )
    def test_slash_named_id_resolves_to_its_own_operation_not_a_shorter_sibling(
        self, route: str, expected: list[CallTypes]
    ) -> None:
        assert list(get_call_types_for_route(route) or ()) == expected

    def test_queue_chat_completions_resolves_to_chat(self) -> None:
        assert list(get_call_types_for_route("/queue/chat/completions") or ()) == _CHAT_CALL_TYPES

    @pytest.mark.parametrize(
        "route",
        [
            "/openai/deployments/completions",
            "/engines/embeddings",
            "/openai/deployment/team/m/chat/completions",
            "/openai/deployments/team/m/chat/completion",
            "/openai/deployments/team/m/chat/completions/extra",
        ],
    )
    def test_path_placeholder_needs_a_segment_and_matching_literals_around_it(self, route: str) -> None:
        assert get_call_types_for_route(route) is None

    def test_every_fastapi_path_converter_route_resolves_slash_values_like_single_segment_ones(self) -> None:
        from fastapi.routing import APIRoute

        from litellm.proxy.proxy_server import app

        def concrete(path: str, path_value: str) -> str:
            with_path_values: Final = re.sub(r"\{[^}]+:path\}", path_value, path)
            return re.sub(r"\{[^}]+\}", "x", with_path_values)

        converter_paths: Final = sorted(
            {route.path for route in app.routes if isinstance(route, APIRoute) and ":path}" in route.path}
        )
        single_and_slash: Final = {
            path: (get_call_types_for_route(concrete(path, "m")), get_call_types_for_route(concrete(path, "team/m")))
            for path in converter_paths
        }
        resolving: Final = {path: pair for path, pair in single_and_slash.items() if pair[0] is not None}
        diverging: Final = {path: pair for path, pair in resolving.items() if pair[0] != pair[1]}
        assert "/openai/deployments/{model:path}/chat/completions" in resolving
        assert diverging == {}
