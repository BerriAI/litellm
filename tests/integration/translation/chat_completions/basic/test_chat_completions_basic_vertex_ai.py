import json

import pytest
from integration._support.client import Gateway
from integration._support.provider import SharedProvider
from integration._support.wire import Reply
from integration.translation.case import TranslationTestCase
from integration.translation.chat_completions.bases.vertex_ai import (
    CLAUDE_FABLE_5_1_TEST_CASE,
    CLAUDE_HAIKU_4_5_TEST_CASE,
    CLAUDE_HAIKU_5_5_TEST_CASE,
    CLAUDE_OPUS_4_8_TEST_CASE,
    CLAUDE_OPUS_5_5_TEST_CASE,
    CLAUDE_SONNET_4_6_TEST_CASE,
    CLAUDE_SONNET_5_5_TEST_CASE,
    CLAUDE_SONNET_5_TEST_CASE,
    GEMINI_3_1_PRO_PREVIEW_TEST_CASE,
    GEMINI_3_5_FLASH_TEST_CASE,
    GEMINI_3_8_FLASH_TEST_CASE,
    GEMINI_4_ARGON_TEST_CASE,
)
from integration.translation.runner import assert_translation


@pytest.mark.parametrize(
    "case",
    [
        CLAUDE_HAIKU_4_5_TEST_CASE,
        CLAUDE_SONNET_4_6_TEST_CASE,
        CLAUDE_SONNET_5_TEST_CASE,
        CLAUDE_OPUS_4_8_TEST_CASE,
        CLAUDE_SONNET_5_5_TEST_CASE,
        CLAUDE_HAIKU_5_5_TEST_CASE,
        CLAUDE_OPUS_5_5_TEST_CASE,
        CLAUDE_FABLE_5_1_TEST_CASE,
        GEMINI_3_5_FLASH_TEST_CASE,
        GEMINI_3_8_FLASH_TEST_CASE,
        GEMINI_3_1_PRO_PREVIEW_TEST_CASE,
        GEMINI_4_ARGON_TEST_CASE,
    ],
    ids=lambda case: case.id,
)
def test_chat_completions_basic_vertex_ai(
    case: TranslationTestCase,
    gateway: Gateway,
    provider: SharedProvider,
) -> None:
    assert_translation(case, gateway, provider)


def test_vertex_claude_chat_request_places_messages_after_system_and_tools(
    gateway: Gateway,
    provider: SharedProvider,
) -> None:
    provider.expect(
        Reply(
            status=200,
            body=json.dumps(CLAUDE_SONNET_5_5_TEST_CASE.mock_provider_response).encode(),
        )
    )
    response = gateway.request(
        "POST",
        "/v1/chat/completions",
        CLAUDE_SONNET_5_5_TEST_CASE.litellm_request,
    )

    assert response.status_code == 200, response.text
    requests = provider.received()
    sent_body = json.loads(requests[0].body, object_pairs_hook=dict)
    assert list(sent_body)[-1] == "messages"
