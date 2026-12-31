"""Which Bedrock answers count as "this AWS account is not subscribed to the model".

Markerless harness test over hand-built `Result` values. Only that one denial
may take a Mantle model out of its cell: anything else Bedrock answers has to
stay in so the Claude CLI run reports it.
"""

from __future__ import annotations

import pytest

from e2e_http import NetworkError, RateLimitedError, Result, Success, UnauthorizedError, UnknownApiError
from models import AnthropicContentBlock, AnthropicMessagesResponse

from claude_code._gpt_cells import marketplace_denial

STAGE_DENIAL = (
    '{"type":"error","error":{"type":"authentication_error","message":"litellm.PermissionDeniedError: '
    'BedrockException PermissionDeniedError - {\\"error\\":{\\"code\\":\\"access_denied\\",\\"message\\":'
    '\\"Your subscription to the model could not be established. Reason: AccessDeniedError '
    "[AccessDeniedException]: User: arn:aws:sts::654278500801:assumed-role/litellm-stage-buildkite-e2e/eks "
    "is not authorized to perform: aws-marketplace:Subscribe on resource: * because no identity-based policy "
    'allows the aws-marketplace:Subscribe action. Contact AWS Support or review in Marketplace console.\\"}}"}}'
)


@pytest.mark.parametrize(
    "result",
    [UnauthorizedError(body=STAGE_DENIAL), UnknownApiError(status_code=403, body=STAGE_DENIAL)],
)
def test_a_marketplace_subscribe_denial_is_returned_whole(result: Result[AnthropicMessagesResponse]) -> None:
    assert marketplace_denial(result) == STAGE_DENIAL


@pytest.mark.parametrize(
    "result",
    [
        Success(status_code=200, data=AnthropicMessagesResponse(content=[AnthropicContentBlock(type="text", text="pong")])),
        UnauthorizedError(body="Authentication Error, Invalid proxy server token passed"),
        UnauthorizedError(body="is not authorized to perform: bedrock:InvokeModel"),
        UnknownApiError(status_code=500, body="internal server error"),
        RateLimitedError(body="aws-marketplace:Subscribe"),
        NetworkError(message="aws-marketplace:Subscribe"),
    ],
)
def test_any_other_answer_keeps_the_model_in_the_cell(result: Result[AnthropicMessagesResponse]) -> None:
    assert marketplace_denial(result) is None
