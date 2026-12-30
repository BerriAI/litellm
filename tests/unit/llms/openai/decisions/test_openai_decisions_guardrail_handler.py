import copy
from collections.abc import Mapping
from typing import Final, Literal

import pytest
from fastapi import HTTPException

from litellm.caching.dual_cache import DualCache
from litellm.constants import PROXY_CALLER_FIELDS_KWARG
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.prompt_templates.factory import resolve_structured_messages
from litellm.llms.openai.responses.guardrail_translation.handler import OpenAIResponsesHandler
from litellm.llms.openai.decisions.guardrail_translation.handler import DecisionsHandler
from litellm.proxy.guardrails.guardrail_hooks.unified_guardrail.unified_guardrail import UnifiedLLMGuardrails
from litellm.types.decisions import DecisionsResponse
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.utils import GenericGuardrailAPIInputs

_THREAT: Final = "a threat the guardrail blocks"


class _Blocked(Exception):
    pass


class _RecordingGuardrail(CustomGuardrail):
    def __init__(
        self,
        blocked: str | None = None,
        masked: str | None = None,
        joins_texts: bool = False,
        returned_images: tuple[str, ...] | None = None,
    ) -> None:
        super().__init__(guardrail_name="recording")
        self.blocked = blocked
        self.masked = masked
        self.joins_texts = joins_texts
        self.returned_images = returned_images
        self.seen_texts: tuple[str, ...] | None = None
        self.seen_images: tuple[str, ...] = ()

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        texts: Final = tuple(inputs.get("texts", []))
        self.seen_texts = texts
        self.seen_images = tuple(inputs.get("images", []))
        if self.blocked is not None and any(self.blocked in text for text in texts):
            raise _Blocked
        masked: Final = [text.replace(self.masked, "[MASKED]") if self.masked else text for text in texts]
        return GenericGuardrailAPIInputs(
            texts=[" ".join(masked)] if self.joins_texts else masked,
            **({"images": list(self.returned_images)} if self.returned_images is not None else {}),
        )


def _without_metadata(request: Mapping[str, object]) -> Mapping[str, object]:
    return {key: value for key, value in request.items() if key != "metadata"}


_SYSTEMONE_REQUEST: Final = {
    "model": "decider",
    "state": {"ticket": _THREAT},
    "questions": {"is_refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"}},
}
_DECISIONS_REQUEST: Final = {
    "model": "decider",
    "input": _THREAT,
    "questions": [{"type": "predicate", "name": "is_refund", "instructions": "Is the customer asking for a refund?"}],
}


@pytest.mark.parametrize(
    ("route", "call_type", "request_body"),
    (
        ("/v1/systemone", "asystemone", _SYSTEMONE_REQUEST),
        ("/v1/decisions", "adecisions", _DECISIONS_REQUEST),
        ("/v1/decisions", "adecisions", _SYSTEMONE_REQUEST),
    ),
)
@pytest.mark.asyncio
async def test_a_pre_call_guardrail_blocks_a_decision_route_request(
    route: str, call_type: Literal["asystemone", "adecisions"], request_body: dict[str, object]
) -> None:
    guardrail: Final = _RecordingGuardrail(blocked=_THREAT)

    with pytest.raises(_Blocked):
        await UnifiedLLMGuardrails().async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(request_route=route),
            cache=DualCache(),
            data={**request_body, "guardrail_to_apply": guardrail},
            call_type=call_type,
        )


@pytest.mark.asyncio
async def test_a_systemone_request_is_scanned_and_rewritten_on_a_copy() -> None:
    guardrail: Final = _RecordingGuardrail(masked="jane@acme.example")
    data: Final = {
        "model": "decider",
        "state": {"ticket": "Refund jane@acme.example", "tags": ["billing", 3]},
        "questions": {
            "is_refund": {"type": "noul", "instructions": "Does jane@acme.example want a refund?"},
            "topic": {"type": "choice", "criteria": {"billing": "About jane@acme.example's bill", "other": None}},
        },
        "images": ["data:image/png;base64,AA==", {"content_type": "image/jpeg", "base64": "BB=="}],
        "assets": {"photo": {"format": "jpg", "data_base64": "CC=="}},
    }
    original: Final = copy.deepcopy(data)

    result: Final = await DecisionsHandler().process_input_messages(data, guardrail)

    assert guardrail.seen_texts == (
        "Refund jane@acme.example",
        "billing",
        "Does jane@acme.example want a refund?",
        "About jane@acme.example's bill",
        "ticket",
        "tags",
        "3",
        "is_refund",
        "topic",
        "billing",
        "other",
    )
    assert guardrail.seen_images == (
        "data:image/png;base64,AA==",
        "data:image/jpeg;base64,BB==",
        "data:image/jpeg;base64,CC==",
    )
    assert _without_metadata(data) == original
    assert _without_metadata(result) == {
        **original,
        "state": {"ticket": "Refund [MASKED]", "tags": ["billing", 3]},
        "questions": {
            "is_refund": {"type": "noul", "instructions": "Does [MASKED] want a refund?"},
            "topic": {"type": "choice", "criteria": {"billing": "About [MASKED]'s bill", "other": None}},
        },
    }


@pytest.mark.asyncio
async def test_openai_format_messages_and_questions_are_scanned_and_rewritten() -> None:
    guardrail: Final = _RecordingGuardrail(masked="4411")
    data: Final = {
        "model": "decider",
        "input": [
            {"role": "developer", "content": "Judge order 4411"},
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Order 4411 arrived broken"},
                    {"type": "input_json", "data": {"order": "4411"}},
                    {"type": "input_image", "image_url": "https://images.example.com/4411.png"},
                ],
            },
        ],
        "questions": [
            {"type": "predicate", "name": "is_refund", "instructions": "Is order 4411 a refund?"},
            {
                "type": "choice",
                "name": "team",
                "instructions": "Who owns it?",
                "choices": [{"value": "billing", "description": "Order 4411's team"}, {"value": True}],
            },
            {
                "type": "score",
                "instructions": "How angry?",
                "levels": [{"label": "calm"}, {"label": "angry", "description": "Mentions 4411 twice"}],
            },
        ],
    }

    result: Final = await DecisionsHandler().process_input_messages(data, guardrail)

    assert guardrail.seen_texts == (
        "Judge order 4411",
        "Order 4411 arrived broken",
        "4411",
        "Is order 4411 a refund?",
        "Who owns it?",
        "Order 4411's team",
        "How angry?",
        "calm",
        "angry",
        "Mentions 4411 twice",
        "order",
        "is_refund",
        "team",
        "billing",
    )
    assert guardrail.seen_images == ("https://images.example.com/4411.png",)
    assert _without_metadata(result) == {
        "model": "decider",
        "input": [
            {"role": "developer", "content": "Judge order [MASKED]"},
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Order [MASKED] arrived broken"},
                    {"type": "input_json", "data": {"order": "[MASKED]"}},
                    {"type": "input_image", "image_url": "https://images.example.com/4411.png"},
                ],
            },
        ],
        "questions": [
            {"type": "predicate", "name": "is_refund", "instructions": "Is order [MASKED] a refund?"},
            {
                "type": "choice",
                "name": "team",
                "instructions": "Who owns it?",
                "choices": [{"value": "billing", "description": "Order [MASKED]'s team"}, {"value": True}],
            },
            {
                "type": "score",
                "instructions": "How angry?",
                "levels": [{"label": "calm"}, {"label": "angry", "description": "Mentions [MASKED] twice"}],
            },
        ],
    }


_CONVERSATION_INPUT: Final = (
    {"role": "user", "content": "Where is order 4411?"},
    {
        "role": "assistant",
        "content": [
            {"type": "output_text", "text": "Checking order 4411"},
            {"type": "refusal", "refusal": "I cannot share the address on order 4411"},
        ],
    },
    {"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": '{"order": "4411"}'},
    {"type": "function_call_output", "call_id": "call_1", "output": "Order 4411 shipped"},
    {"type": "custom_tool_call", "call_id": "call_2", "name": "track", "input": "track 4411"},
    {
        "type": "custom_tool_call_output",
        "call_id": "call_2",
        "output": [{"type": "input_text", "text": "Parcel 4411 is in transit"}],
    },
)


@pytest.mark.asyncio
async def test_assistant_and_tool_items_are_scanned_and_masked_on_a_decision_request() -> None:
    guardrail: Final = _RecordingGuardrail(masked="4411")

    result: Final = await UnifiedLLMGuardrails().async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(request_route="/v1/decisions"),
        cache=DualCache(),
        data={
            "model": "decider",
            "input": copy.deepcopy(list(_CONVERSATION_INPUT)),
            "questions": [{"type": "predicate", "name": "shipped", "instructions": "Has it shipped?"}],
            "guardrail_to_apply": guardrail,
        },
        call_type="adecisions",
    )

    assert guardrail.seen_texts == (
        "Where is order 4411?",
        "Checking order 4411",
        "I cannot share the address on order 4411",
        '{"order": "4411"}',
        "Order 4411 shipped",
        "track 4411",
        "Parcel 4411 is in transit",
        "Has it shipped?",
        "shipped",
    )
    assert isinstance(result, dict)
    assert result["input"] == [
        {"role": "user", "content": "Where is order [MASKED]?"},
        {
            "role": "assistant",
            "content": [
                {"type": "output_text", "text": "Checking order [MASKED]"},
                {"type": "refusal", "refusal": "I cannot share the address on order [MASKED]"},
            ],
        },
        {"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": '{"order": "[MASKED]"}'},
        {"type": "function_call_output", "call_id": "call_1", "output": "Order [MASKED] shipped"},
        {"type": "custom_tool_call", "call_id": "call_2", "name": "track", "input": "track [MASKED]"},
        {
            "type": "custom_tool_call_output",
            "call_id": "call_2",
            "output": [{"type": "input_text", "text": "Parcel [MASKED] is in transit"}],
        },
    ]


_DECISION_REQUEST_WITH_FIELDS_LITELLM_DOES_NOT_MODEL: Final[dict[str, object]] = {
    "model": "decider",
    "input": "Where is order 4411?",
    "questions": [
        {
            "type": "choice",
            "name": "team",
            "instructions": "Who owns order 4411?",
            "notes": {"hint": "order 4411 was refunded once"},
            "choices": [{"value": "billing", "description": "Billing", "examples": ["refund for 4411"]}],
        }
    ],
    "context": "Customer quoted order 4411",
    "extra_body": {"routing_hint": "order 4411"},
    "service_tier": "flex",
}


@pytest.mark.asyncio
async def test_every_field_a_decision_request_forwards_is_scanned_and_masked() -> None:
    guardrail: Final = _RecordingGuardrail(masked="4411")
    request_body: Final = _DECISION_REQUEST_WITH_FIELDS_LITELLM_DOES_NOT_MODEL

    result: Final = await UnifiedLLMGuardrails().async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(request_route="/v1/decisions"),
        cache=DualCache(),
        data={
            **copy.deepcopy(request_body),
            "proxy_server_request": {},
            PROXY_CALLER_FIELDS_KWARG: tuple(request_body),
            "guardrail_to_apply": guardrail,
        },
        call_type="adecisions",
    )

    assert isinstance(result, dict)
    assert {name: result[name] for name in request_body} == {
        **request_body,
        "input": "Where is order [MASKED]?",
        "questions": [
            {
                "type": "choice",
                "name": "team",
                "instructions": "Who owns order [MASKED]?",
                "notes": {"hint": "order [MASKED] was refunded once"},
                "choices": [{"value": "billing", "description": "Billing", "examples": ["refund for [MASKED]"]}],
            }
        ],
        "context": "Customer quoted order [MASKED]",
        "extra_body": {"routing_hint": "order [MASKED]"},
    }


@pytest.mark.asyncio
async def test_an_image_in_a_tool_call_output_reaches_the_guardrail() -> None:
    guardrail: Final = _RecordingGuardrail()
    image: Final = "https://images.example.com/parcel.png"

    await DecisionsHandler().process_input_messages(
        {
            "model": "decider",
            "input": [
                {"role": "user", "content": "Is the parcel damaged?"},
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": [{"type": "input_image", "image_url": image}],
                },
            ],
            "questions": [{"type": "predicate", "name": "damaged", "instructions": "Damaged?"}],
        },
        guardrail,
    )

    assert guardrail.seen_images == (image,)


def _responses_output_message(order: str) -> Mapping[str, object]:
    return {
        "id": "msg_1",
        "type": "message",
        "status": "completed",
        "role": "assistant",
        "content": [
            {
                "type": "output_text",
                "text": f"Order {order} ships today",
                "annotations": [{"type": "url_citation", "url": f"https://shop.example.com/{order}", "title": order}],
                "logprobs": [{"token": order, "logprob": -0.5}],
            }
        ],
    }


@pytest.mark.asyncio
async def test_the_annotations_and_logprobs_of_an_assistant_message_are_scanned_and_masked() -> None:
    guardrail: Final = _RecordingGuardrail(masked="4411")

    result: Final = await DecisionsHandler().process_input_messages(
        {
            "model": "decider",
            "input": [_responses_output_message("4411")],
            "questions": [{"type": "predicate", "name": "shipped", "instructions": "Shipped?"}],
        },
        guardrail,
    )

    assert guardrail.seen_texts is not None
    assert [text for text in guardrail.seen_texts if "4411" in text] == [
        "Order 4411 ships today",
        "https://shop.example.com/4411",
        "4411",
        "4411",
    ]
    assert _without_metadata(result)["input"] == [_responses_output_message("[MASKED]")]


_QUESTION_IMAGE: Final = "data:image/png;base64,iVBORw0KGgo4411"


def _question_with_image(text: str) -> Mapping[str, object]:
    return {
        "type": "predicate",
        "name": "matches",
        "instructions": [
            {"type": "input_text", "text": text},
            {"type": "input_image", "image_url": _QUESTION_IMAGE, "detail": "low"},
            {"image_url": _QUESTION_IMAGE},
        ],
    }


@pytest.mark.asyncio
async def test_an_image_in_question_instructions_reaches_image_checks_and_never_text_checks() -> None:
    guardrail: Final = _RecordingGuardrail(masked="4411")

    result: Final = await DecisionsHandler().process_input_messages(
        {"model": "decider", "input": "Order 4411", "questions": [_question_with_image("Is 4411 this item?")]},
        guardrail,
    )

    assert guardrail.seen_images == (_QUESTION_IMAGE, _QUESTION_IMAGE)
    assert guardrail.seen_texts == ("Order 4411", "input_text", "Is 4411 this item?", "matches", "type", "text")
    assert _without_metadata(result) == {
        "model": "decider",
        "input": "Order [MASKED]",
        "questions": [_question_with_image("Is [MASKED] this item?")],
    }


@pytest.mark.parametrize(
    "request_body",
    (
        {"state": {"jane@acme.example": "refund"}, "questions": {}},
        {"state": "refund", "questions": {"jane@acme.example": {"type": "noul", "instructions": "Refund?"}}},
        {"state": "refund", "questions": {"owner": {"type": "choice", "criteria": {"jane@acme.example": None}}}},
        {"input": "refund", "questions": [{"type": "predicate", "name": "jane@acme.example", "instructions": "?"}]},
        {
            "input": "refund",
            "questions": [
                {
                    "type": "choice",
                    "instructions": "Who?",
                    "choices": [{"value": "jane@acme.example"}, {"value": "nobody"}],
                }
            ],
        },
    ),
)
@pytest.mark.asyncio
async def test_a_mask_on_a_key_name_or_choice_value_blocks_the_request(request_body: dict[str, object]) -> None:
    guardrail: Final = _RecordingGuardrail(masked="jane@acme.example")

    with pytest.raises(HTTPException) as blocked:
        await DecisionsHandler().process_input_messages({"model": "decider", **request_body}, guardrail)

    assert blocked.value.status_code == 400
    assert "non-rewritable field" in str(blocked.value.detail)


@pytest.mark.asyncio
async def test_a_guardrail_returning_fewer_texts_than_it_scanned_blocks_the_request() -> None:
    guardrail: Final = _RecordingGuardrail(masked="jane@acme.example", joins_texts=True)

    with pytest.raises(HTTPException) as blocked:
        await DecisionsHandler().process_input_messages(copy.deepcopy(_SYSTEMONE_REQUEST), guardrail)

    assert blocked.value.status_code == 400
    assert "cannot be mapped back" in str(blocked.value.detail)


@pytest.mark.parametrize("returned_images", (("data:image/png;base64,MASKED",), ()))
@pytest.mark.asyncio
async def test_a_guardrail_rewriting_or_dropping_an_image_blocks_the_request(returned_images: tuple[str, ...]) -> None:
    guardrail: Final = _RecordingGuardrail(returned_images=returned_images)

    with pytest.raises(HTTPException) as blocked:
        await DecisionsHandler().process_input_messages(
            {**_SYSTEMONE_REQUEST, "images": ["data:image/png;base64,AA=="]}, guardrail
        )

    assert blocked.value.status_code == 400
    assert "rewrote an image" in str(blocked.value.detail)


@pytest.mark.asyncio
async def test_a_request_with_no_text_or_images_skips_the_guardrail() -> None:
    guardrail: Final = _RecordingGuardrail()
    data: Final = {"model": "decider", "state": "", "questions": {}}

    assert await DecisionsHandler().process_input_messages(data, guardrail) is data
    assert guardrail.seen_texts is None


@pytest.mark.asyncio
async def test_a_decision_response_is_returned_unscanned() -> None:
    guardrail: Final = _RecordingGuardrail(blocked="billing")
    response: Final = DecisionsResponse.model_validate(
        {"answers": {"topic": {"type": "choice", "choice": "billing", "probabilities": {"billing": 0.9}}}}
    )

    assert await DecisionsHandler().process_output_response(response, guardrail) is response
    assert guardrail.seen_texts is None


@pytest.mark.parametrize(
    ("route", "request_body"),
    (("/v1/decisions", _DECISIONS_REQUEST), ("/v1/systemone", _SYSTEMONE_REQUEST)),
)
def test_message_based_routers_still_see_the_decision_request_text(
    route: str, request_body: Mapping[str, object]
) -> None:
    messages: Final = resolve_structured_messages(
        None, {**request_body, "litellm_metadata": {"user_api_key_request_route": route}}
    )

    assert messages == [{"role": "user", "content": _THREAT}]


def test_a_state_request_without_questions_is_not_claimed_as_a_decision_request() -> None:
    assert DecisionsHandler().get_structured_messages({"state": "hello"}) is None


@pytest.mark.parametrize(
    "decision_input",
    (
        "",
        [{"role": "user", "content": [{"type": "input_image", "image_url": "data:image/png;base64,AA=="}]}],
        [{"role": "system", "content": "be terse"}, {"role": "user", "content": "hello"}],
    ),
)
def test_decisions_input_resolves_to_the_same_router_messages_as_responses_input(decision_input: object) -> None:
    request_body: Final = {**_DECISIONS_REQUEST, "input": decision_input}

    messages: Final = resolve_structured_messages(
        None, {**request_body, "litellm_metadata": {"user_api_key_request_route": "/v1/decisions"}}
    )

    assert messages is not None
    assert messages == OpenAIResponsesHandler().get_structured_messages(request_body)
