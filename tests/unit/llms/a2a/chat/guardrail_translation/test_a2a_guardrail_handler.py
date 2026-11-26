"""Tests for litellm/llms/a2a/chat/guardrail_translation/handler.py."""

import json
from collections.abc import Callable, Mapping
from typing import Final, Literal

import pytest
from a2a.compat.v0_3 import types as a2a_v03
from fastapi import HTTPException

from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.proxy.guardrails.guardrail_hooks.litellm_content_filter.content_filter import ContentFilterGuardrail
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.prompt_templates.common_utils import convert_content_list_to_str
from litellm.llms.a2a.chat.guardrail_translation.handler import A2AGuardrailHandler
from litellm.llms.base_llm.guardrail_translation.base_translation import StreamingScanKey
from litellm.llms.base_llm.guardrail_translation.utils import UnappliableRequestRewrite
from litellm.types.agents import LiteLLMSendMessageResponse
from litellm.types.guardrails import ContentFilterAction, ContentFilterPattern, GuardrailEventHooks
from litellm.types.llms.openai import ChatCompletionUserMessage
from litellm.types.proxy.guardrails.guardrail_hooks.generic_guardrail_api import GenericGuardrailAPIRequest
from litellm.types.utils import GenericGuardrailAPIInputs


def _text_event(text: str) -> str:
    return json.dumps(
        {
            "jsonrpc": "2.0",
            "id": "req-1",
            "result": {"kind": "message", "role": "agent", "parts": [{"kind": "text", "text": text}]},
        }
    )


def _status_event() -> str:
    return json.dumps({"jsonrpc": "2.0", "id": "req-1", "result": {"kind": "status-update", "status": {}}})


class TestA2AGuardrailHandlerStreamingScanKey:
    def test_key_joins_the_text_of_every_message_event(self):
        key = A2AGuardrailHandler().get_streaming_scan_key([_text_event("hello "), _text_event("world")])
        assert key == StreamingScanKey(texts=("hello world",))

    def test_events_without_text_leave_the_key_unchanged(self):
        handler = A2AGuardrailHandler()
        events = [_text_event("hello")]
        assert handler.get_streaming_scan_key(events + [_status_event()]) == handler.get_streaming_scan_key(events)

    def test_unparseable_items_are_ignored(self):
        key = A2AGuardrailHandler().get_streaming_scan_key([_text_event("hi"), "not json", b"bytes"])
        assert key.texts == ("hi",)

    def test_json_items_that_are_not_objects_are_ignored(self):
        key = A2AGuardrailHandler().get_streaming_scan_key([_text_event("hi"), "[1, 2]", "5"])
        assert key.texts == ("hi",)


SSN_REPLY: Final = {"kind": "message", "role": "agent", "parts": [{"kind": "text", "text": "SSN 123-45-6789"}]}


class _MaskingGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Logging | None = None,
    ) -> GenericGuardrailAPIInputs:
        return {"texts": [text.replace("123-45-6789", "[SSN]") for text in inputs.get("texts", [])]}


class _BlockingGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Logging | None = None,
    ) -> GenericGuardrailAPIInputs:
        raise ValueError(f"blocked {inputs.get('texts')}")


class _SsnRemovingGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Logging | None = None,
    ) -> GenericGuardrailAPIInputs:
        return {"texts": [text.replace("123-45-6789", "") for text in inputs.get("texts", [])]}


class _OneLineGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Logging | None = None,
    ) -> GenericGuardrailAPIInputs:
        return {"texts": [text.replace("\n", " ") for text in inputs.get("texts", [])]}


class _RowMaskingGuardrail(CustomGuardrail):
    def __init__(self, row_copies: int = 1, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self.row_copies: Final = row_copies

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Logging | None = None,
    ) -> GenericGuardrailAPIInputs:
        masked_rows: Final = [
            ChatCompletionUserMessage(
                role="user", content=convert_content_list_to_str(row).replace("123-45-6789", "[SSN]")
            )
            for row in inputs.get("structured_messages") or []
        ]
        return {"texts": inputs.get("texts", []), "structured_messages": masked_rows * self.row_copies}


class _TextMaskingGuardrailWithRowsAnswer(CustomGuardrail):
    def __init__(self, rows_answer: object, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self.rows_answer: Final = rows_answer

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Logging | None = None,
    ) -> GenericGuardrailAPIInputs:
        return {
            "texts": [text.replace("123-45-6789", "[SSN]") for text in inputs.get("texts", [])],
            "structured_messages": self.rows_answer,
        }


class _GenericApiRequestRecorder(CustomGuardrail):
    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self.requests: list[GenericGuardrailAPIRequest] = []

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Logging | None = None,
    ) -> GenericGuardrailAPIInputs:
        self.requests.append(
            GenericGuardrailAPIRequest.model_validate(
                {
                    "input_type": input_type,
                    "request_data": {},
                    "texts": inputs.get("texts"),
                    "structured_messages": inputs.get("structured_messages"),
                }
            )
        )
        return inputs


def _ssn_blocker(event_hook: GuardrailEventHooks) -> ContentFilterGuardrail:
    return ContentFilterGuardrail(
        guardrail_name="ssn-block",
        patterns=[
            ContentFilterPattern(pattern_type="prebuilt", pattern_name="us_ssn", action=ContentFilterAction.BLOCK)
        ],
        event_hook=event_hook,
        default_on=True,
    )


class TestA2AGuardrailHandlerOutputResponse:
    async def test_dict_response_gets_the_guardrailed_text_in_place(self):
        response: Final = {"jsonrpc": "2.0", "id": "req-1", "result": json.loads(json.dumps(SSN_REPLY))}

        processed: Final = await A2AGuardrailHandler().process_output_response(
            response, _MaskingGuardrail(guardrail_name="mask-ssn")
        )

        assert processed is response
        assert response["result"]["parts"][0]["text"] == "SSN [SSN]"

    async def test_pydantic_response_comes_back_with_the_guardrailed_text_and_its_cost_data(self):
        response: Final = LiteLLMSendMessageResponse(id="req-1", result=json.loads(json.dumps(SSN_REPLY)))
        response.hidden_params = {"response_cost": 0.25}

        processed: Final = await A2AGuardrailHandler().process_output_response(
            response, _MaskingGuardrail(guardrail_name="mask-ssn")
        )

        assert isinstance(processed, LiteLLMSendMessageResponse)
        assert processed.result == {**SSN_REPLY, "parts": [{"kind": "text", "text": "SSN [SSN]"}]}
        assert processed.hidden_params == {"response_cost": 0.25}

    async def test_the_send_reply_the_success_log_holds_carries_the_guardrailed_text(self):
        reply_held_for_logging: Final = LiteLLMSendMessageResponse(
            id="req-1", result=json.loads(json.dumps(SSN_REPLY))
        )

        await A2AGuardrailHandler().process_output_response(
            reply_held_for_logging, _MaskingGuardrail(guardrail_name="mask-ssn")
        )

        assert reply_held_for_logging.result == {**SSN_REPLY, "parts": [{"kind": "text", "text": "SSN [SSN]"}]}

    async def test_pydantic_response_text_reaches_the_guardrail(self):
        response: Final = LiteLLMSendMessageResponse(id="req-1", result=json.loads(json.dumps(SSN_REPLY)))

        with pytest.raises(ValueError, match=r"blocked \['SSN 123-45-6789'\]"):
            await A2AGuardrailHandler().process_output_response(response, _BlockingGuardrail(guardrail_name="block"))

    async def test_response_of_an_unknown_type_is_returned_without_running_the_guardrail(self):
        processed: Final = await A2AGuardrailHandler().process_output_response(
            "SSN 123-45-6789", _BlockingGuardrail(guardrail_name="block")
        )

        assert processed == "SSN 123-45-6789"


def _v1_task(text: str) -> dict[str, object]:
    return {
        "id": "t1",
        "contextId": "c1",
        "status": {
            "state": "TASK_STATE_COMPLETED",
            "message": {"messageId": "m1", "role": "ROLE_AGENT", "parts": [{"text": f"status {text}"}]},
        },
        "artifacts": [{"artifactId": "a1", "parts": [{"data": {"ssn": "123-45-6789"}}, {"text": text}]}],
    }


class TestA2AGuardrailHandlerOutputResponseVersions:
    @pytest.mark.parametrize(
        "result",
        [SSN_REPLY, _v1_task("SSN 123-45-6789")],
        ids=["v0.3-message", "v1.0-task"],
    )
    async def test_send_response_text_reaches_the_guardrail(self, result: Mapping[str, object]):
        response: Final = LiteLLMSendMessageResponse(id="req-1", result=json.loads(json.dumps(result)))

        with pytest.raises(ValueError, match=r"blocked \[.*'SSN 123-45-6789'\]"):
            await A2AGuardrailHandler().process_output_response(response, _BlockingGuardrail(guardrail_name="block"))

    @pytest.mark.parametrize(
        ("result", "task_path"),
        [(_v1_task("SSN 123-45-6789"), ()), ({"task": _v1_task("SSN 123-45-6789")}, ("task",))],
        ids=["bare-task", "task-envelope"],
    )
    async def test_v1_task_masking_rewrites_only_its_text_parts(
        self, result: dict[str, object], task_path: tuple[str, ...]
    ):
        response: Final = {"jsonrpc": "2.0", "id": "req-1", "result": result}

        await A2AGuardrailHandler().process_output_response(response, _MaskingGuardrail(guardrail_name="mask-ssn"))

        task: Final = result[task_path[0]] if task_path else result
        assert task["status"]["message"]["parts"] == [{"text": "status SSN [SSN]"}]
        assert task["artifacts"][0]["parts"] == [{"data": {"ssn": "123-45-6789"}}, {"text": "SSN [SSN]"}]

    @pytest.mark.parametrize(
        "result",
        [
            {
                "kind": "message",
                "role": "agent",
                "parts": [{"kind": "text", "text": "Your SSN is"}, {"kind": "text", "text": "123-45-6789"}],
            },
            {
                **_v1_task("unused"),
                "status": {
                    "state": "TASK_STATE_COMPLETED",
                    "message": {"role": "ROLE_AGENT", "parts": [{"text": "Your SSN is"}, {"text": "123-45-6789"}]},
                },
            },
        ],
        ids=["v0.3-message", "v1.0-task-status"],
    )
    async def test_a_number_in_its_own_reply_part_is_blocked_by_a_word_boundary_pattern(
        self, result: Mapping[str, object]
    ):
        response: Final = {"jsonrpc": "2.0", "id": "req-1", "result": json.loads(json.dumps(result))}

        with pytest.raises(HTTPException) as blocked:
            await A2AGuardrailHandler().process_output_response(response, _ssn_blocker(GuardrailEventHooks.post_call))

        assert blocked.value.status_code == 400

    async def test_a_number_split_across_the_parts_of_one_artifact_reaches_the_guardrail_whole(self):
        task: Final = {
            **_v1_task("unused"),
            "artifacts": [{"artifactId": "a1", "parts": [{"text": "SSN 123-"}, {"text": "45-6789"}]}],
        }

        with pytest.raises(ValueError, match=r"'SSN 123-45-6789'"):
            await A2AGuardrailHandler().process_output_response(
                {"jsonrpc": "2.0", "id": "req-1", "result": task}, _BlockingGuardrail(guardrail_name="block")
            )

    async def test_each_text_container_reaches_the_guardrail_once(self):
        task: Final = {
            **_v1_task("unused"),
            "status": {"state": "TASK_STATE_COMPLETED", "message": {"parts": [{"text": "ok"}]}},
            "artifacts": [{"artifactId": "a1", "parts": [{"text": "SSN 123-"}, {"text": "45-6789"}]}],
        }

        with pytest.raises(ValueError, match=r"^blocked \['ok', 'SSN 123-45-6789'\]$"):
            await A2AGuardrailHandler().process_output_response(
                {"jsonrpc": "2.0", "id": "req-1", "result": task}, _BlockingGuardrail(guardrail_name="block")
            )

    @pytest.mark.parametrize(
        ("parts", "masked_parts"),
        [
            ([{"text": "SSN 123-"}, {"text": "45-6789"}], [{"text": "SSN [SSN]"}]),
            ([{"text": "SSN 123-45-6789"}, {"text": " or 123-45-6789"}], [{"text": "SSN [SSN] or [SSN]"}]),
        ],
        ids=["split-number", "number-in-each-part"],
    )
    async def test_masking_a_multi_part_artifact_leaves_its_masked_text_in_one_part(
        self, parts: list[dict[str, str]], masked_parts: list[dict[str, str]]
    ):
        task: Final = {**_v1_task("unused"), "artifacts": [{"artifactId": "a1", "parts": parts}]}

        await A2AGuardrailHandler().process_output_response(
            {"jsonrpc": "2.0", "id": "req-1", "result": task}, _MaskingGuardrail(guardrail_name="mask-ssn")
        )

        assert task["artifacts"][0]["parts"] == masked_parts

    async def test_a_multi_part_artifact_the_guardrail_leaves_alone_keeps_its_parts(self):
        task: Final = {
            **_v1_task("unused"),
            "artifacts": [{"artifactId": "a1", "parts": [{"text": "hello "}, {"text": "world"}]}],
        }

        await A2AGuardrailHandler().process_output_response(
            {"jsonrpc": "2.0", "id": "req-1", "result": task}, _MaskingGuardrail(guardrail_name="mask-ssn")
        )

        assert task["artifacts"][0]["parts"] == [{"text": "hello "}, {"text": "world"}]

    async def test_tasks_list_03_and_10_dict_and_pydantic_responses_rewrite_all_task_text_in_place(self):
        v03_tasks_list: Final = {
            "tasks": [
                {
                    "kind": "task",
                    "id": "task-1",
                    "status": {
                        "state": "completed",
                        "message": {"kind": "message", "parts": [{"kind": "text", "text": "status 123-45-6789"}]},
                    },
                    "artifacts": [{"artifactId": "a1", "parts": [{"kind": "text", "text": "artifact 123-45-6789"}]}],
                    "history": [{"kind": "message", "parts": [{"kind": "text", "text": "history 123-45-6789"}]}],
                },
                {
                    "id": "task-2",
                    "status": {
                        "state": "TASK_STATE_COMPLETED",
                        "message": {"parts": [{"text": "v1 status 123-45-6789"}]},
                    },
                    "artifacts": [{"artifactId": "a2", "parts": [{"text": "v1 artifact 123-45-6789"}]}],
                    "history": [{"parts": [{"text": "v1 history 123-45-6789"}]}],
                },
            ]
        }
        pydantic_response: Final = LiteLLMSendMessageResponse(id="req-1", result=json.loads(json.dumps(v03_tasks_list)))

        processed: Final = await A2AGuardrailHandler().process_output_response(
            pydantic_response, _MaskingGuardrail(guardrail_name="mask-ssn")
        )

        assert processed is pydantic_response
        dumped: Final = pydantic_response.model_dump()
        task1: Final = dumped["result"]["tasks"][0]
        task2: Final = dumped["result"]["tasks"][1]
        assert task1["status"]["message"]["parts"][0]["text"] == "status [SSN]"
        assert task1["artifacts"][0]["parts"][0]["text"] == "artifact [SSN]"
        assert task1["history"][0]["parts"][0]["text"] == "history [SSN]"
        assert task2["status"]["message"]["parts"][0]["text"] == "v1 status [SSN]"
        assert task2["artifacts"][0]["parts"][0]["text"] == "v1 artifact [SSN]"
        assert task2["history"][0]["parts"][0]["text"] == "v1 history [SSN]"

    async def test_tasks_list_blocking_guardrail_rejects_task_artifacts(self):
        response: Final = LiteLLMSendMessageResponse(
            id="req-2",
            result={
                "tasks": [
                    {
                        "id": "task-1",
                        "artifacts": [{"parts": [{"kind": "text", "text": "secret 123-45-6789"}]}],
                    }
                ]
            },
        )

        with pytest.raises(ValueError, match=r"blocked \['secret 123-45-6789'\]"):
            await A2AGuardrailHandler().process_output_response(response, _BlockingGuardrail(guardrail_name="block"))


def _send_request(*parts: Mapping[str, object], role: str = "user") -> dict[str, object]:
    return {
        "jsonrpc": "2.0",
        "id": "req-1",
        "method": "message/send",
        "params": {"message": {"messageId": "m1", "role": role, "parts": [dict(part) for part in parts]}},
    }


class TestA2AGuardrailHandlerInputMessages:
    @pytest.mark.parametrize(
        "text_part",
        [{"kind": "text", "text": "SSN 123-45-6789"}, {"text": "SSN 123-45-6789"}],
        ids=["v0.3", "v1.0"],
    )
    async def test_text_part_is_the_only_part_that_reaches_the_guardrail(self, text_part: Mapping[str, object]):
        request: Final = _send_request(
            {"data": {"ssn": "000-00-0000"}}, text_part, {"url": "https://example.com/a.pdf"}
        )

        with pytest.raises(ValueError, match=r"^blocked \['SSN 123-45-6789'\]$"):
            await A2AGuardrailHandler().process_input_messages(request, _BlockingGuardrail(guardrail_name="block"))

    async def test_v1_masking_rewrites_only_the_text_part(self):
        request: Final = _send_request(
            {"data": {"ssn": "123-45-6789"}},
            {"text": "SSN 123-45-6789"},
            {"url": "https://example.com/123-45-6789.pdf", "mediaType": "application/pdf"},
        )

        processed: Final = await A2AGuardrailHandler().process_input_messages(
            request, _MaskingGuardrail(guardrail_name="mask-ssn")
        )

        assert processed["params"]["message"]["parts"] == [
            {"data": {"ssn": "123-45-6789"}},
            {"text": "SSN [SSN]"},
            {"url": "https://example.com/123-45-6789.pdf", "mediaType": "application/pdf"},
        ]

    @pytest.mark.parametrize("kind", [{"kind": "text"}, {}], ids=["v0.3", "v1.0"])
    async def test_a_number_sent_in_its_own_text_part_is_blocked_by_a_word_boundary_pattern(
        self, kind: Mapping[str, str]
    ):
        request: Final = _send_request(
            {**kind, "text": "Repeat back my SSN which is"}, {**kind, "text": "123-45-6789"}
        )

        with pytest.raises(HTTPException) as blocked:
            await A2AGuardrailHandler().process_input_messages(request, _ssn_blocker(GuardrailEventHooks.pre_call))

        assert blocked.value.status_code == 400

    @pytest.mark.parametrize("kind", [{"kind": "text"}, {}], ids=["v0.3", "v1.0"])
    async def test_masking_a_multi_part_message_masks_each_part_in_place(self, kind: Mapping[str, str]):
        request: Final = _send_request({**kind, "text": "SSN is"}, {"data": {"n": 1}}, {**kind, "text": "123-45-6789"})

        processed: Final = await A2AGuardrailHandler().process_input_messages(
            request, _MaskingGuardrail(guardrail_name="mask-ssn")
        )

        assert processed["params"]["message"]["parts"] == [
            {**kind, "text": "SSN is"},
            {"data": {"n": 1}},
            {**kind, "text": "[SSN]"},
        ]

    @pytest.mark.parametrize("kind", [{"kind": "text"}, {}], ids=["v0.3", "v1.0"])
    async def test_a_rewrite_that_joins_the_message_lines_leaves_no_empty_text_part(self, kind: Mapping[str, str]):
        request: Final = _send_request({**kind, "text": "SSN is"}, {"data": {"n": 1}}, {**kind, "text": "123-45-6789"})

        processed: Final = await A2AGuardrailHandler().process_input_messages(
            request, _OneLineGuardrail(guardrail_name="one-line")
        )

        assert processed["params"]["message"]["parts"] == [{**kind, "text": "SSN is 123-45-6789"}, {"data": {"n": 1}}]

    @pytest.mark.parametrize(("kind", "role"), [({"kind": "text"}, "user"), ({}, "ROLE_USER")], ids=["v0.3", "v1.0"])
    async def test_the_message_reaches_a_generic_api_guardrail_as_a_chat_user_message(
        self, kind: Mapping[str, str], role: str
    ):
        guardrail: Final = _GenericApiRequestRecorder(guardrail_name="generic-api")

        await A2AGuardrailHandler().process_input_messages(
            _send_request({**kind, "text": "SSN is"}, {**kind, "text": "123-45-6789"}, role=role), guardrail
        )

        assert [request.structured_messages for request in guardrail.requests] == [
            [{"role": "user", "content": "SSN is\n123-45-6789"}]
        ]

    @pytest.mark.parametrize("kind", [{"kind": "text"}, {}], ids=["v0.3", "v1.0"])
    async def test_a_mask_returned_only_in_the_chat_message_reaches_the_agent(self, kind: Mapping[str, str]):
        request: Final = _send_request({**kind, "text": "SSN is"}, {**kind, "text": "123-45-6789"})

        processed: Final = await A2AGuardrailHandler().process_input_messages(
            request, _RowMaskingGuardrail(guardrail_name="generic-api")
        )

        assert processed["params"]["message"]["parts"] == [{**kind, "text": "SSN is"}, {**kind, "text": "[SSN]"}]

    @pytest.mark.parametrize("kind", [{"kind": "text"}, {}], ids=["v0.3", "v1.0"])
    async def test_a_chat_message_rewrite_that_cannot_map_back_is_refused(self, kind: Mapping[str, str]):
        request: Final = _send_request({**kind, "text": "SSN 123-45-6789"})

        with pytest.raises(UnappliableRequestRewrite) as refused:
            await A2AGuardrailHandler().process_input_messages(
                request, _RowMaskingGuardrail(row_copies=2, guardrail_name="generic-api")
            )

        assert refused.value.guardrail_name == "generic-api"
        assert request["params"]["message"]["parts"] == [{**kind, "text": "SSN 123-45-6789"}]

    @pytest.mark.parametrize("kind", [{"kind": "text"}, {}], ids=["v0.3", "v1.0"])
    @pytest.mark.parametrize(
        "rows_answer",
        [{"role": "user", "content": "SSN is\n123-45-6789"}, []],
        ids=["one-message-not-in-a-list", "no-messages"],
    )
    async def test_a_chat_message_answer_that_is_not_a_list_of_messages_leaves_the_texts_answer_in_charge(
        self, kind: Mapping[str, str], rows_answer: object
    ):
        request: Final = _send_request({**kind, "text": "SSN is"}, {**kind, "text": "123-45-6789"})

        processed: Final = await A2AGuardrailHandler().process_input_messages(
            request, _TextMaskingGuardrailWithRowsAnswer(rows_answer, guardrail_name="generic-api")
        )

        assert processed["params"]["message"]["parts"] == [{**kind, "text": "SSN is"}, {**kind, "text": "[SSN]"}]

    @pytest.mark.parametrize("kind", [{"kind": "text"}, {}], ids=["v0.3", "v1.0"])
    async def test_a_message_the_guardrail_empties_is_refused_rather_than_sent_unmasked(self, kind: Mapping[str, str]):
        request: Final = _send_request({**kind, "text": "123-45-6789"}, {**kind, "text": "123-45-6789"})

        guardrail: Final = _SsnRemovingGuardrail(guardrail_name="drop-ssn")

        with pytest.raises(UnappliableRequestRewrite) as refused:
            await A2AGuardrailHandler().process_input_messages(request, guardrail)

        assert refused.value.guardrail_name == "drop-ssn"

    @pytest.mark.parametrize("kind", [{"kind": "text"}, {}], ids=["v0.3", "v1.0"])
    async def test_a_message_whose_text_the_guardrail_empties_keeps_its_other_parts(self, kind: Mapping[str, str]):
        request: Final = _send_request({**kind, "text": "123-45-6789"}, {"data": {"n": 1}})

        processed: Final = await A2AGuardrailHandler().process_input_messages(
            request, _SsnRemovingGuardrail(guardrail_name="drop-ssn")
        )

        assert processed["params"]["message"]["parts"] == [{"data": {"n": 1}}]

    async def test_a_message_the_guardrail_leaves_alone_keeps_its_parts(self):
        request: Final = _send_request({"text": "Hello "}, {"text": "there"})

        processed: Final = await A2AGuardrailHandler().process_input_messages(
            request, _MaskingGuardrail(guardrail_name="mask-ssn")
        )

        assert processed["params"]["message"]["parts"] == [{"text": "Hello "}, {"text": "there"}]


def _v03_sdk_artifact_event(text: str) -> a2a_v03.SendStreamingMessageResponse:
    return a2a_v03.SendStreamingMessageResponse(
        root=a2a_v03.SendStreamingMessageSuccessResponse(
            id="req-1",
            result=a2a_v03.TaskArtifactUpdateEvent(
                task_id="t1",
                context_id="c1",
                artifact=a2a_v03.Artifact(artifact_id="a1", parts=[a2a_v03.Part(root=a2a_v03.TextPart(text=text))]),
                append=True,
            ),
        )
    )


def _v03_artifact_event(text: str) -> dict[str, object]:
    return {
        "jsonrpc": "2.0",
        "id": "req-1",
        "result": {
            "kind": "artifact-update",
            "taskId": "t1",
            "contextId": "c1",
            "artifact": {"artifactId": "a1", "parts": [{"kind": "text", "text": text}]},
            "append": True,
        },
    }


def _v1_artifact_event(text: str, artifact_id: str = "a1") -> dict[str, object]:
    return {
        "jsonrpc": "2.0",
        "id": "req-1",
        "result": {
            "artifactUpdate": {
                "taskId": "t1",
                "contextId": "c1",
                "artifact": {"artifactId": artifact_id, "parts": [{"text": text}]},
                "append": True,
            }
        },
    }


def _v1_status_event(text: str) -> dict[str, object]:
    return {
        "jsonrpc": "2.0",
        "id": "req-1",
        "result": {
            "statusUpdate": {
                "taskId": "t1",
                "contextId": "c1",
                "status": {
                    "state": "TASK_STATE_WORKING",
                    "message": {"messageId": "m1", "role": "ROLE_AGENT", "parts": [{"text": text}]},
                },
            }
        },
    }


def _v1_artifact_event_json(text: str) -> str:
    return json.dumps(_v1_artifact_event(text))


def _v03_task_event(status_text: str, artifacts: tuple[tuple[str, ...], ...]) -> dict[str, object]:
    return {
        "jsonrpc": "2.0",
        "id": "req-1",
        "result": {
            "kind": "task",
            "id": "t1",
            "contextId": "c1",
            "status": {
                "state": "completed",
                "message": {
                    "kind": "message",
                    "messageId": "m1",
                    "role": "agent",
                    "parts": [{"kind": "text", "text": status_text}],
                },
            },
            "artifacts": [
                {"artifactId": f"a{index}", "parts": [{"kind": "text", "text": text} for text in texts]}
                for index, texts in enumerate(artifacts)
            ],
        },
    }


def _v1_task_event(status_text: str, artifacts: tuple[tuple[str, ...], ...]) -> dict[str, object]:
    return {
        "jsonrpc": "2.0",
        "id": "req-1",
        "result": {
            "task": {
                "id": "t1",
                "contextId": "c1",
                "status": {
                    "state": "TASK_STATE_COMPLETED",
                    "message": {"messageId": "m1", "role": "ROLE_AGENT", "parts": [{"text": status_text}]},
                },
                "artifacts": [
                    {"artifactId": f"a{index}", "parts": [{"text": text} for text in texts]}
                    for index, texts in enumerate(artifacts)
                ],
            }
        },
    }


_STREAM_EVENT_SHAPES: Final = pytest.mark.parametrize(
    "event",
    [_v03_sdk_artifact_event, _v03_artifact_event, _v1_artifact_event, _v1_status_event, _v1_artifact_event_json],
    ids=["v0.3-sdk-model", "v0.3-dict", "v1.0-artifactUpdate", "v1.0-statusUpdate", "v1.0-json-string"],
)


class TestA2AGuardrailHandlerStreamingOutput:
    @_STREAM_EVENT_SHAPES
    async def test_the_whole_streamed_text_reaches_the_guardrail(self, event: Callable[[str], object]):
        with pytest.raises(ValueError, match=r"^blocked \['SSN 123-45-6789'\]$"):
            await A2AGuardrailHandler().process_output_streaming_response(
                [event("SSN "), event("123-45-6789")], _BlockingGuardrail(guardrail_name="block")
            )

    @_STREAM_EVENT_SHAPES
    def test_scan_key_holds_the_whole_streamed_text(self, event: Callable[[str], object]):
        key: Final = A2AGuardrailHandler().get_streaming_scan_key([event("SSN "), event("123-45-6789")])
        assert key == StreamingScanKey(texts=("SSN 123-45-6789",))

    @pytest.mark.parametrize("task_event", [_v03_task_event, _v1_task_event], ids=["v0.3-task", "v1.0-task"])
    async def test_text_in_a_later_artifact_of_a_streamed_task_reaches_the_guardrail(
        self, task_event: Callable[[str, tuple[tuple[str, ...], ...]], dict[str, object]]
    ):
        with pytest.raises(ValueError, match=r"123-45-6789"):
            await A2AGuardrailHandler().process_output_streaming_response(
                [task_event("done", (("hello",), ("SSN 123-45-6789",)))], _BlockingGuardrail(guardrail_name="block")
            )

    @pytest.mark.parametrize("task_event", [_v03_task_event, _v1_task_event], ids=["v0.3-task", "v1.0-task"])
    async def test_a_number_split_across_the_parts_of_a_streamed_artifact_reaches_the_guardrail_whole(
        self, task_event: Callable[[str, tuple[tuple[str, ...], ...]], dict[str, object]]
    ):
        with pytest.raises(ValueError, match=r"^blocked \['done', 'SSN 123-45-6789'\]$"):
            await A2AGuardrailHandler().process_output_streaming_response(
                [task_event("done", (("SSN 123-", "45-6789"),))], _BlockingGuardrail(guardrail_name="block")
            )

    async def test_a_number_in_its_own_part_of_a_streamed_status_message_is_blocked_by_a_word_boundary_pattern(self):
        event: Final = _v1_status_event("Your SSN is")
        event["result"]["statusUpdate"]["status"]["message"]["parts"].append({"text": "123-45-6789"})

        with pytest.raises(HTTPException) as blocked:
            await A2AGuardrailHandler().process_output_streaming_response(
                [_v1_status_event("Working. "), event], _ssn_blocker(GuardrailEventHooks.post_call)
            )

        assert blocked.value.status_code == 400

    async def test_a_stream_the_guardrail_passes_is_released_as_the_agent_sent_it(self):
        sent: Final = [_v03_artifact_event("hello "), _v03_artifact_event("world")]
        events: Final = json.loads(json.dumps(sent))

        released: Final = await A2AGuardrailHandler().process_output_streaming_response(
            events, _MaskingGuardrail(guardrail_name="mask-ssn")
        )

        assert released == sent

    async def test_status_text_and_each_artifact_reach_the_guardrail_as_separate_texts(self):
        events: Final = [
            _v1_status_event("Working"),
            _v1_artifact_event("SSN 123-", artifact_id="a1"),
            _v1_artifact_event("note", artifact_id="a2"),
            _v1_status_event(" on it"),
            _v1_artifact_event("45-6789", artifact_id="a1"),
        ]

        with pytest.raises(ValueError, match=r"^blocked \['Working on it', 'SSN 123-45-6789', 'note'\]$"):
            await A2AGuardrailHandler().process_output_streaming_response(
                events, _BlockingGuardrail(guardrail_name="block")
            )

    @pytest.mark.parametrize(
        ("event", "parts_of"),
        [
            (_v03_artifact_event, lambda event: event["result"]["artifact"]["parts"]),
            (_v1_artifact_event, lambda event: event["result"]["artifactUpdate"]["artifact"]["parts"]),
            (_v1_status_event, lambda event: event["result"]["statusUpdate"]["status"]["message"]["parts"]),
        ],
        ids=["v0.3-dict", "v1.0-artifactUpdate", "v1.0-statusUpdate"],
    )
    async def test_a_masked_stream_carries_its_masked_text_in_the_first_event(
        self,
        event: Callable[[str], dict[str, object]],
        parts_of: Callable[[dict[str, object]], list[dict[str, str]]],
    ):
        events: Final = [event("SSN 123-"), event("45-6789"), event(" ok")]

        released: Final = await A2AGuardrailHandler().process_output_streaming_response(
            events, _MaskingGuardrail(guardrail_name="mask-ssn")
        )

        assert [[part["text"] for part in parts_of(released_event)] for released_event in released] == [
            ["SSN [SSN] ok"],
            [],
            [],
        ]
