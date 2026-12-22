from collections.abc import Mapping
from dataclasses import replace
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.llms.base_llm.decisions.transformation import (
    DecisionsResponseValidationError,
    ir_to_systemone_response,
    systemone_request_to_ir,
)
from litellm.llms.gemini.decisions.transformation import GeminiDecisionsConfig
from litellm.llms.openai.decisions.transformation import ir_to_openai_response, openai_request_to_ir
from litellm.types.decisions import (
    DecisionsIRRequest,
    DecisionsRequestBody,
    OpenAIDecisionRequestBody,
    UnsupportedDecisionsRequest,
)


@pytest.fixture
def request_ir() -> DecisionsIRRequest:
    return systemone_request_to_ir(
        DecisionsRequestBody.model_validate(
            {
                "state": {"item": "cracked mug"},
                "questions": {
                    "damaged": {
                        "type": "noul",
                        "instructions": "Damaged?",
                        "criteria": {"true": "Broken", "false": "Intact"},
                    },
                    "action": {
                        "type": "choice",
                        "instructions": "Next?",
                        "criteria": {"replace": "Broken", "keep": None},
                    },
                    "severity": {"type": "score", "instructions": "Severity?", "criteria": ["None", "Severe"]},
                },
            }
        )
    )


def test_systemone_questions_and_json_state_become_gemini_input(request_ir: DecisionsIRRequest) -> None:
    assert GeminiDecisionsConfig().transform_decisions_request("gemini-decision-1", request_ir, "gemini") == {
        "model": "gemini-decision-1",
        "input": ({"type": "text", "text": '{"item": "cracked mug"}'},),
        "questions": {
            "damaged": {
                "type": "noul",
                "instructions": "Damaged?",
                "criteria": {"true_description": "Broken", "false_description": "Intact"},
            },
            "action": {"type": "choice", "instructions": "Next?", "criteria": {"replace": "Broken", "keep": ""}},
            "severity": {"type": "score", "instructions": "Severity?", "criteria": ["None", "Severe"]},
        },
    }


def test_openai_questions_preserve_boolean_values_and_score_descriptions() -> None:
    request: Final = openai_request_to_ir(
        OpenAIDecisionRequestBody.model_validate(
            {
                "model": "gemini/gemini-decision-1",
                "input": "mug",
                "questions": [
                    {"type": "predicate", "instructions": "Damaged?"},
                    {
                        "type": "choice",
                        "instructions": "Replace?",
                        "choices": [{"value": True}, {"value": False, "description": "Keep"}],
                    },
                    {
                        "type": "score",
                        "instructions": "Severity?",
                        "levels": [{"label": "None"}, {"label": "Severe", "description": "Unusable"}],
                    },
                ],
            }
        )
    )
    assert GeminiDecisionsConfig().transform_decisions_request("gemini-decision-1", request, "gemini") == {
        "model": "gemini-decision-1",
        "input": ({"type": "text", "text": "mug"},),
        "questions": {
            "0": {"type": "noul", "instructions": "Damaged?"},
            "1": {"type": "choice", "instructions": "Replace?", "criteria": {"true": "", "false": "Keep"}},
            "2": {"type": "score", "instructions": "Severity?", "criteria": ["None", "Severe: Unusable"]},
        },
    }


def test_inline_images_audio_and_video_become_typed_blocks() -> None:
    request: Final = systemone_request_to_ir(
        DecisionsRequestBody.model_validate(
            {
                "state": "Inspect",
                "images": ["data:image/png;base64,YQ==", {"content_type": "image/jpeg", "base64": "Yg=="}],
                "audio": ["data:audio/wav;base64,Yw=="],
                "videos": [{"content_type": "video/mp4", "base64": "ZA=="}],
                "questions": {"ok": {"type": "noul", "instructions": "OK?"}},
            }
        )
    )
    assert GeminiDecisionsConfig().transform_decisions_request("gemini-decision-1", request, "gemini") == {
        "model": "gemini-decision-1",
        "input": (
            {"type": "text", "text": "Inspect"},
            {"type": "image", "data": "YQ==", "mime_type": "image/png"},
            {"type": "image", "data": "Yg==", "mime_type": "image/jpeg"},
            {"type": "audio", "data": "Yw==", "mime_type": "audio/wav"},
            {"type": "video", "data": "ZA==", "mime_type": "video/mp4"},
        ),
        "questions": {"ok": {"type": "noul", "instructions": "OK?"}},
    }


_GOOGLE_REQUEST: Final[Mapping[str, object]] = {
    "input": [
        {"type": "text", "text": "Is this the receipt for the mug?"},
        {"type": "image", "data": "YQ==", "mime_type": "image/png", "resolution": "high"},
        {"type": "text", "text": "Or this one?"},
        {"type": "document", "data": "JVBERi0=", "mime_type": "application/pdf"},
    ],
    "questions": {"receipt": {"type": "noul", "instructions": "Is one of them the receipt?"}},
}


def test_a_google_request_goes_to_gemini_as_sent_with_the_upstream_model(request_ir: DecisionsIRRequest) -> None:
    request: Final = replace(request_ir, google_request=_GOOGLE_REQUEST)

    assert GeminiDecisionsConfig().transform_decisions_request("gemini-decision-2", request, "gemini") == {
        **_GOOGLE_REQUEST,
        "model": "gemini-decision-2",
    }


def test_a_translated_google_request_without_text_sends_only_its_images() -> None:
    request: Final = systemone_request_to_ir(
        DecisionsRequestBody.model_validate(
            {
                "state": "",
                "images": ["data:image/png;base64,YQ=="],
                "questions": {"red": {"type": "noul", "instructions": "Is it red?"}},
            }
        )
    )

    assert GeminiDecisionsConfig().transform_decisions_request(
        "gemini-decision-2", replace(request, google_route=True), "gemini"
    ) == {
        "model": "gemini-decision-2",
        "input": ({"type": "image", "data": "YQ==", "mime_type": "image/png"},),
        "questions": {"red": {"type": "noul", "instructions": "Is it red?"}},
    }


def test_boolean_choice_response_returns_boolean_not_wire_label() -> None:
    request: Final = openai_request_to_ir(
        OpenAIDecisionRequestBody.model_validate(
            {
                "model": "gemini/gemini-decision-1",
                "input": "mug",
                "questions": [
                    {
                        "type": "choice",
                        "name": "replace",
                        "instructions": "Replace?",
                        "choices": [{"value": True}, {"value": False}],
                    }
                ],
            }
        )
    )
    response: Final = GeminiDecisionsConfig().parse_response(
        {
            "answers": {
                "replace": {
                    "type": "choice",
                    "choice": "false",
                    "confidence": 0.9,
                    "probabilities": {"true": 0.1, "false": 0.9},
                }
            }
        },
        request,
    )
    assert ir_to_openai_response(response, request, "gemini/gemini-decision-1").model_dump(
        mode="json", exclude_none=True
    )["answers"] == [
        {
            "type": "choice",
            "name": "replace",
            "choice": False,
            "confidence": 0.9,
            "probabilities": [{"value": True, "probability": 0.1}, {"value": False, "probability": 0.9}],
        }
    ]


def test_criteria_only_questions_receive_required_instructions() -> None:
    request: Final = systemone_request_to_ir(
        DecisionsRequestBody.model_validate(
            {
                "state": "mug",
                "questions": {
                    "damaged": {"type": "noul", "criteria": {"true": "Broken", "false": "Intact"}},
                    "action": {"type": "choice", "criteria": {"replace": "Broken", "keep": "Intact"}},
                    "severity": {"type": "score", "criteria": ["None", "Severe"]},
                },
            }
        )
    )
    assert GeminiDecisionsConfig().transform_decisions_request("gemini-decision-1", request, "gemini") == {
        "model": "gemini-decision-1",
        "input": ({"type": "text", "text": "mug"},),
        "questions": {
            "damaged": {
                "type": "noul",
                "instructions": "Does the input match the true rather than false criteria?",
                "criteria": {"true_description": "Broken", "false_description": "Intact"},
            },
            "action": {
                "type": "choice",
                "instructions": "Choose the option that best matches the input.",
                "criteria": {"replace": "Broken", "keep": "Intact"},
            },
            "severity": {
                "type": "score",
                "instructions": "Rate the input against the ordered criteria.",
                "criteria": ["None", "Severe"],
            },
        },
    }


def test_response_preserves_answers_and_normalizes_billable_usage(request_ir: DecisionsIRRequest) -> None:
    answers: Final = {
        "damaged": {"type": "noul", "noul": 0.98, "confidence": 0.98},
        "action": {
            "type": "choice",
            "choice": "replace",
            "confidence": 0.9,
            "probabilities": {"replace": 0.9, "keep": 0.1},
        },
        "severity": {
            "type": "score",
            "score": 0.8,
            "confidence": 0.8,
            "legend": {"0": "None", "1": "Severe"},
            "probabilities": {"0": 0.2, "1": 0.8},
        },
    }
    usage: Final = {
        "total_input_tokens": 200,
        "total_output_tokens": 0,
        "total_tokens": 200,
        "input_tokens_by_modality": [{"modality": "text", "tokens": 200}],
    }
    response: Final = GeminiDecisionsConfig().parse_response({"answers": answers, "usage": usage}, request_ir)
    assert ir_to_systemone_response(response, request_ir).model_dump(exclude_none=True) == {
        "answers": answers,
        "usage": {**usage, "input_tokens": 200, "output_tokens": 0},
    }
    assert response.usage is not None
    assert response.usage.input_tokens == 200
    assert response.usage.output_tokens == 0


def test_missing_usage_is_not_invented(request_ir: DecisionsIRRequest) -> None:
    response: Final = GeminiDecisionsConfig().parse_response({"answers": {}}, request_ir)
    assert response.usage is None
    assert ir_to_systemone_response(response, request_ir).answers == {}


_BLOCKED_PROMPT: Final[Mapping[str, object]] = {
    "prompt_feedback": {"block_reason": "SAFETY", "block_reason_message": "The input was blocked"},
    "usage": {"total_input_tokens": 40, "total_output_tokens": 0, "total_tokens": 40},
}


@pytest.mark.parametrize("google_request", (_GOOGLE_REQUEST, None), ids=("sent_as_is", "translated"))
def test_a_blocked_google_request_returns_its_prompt_feedback_and_bills_its_input(
    request_ir: DecisionsIRRequest, google_request: Mapping[str, object] | None
) -> None:
    google_request_ir: Final = replace(request_ir, google_request=google_request, google_route=True)
    response: Final = GeminiDecisionsConfig().transform_decisions_response(
        "gemini-decision-2", "gemini", httpx.Response(200, json=_BLOCKED_PROMPT), google_request_ir
    )
    systemone: Final = ir_to_systemone_response(response, google_request_ir).model_dump(exclude_none=True)
    prompt_feedback: Final = _BLOCKED_PROMPT["prompt_feedback"]
    assert (systemone["answers"], systemone["prompt_feedback"]) == ({}, prompt_feedback)
    assert response.usage is not None
    assert (response.usage.input_tokens, response.usage.output_tokens) == (40, 0)


def test_an_input_the_safety_filter_blocks_comes_back_with_no_answers_not_a_500(request_ir: DecisionsIRRequest) -> None:
    response: Final = GeminiDecisionsConfig().transform_decisions_response(
        "gemini-decision-2",
        "gemini",
        httpx.Response(
            200,
            json={"prompt_feedback": {"block_reason": "safety"}, "usage": {"total_input_tokens": 12}},
        ),
        request_ir,
    )

    assert ir_to_systemone_response(response, request_ir).answers == {}
    assert response.usage is not None
    assert response.usage.input_tokens == 12


@pytest.mark.parametrize("prompt_feedback", [{}, {"block_reason": None}, {"safety_ratings": []}])
def test_answers_next_to_a_prompt_feedback_without_a_block_reason_still_come_back(
    request_ir: DecisionsIRRequest, prompt_feedback: Mapping[str, object]
) -> None:
    answers: Final = {"damaged": {"type": "noul", "noul": 0.9, "confidence": 0.9}}
    response: Final = GeminiDecisionsConfig().transform_decisions_response(
        "gemini-decision-2",
        "gemini",
        httpx.Response(
            200,
            json={"answers": answers, "prompt_feedback": prompt_feedback, "usage": {"total_input_tokens": 12}},
        ),
        request_ir,
    )

    assert ir_to_systemone_response(response, request_ir).model_dump(exclude_none=True)["answers"] == answers


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"usage": {"total_input_tokens": 12}},
        {"prompt_feedback": {"block_reason": None}, "usage": {"total_input_tokens": 12}},
        {"prompt_feedback": {}, "usage": {"total_input_tokens": 12}},
        {"answers": {}, "usage": {"total_input_tokens": -1}},
        {"answers": {}, "usage": {}},
        {"prompt_feedback": None, "usage": {"total_input_tokens": 40}},
        {"answers": {"damaged": {"type": "noul", "noul": "not a probability"}}},
        {"answers": {"action": {"type": "choice", "choice": "replace", "probabilities": {"replace": 1.0}}}},
    ],
)
def test_invalid_provider_response_uses_existing_500_contract(
    request_ir: DecisionsIRRequest,
    payload: Mapping[str, object],
) -> None:
    with pytest.raises(DecisionsResponseValidationError) as error:
        GeminiDecisionsConfig().transform_decisions_response(
            "gemini-decision-1",
            "gemini",
            httpx.Response(200, json=payload),
            request_ir,
        )
    assert error.value.status_code == 500


@pytest.mark.parametrize("base", ["https://example.com", "https://example.com/v1beta", "https://example.com/v1beta/"])
def test_url_and_key_auth_do_not_use_model_rpc_or_bearer_token(base: str) -> None:
    config: Final = GeminiDecisionsConfig()
    assert config.get_complete_url(base, "gemini-decision-1") == "https://example.com/v1beta/decisions"
    assert config.validate_environment(
        {"Authorization": "Bearer wrong", "X-Goog-Api-Key": "wrong", "X-Trace": "trace"},
        "gemini-decision-1",
        "test-key",
        {},
    ) == {"x-goog-api-key": "test-key", "Content-Type": "application/json", "X-Trace": "trace"}


@pytest.mark.parametrize("key_env", ("GEMINI_API_KEY", "GOOGLE_API_KEY"))
@pytest.mark.parametrize("api_key", (None, ""))
def test_custom_base_requires_its_own_key(monkeypatch: pytest.MonkeyPatch, key_env: str, api_key: str | None) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv(key_env, "shared-google-key")
    with pytest.raises(ValueError, match="explicit api_key"):
        GeminiDecisionsConfig().resolve_connection("https://gateway.example", api_key)


@pytest.mark.parametrize("key_env", ("GEMINI_API_KEY", "GOOGLE_API_KEY"))
def test_default_base_uses_environment_key_and_custom_base_uses_explicit_key(
    monkeypatch: pytest.MonkeyPatch, key_env: str
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_BASE", raising=False)
    monkeypatch.setenv(key_env, "shared-google-key")
    config: Final = GeminiDecisionsConfig()
    assert config.resolve_connection(None, None) == (
        "https://generativelanguage.googleapis.com",
        "shared-google-key",
    )
    assert config.resolve_connection("https://gateway.example", "gateway-key") == (
        "https://gateway.example",
        "gateway-key",
    )
    monkeypatch.setenv("GEMINI_API_BASE", "https://configured-gateway.example")
    assert config.resolve_connection(None, None) == ("https://configured-gateway.example", "shared-google-key")


def test_box_questions_are_rejected_by_transformation_and_public_sdk() -> None:
    request: Final = systemone_request_to_ir(
        DecisionsRequestBody.model_validate(
            {
                "state": "Find mug",
                "questions": {"mug": {"type": "box", "instructions": "Find mug"}},
            }
        )
    )
    assert isinstance(
        GeminiDecisionsConfig().transform_decisions_request("gemini-decision-1", request, "gemini"),
        UnsupportedDecisionsRequest,
    )
    with pytest.raises(litellm.BadRequestError) as error:
        litellm.systemone(
            model="gemini/gemini-decision-1",
            state="Find mug",
            questions={"mug": {"type": "box", "instructions": "Find mug"}},
            api_key="test-key",
        )
    assert error.value.status_code == 400


def test_empty_systemone_questions_are_rejected_before_provider_call() -> None:
    with pytest.raises(litellm.BadRequestError) as error:
        litellm.systemone(model="gemini/gemini-decision-1", state="mug", questions={}, api_key="test-key")
    assert error.value.status_code == 400


def test_empty_decisions_questions_are_rejected_before_provider_call() -> None:
    with pytest.raises(litellm.BadRequestError) as error:
        litellm.decisions(model="gemini/gemini-decision-1", input="mug", questions=[], api_key="test-key")
    assert error.value.status_code == 400


def test_message_captions_keep_their_position_next_to_each_image() -> None:
    request: Final = openai_request_to_ir(
        OpenAIDecisionRequestBody.model_validate(
            {
                "model": "gemini/gemini-decision-1",
                "input": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": "Before"},
                            {"type": "input_image", "image_url": "data:image/png;base64,YQ=="},
                            {"type": "input_text", "text": "After"},
                            {"type": "input_image", "image_url": "data:image/png;base64,Yg=="},
                        ],
                    },
                    {"role": "user", "content": "Done"},
                ],
                "questions": [{"type": "predicate", "instructions": "Did it change?"}],
            }
        )
    )
    transformed: Final = GeminiDecisionsConfig().transform_decisions_request("gemini-decision-1", request, "gemini")
    assert not isinstance(transformed, UnsupportedDecisionsRequest)
    assert transformed["input"] == (
        {"type": "text", "text": "Before"},
        {"type": "image", "data": "YQ==", "mime_type": "image/png"},
        {"type": "text", "text": "After"},
        {"type": "image", "data": "Yg==", "mime_type": "image/png"},
        {"type": "text", "text": "Done"},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("api", "request_kwargs"),
    [
        ("systemone", {"state": "cracked mug", "questions": {"damaged": {"type": "noul", "instructions": "Damaged?"}}}),
        (
            "decisions",
            {
                "input": "cracked mug",
                "questions": [{"type": "predicate", "name": "damaged", "instructions": "Damaged?"}],
            },
        ),
    ],
    ids=("systemone", "decisions"),
)
async def test_both_request_shapes_name_the_model_gemini_leaves_out_of_its_answer(
    api: str, request_kwargs: Mapping[str, object], respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    respx_mock.post("https://generativelanguage.googleapis.com/v1beta/decisions").respond(
        json={"answers": {"damaged": {"type": "noul", "noul": 0.9, "confidence": 0.9}}}
    )

    response: Final = await getattr(litellm, f"a{api}")(
        model="gemini/gemini-decision-1", api_key="test-key", **request_kwargs
    )

    assert response.model == "gemini/gemini-decision-1"


def test_input_file_parts_keep_their_position_for_inline_and_url_pdfs() -> None:
    request: Final = openai_request_to_ir(
        OpenAIDecisionRequestBody.model_validate(
            {
                "model": "gemini/gemini-decision-2",
                "input": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": "Invoice:"},
                            {
                                "type": "input_file",
                                "file_data": "DATA:APPLICATION/PDF;base64,JVBERi0=",
                                "filename": "invoice.pdf",
                            },
                            {"type": "input_text", "text": "Receipt:"},
                            {"type": "input_file", "file_url": "https://example.com/receipt.pdf"},
                        ],
                    }
                ],
                "questions": [{"type": "predicate", "name": "is_invoice", "instructions": "Is this an invoice?"}],
            }
        )
    )
    transformed: Final = GeminiDecisionsConfig().transform_decisions_request("gemini-decision-2", request, "gemini")
    assert not isinstance(transformed, UnsupportedDecisionsRequest)
    assert transformed["input"] == (
        {"type": "text", "text": "Invoice:"},
        {"type": "document", "data": "JVBERi0=", "mime_type": "application/pdf"},
        {"type": "text", "text": "Receipt:"},
        {"type": "document", "uri": "https://example.com/receipt.pdf", "mime_type": "application/pdf"},
    )


def test_systemone_documents_translate_data_url_https_url_and_base64_object() -> None:
    request: Final = systemone_request_to_ir(
        DecisionsRequestBody.model_validate(
            {
                "state": "Review the attached PDFs.",
                "documents": [
                    "data:application/pdf;base64,JVBERi0=",
                    "https://example.com/contract.pdf",
                    {"content_type": "application/pdf", "base64": "JVBERi0x"},
                ],
                "questions": {"signed": {"type": "noul", "instructions": "Is it signed?"}},
            }
        )
    )
    transformed: Final = GeminiDecisionsConfig().transform_decisions_request("gemini-decision-2", request, "gemini")
    assert not isinstance(transformed, UnsupportedDecisionsRequest)
    assert transformed["input"] == (
        {"type": "text", "text": "Review the attached PDFs."},
        {"type": "document", "data": "JVBERi0=", "mime_type": "application/pdf"},
        {"type": "document", "uri": "https://example.com/contract.pdf", "mime_type": "application/pdf"},
        {"type": "document", "data": "JVBERi0x", "mime_type": "application/pdf"},
    )


@pytest.mark.parametrize(
    "message",
    [
        {"role": "user", "content": [{"type": "input_file"}]},
        {
            "role": "user",
            "content": [
                {
                    "type": "input_file",
                    "file_data": "data:application/pdf;base64,JVBERi0=",
                    "file_url": "https://example.com/a.pdf",
                }
            ],
        },
        {"role": "user", "content": [{"type": "input_file", "file_data": "data:text/plain;base64,YQ=="}]},
        {"role": "developer", "content": [{"type": "input_file", "file_url": "https://example.com/a.pdf"}]},
    ],
    ids=("neither_source", "both_sources", "non_pdf_mime", "developer_role"),
)
def test_invalid_input_file_parts_are_rejected_with_bad_request(message: Mapping[str, object]) -> None:
    with pytest.raises(litellm.BadRequestError) as error:
        litellm.decisions(
            model="gemini/gemini-decision-2",
            input=[message],
            questions=[{"type": "predicate", "instructions": "Is this an invoice?"}],
            api_key="test-key",
        )
    assert error.value.status_code == 400


def test_non_pdf_provider_rejects_input_file_and_documents_and_drops_when_drop_params_is_set() -> None:
    with pytest.raises(litellm.UnsupportedParamsError, match="input_file"):
        litellm.decisions(
            model="openai/gpt-6-luna",
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "Check PDF"},
                        {"type": "input_file", "file_data": "data:application/pdf;base64,JVBERi0="},
                    ],
                }
            ],
            questions=[{"type": "predicate", "instructions": "Is this an invoice?"}],
            api_key="test-key",
        )

    with pytest.raises(litellm.UnsupportedParamsError, match="documents"):
        litellm.systemone(
            model="openai/gpt-6-luna",
            state="Check PDF",
            documents=["data:application/pdf;base64,JVBERi0="],
            questions={"invoice": {"type": "noul", "instructions": "Is this an invoice?"}},
            api_key="test-key",
        )

    with pytest.raises(litellm.BadRequestError, match="leaves no input to decide on"):
        litellm.decisions(
            model="openai/gpt-6-luna",
            input=[
                {
                    "role": "user",
                    "content": [{"type": "input_file", "file_data": "data:application/pdf;base64,JVBERi0="}],
                }
            ],
            questions=[{"type": "predicate", "instructions": "Is this an invoice?"}],
            drop_params=True,
            api_key="test-key",
        )


def test_router_media_filter_recognizes_input_file_and_documents() -> None:
    from litellm.decisions.call import deployment_refuses_media
    from litellm.router_rust.steps.precall import routed_decision_input
    from litellm.router_rust.steps.precall import request_carries_file_input

    file_only_input: Final = [
        {"role": "user", "content": [{"type": "input_file", "file_data": "data:application/pdf;base64,JVBERi0="}]}
    ]
    assert request_carries_file_input(file_only_input) is True
    assert request_carries_file_input([{"role": "user", "content": [{"type": "input_text", "text": "hi"}]}]) is False

    parsed_input: Final = routed_decision_input(file_only_input)
    assert parsed_input is not None
    assert (
        deployment_refuses_media(
            "gemini-decision-2", "gemini", {}, {}, audio=False, videos=False, decision_input=parsed_input
        )
        is False
    )
    assert (
        deployment_refuses_media("gpt-6-luna", "openai", {}, {}, audio=False, videos=False, decision_input=parsed_input)
        is True
    )
    assert (
        deployment_refuses_media(
            "gpt-6-luna",
            "openai",
            {},
            {"drop_params": True},
            audio=False,
            videos=False,
            decision_input=parsed_input,
        )
        is True
    )
    assert (
        deployment_refuses_media(
            "gemini-decision-2", "gemini", {}, {}, audio=False, videos=False, documents=True, decision_input=None
        )
        is False
    )
    assert (
        deployment_refuses_media(
            "gpt-6-luna", "openai", {}, {}, audio=False, videos=False, documents=True, decision_input=None
        )
        is True
    )


def test_drop_params_keeps_request_when_supported_pdf_documents_survive() -> None:
    from litellm.decisions.call import OpenAIDecisionRequestFields, deployment_refuses_media, prepare_call
    from litellm.router_rust.steps.precall import routed_decision_input

    json_only_input: Final = [{"role": "user", "content": [{"type": "input_json", "data": {"amount": 42}}]}]
    parsed_input: Final = routed_decision_input(json_only_input)
    assert parsed_input is not None
    assert (
        deployment_refuses_media(
            "gemini-decision-2",
            "gemini",
            {},
            {"drop_params": True},
            audio=False,
            videos=False,
            documents=True,
            decision_input=parsed_input,
        )
        is False
    )

    prepared: Final = prepare_call(
        model="gemini/gemini-decision-2",
        fields=OpenAIDecisionRequestFields(
            input=json_only_input,
            questions=[{"type": "predicate", "name": "ok", "instructions": "Valid?"}],
            documents=["data:application/pdf;base64,JVBERi0="],
        ),
        safety_identifier=None,
        api_key="test-key",
        api_base=None,
        timeout=None,
        custom_llm_provider=None,
        extra_headers=None,
        kwargs={"drop_params": True},
    )
    transformed: Final = prepared.provider_config.transform_decisions_request(
        prepared.model, prepared.ir_request, prepared.custom_llm_provider
    )
    assert isinstance(transformed, Mapping)
    assert transformed["input"] == ({"type": "document", "data": "JVBERi0=", "mime_type": "application/pdf"},)


def test_public_sdk_functions_append_documents_after_existing_parameters() -> None:
    import inspect

    from litellm.decisions.main import adecisions, decisions
    from litellm.systemone.main import asystemone, systemone

    for fn in (systemone, asystemone):
        params = list(inspect.signature(fn).parameters)
        assert params.index("assets") < params.index("documents"), params
    for fn in (decisions, adecisions):
        params = list(inspect.signature(fn).parameters)
        assert params.index("prompt_cache_options") < params.index("documents"), params
