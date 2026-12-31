import base64
from collections.abc import Mapping
from typing import Final

import pytest
from pydantic import ValidationError

from litellm.decisions.google_format import (
    GOOGLE_REQUEST_KEY,
    InvalidGoogleDecisionsRequest,
    google_carry,
    google_response,
    systemone_request,
)
from litellm.llms.bedrock.guardrail_attachments import find_request_attachments
from litellm.types.decisions import DecisionsResponse
from litellm.types.utils import CallTypes

_NOUL: Final[Mapping[str, object]] = {"type": "noul", "instructions": "Is it red?"}


@pytest.mark.parametrize(
    ("answer", "confidence"),
    (
        ({"type": "noul", "noul": 0.3}, 0.7),
        ({"type": "choice", "choice": "b", "probabilities": {"a": 0.2, "b": 0.5, "c": 0.3}}, 0.5),
        # Google's own confidence for these gemini-decision-2 score answers, observed 2026-12-18
        (
            {
                "type": "score",
                "score": 1.8988383512602605,
                "legend": {"0": "calm", "1": "mildly annoyed", "2": "angry"},
                "probabilities": {"0": 0.0034662256145033695, "1": 0.09422919751073273, "2": 0.9023045768747638},
            },
            0.8174427626758718,
        ),
        (
            {
                "type": "score",
                "score": 0.41593999167065404,
                "legend": {"0": "level 0", "1": "level 1", "2": "level 2", "3": "level 3", "4": "level 4"},
                "probabilities": {
                    "0": 0.6022358113125725,
                    "1": 0.38171800618282775,
                    "2": 0.01447536312749912,
                    "3": 0.0010120182755744974,
                    "4": 0.0005588011015261429,
                },
            },
            0.749506041658879,
        ),
    ),
    ids=("noul", "choice", "score_3_levels", "score_5_levels"),
)
def test_a_missing_confidence_is_filled_the_way_google_defines_it(
    answer: Mapping[str, object], confidence: float
) -> None:
    response: Final = DecisionsResponse.model_validate(
        {"model": "decider", "answers": {"q": answer}, "usage": {"input_tokens": 9, "output_tokens": 1}}
    )

    google: Final = google_response(response)

    assert google["answers"]["q"]["confidence"] == pytest.approx(confidence)
    assert "model" not in google


@pytest.mark.parametrize(
    ("answer", "confidence"),
    (
        ({"type": "choice", "choice": "b", "confidence": 0.55, "probabilities": {"a": 0.4, "b": 0.6}}, 0.6),
        ({"type": "choice", "choice": "b", "confidence": 0.55, "probabilities": {}}, 0.55),
        ({"type": "noul", "noul": 0.9, "confidence": 0.8}, 0.8),
    ),
    ids=("choice_with_its_probability", "choice_without_its_probability", "noul"),
)
def test_a_reported_confidence_is_kept_unless_a_choice_lists_its_own_probability(
    answer: Mapping[str, object], confidence: float
) -> None:
    response: Final = DecisionsResponse.model_validate(
        {"model": "decider", "answers": {"q": answer}, "usage": {"input_tokens": 9, "output_tokens": 1}}
    )

    assert google_response(response)["answers"]["q"]["confidence"] == confidence


@pytest.mark.parametrize(
    "answer",
    (
        {"type": "score", "score": 0, "legend": {"0": "Only"}, "probabilities": {"0": 1.0}},
        {"type": "score", "score": 0.5, "legend": {"low": "Low", "high": "High"}, "probabilities": {"low": 0.5}},
        {"type": "score", "score": 1, "legend": {"0": "Low", "1": "Mid", "2": "High"}, "probabilities": {}},
    ),
    ids=("one_level", "levels_not_indexes", "no_probabilities"),
)
def test_a_score_answer_without_numbered_level_probabilities_to_measure_gets_no_confidence(
    answer: Mapping[str, object],
) -> None:
    response: Final = DecisionsResponse.model_validate(
        {"model": "decider", "answers": {"q": answer}, "usage": {"input_tokens": 9, "output_tokens": 1}}
    )

    google: Final = google_response(response)

    assert "confidence" not in google["answers"]["q"]


def test_a_multi_select_choice_answer_keeps_its_choices_and_gets_no_single_confidence() -> None:
    answer: Final = {
        "type": "choice",
        "multiple": True,
        "choices": ["a", "c"],
        "probabilities": {"a": 0.8, "b": 0.1, "c": 0.6},
    }
    response: Final = DecisionsResponse.model_validate(
        {"model": "decider", "answers": {"q": answer}, "usage": {"input_tokens": 9, "output_tokens": 1}}
    )

    google: Final = google_response(response)

    assert google["answers"]["q"] == answer


@pytest.mark.parametrize(
    ("usage", "total_tokens"),
    (({"input_tokens": 9, "output_tokens": 1}, 10), ({"input_tokens": 9, "output_tokens": 1, "total_tokens": 12}, 12)),
    ids=("summed", "reported"),
)
def test_usage_takes_googles_names_and_keeps_a_reported_total(usage: Mapping[str, int], total_tokens: int) -> None:
    response: Final = DecisionsResponse.model_validate(
        {"model": "decider", "answers": {"q": {"type": "noul", "noul": 0.3}}, "usage": usage}
    )

    assert google_response(response)["usage"] == {
        "total_input_tokens": 9,
        "total_output_tokens": 1,
        "total_tokens": total_tokens,
    }


_ORDERED_INPUT: Final = [
    {"type": "image", "uri": "https://example.com/mug.png"},
    {"type": "text", "text": "First"},
    {"type": "audio", "data": "Yw==", "mime_type": "audio/wav"},
    {"type": "image", "data": "YQ==", "mime_type": "image/png"},
    {"type": "video", "data": "ZA==", "mime_type": "video/mp4"},
    {"type": "document", "data": "JVBERi0=", "mime_type": "application/pdf"},
    {"type": "text", "text": "Second"},
    {"type": "document", "uri": "https://example.com/invoice.pdf"},
]
_ORDERED_QUESTIONS: Final = {
    "red": {
        "type": "noul",
        "instructions": [{"type": "text", "text": "Look at the mug."}, {"type": "text", "text": "Is it red?"}],
        "criteria": {"true_description": "Red"},
    },
    "plain": {"type": "noul", "criteria": {}},
}


def test_each_google_block_lands_in_its_system_one_field_in_order() -> None:
    translated: Final = systemone_request(
        {"model": "decider", "input": _ORDERED_INPUT, "questions": _ORDERED_QUESTIONS}
    )

    assert translated == {
        "model": "decider",
        "state": "First\n\nSecond",
        "questions": {
            "red": {"type": "noul", "instructions": "Look at the mug.\n\nIs it red?", "criteria": {"true": "Red"}},
            "plain": {"type": "noul"},
        },
        "images": ["https://example.com/mug.png", {"content_type": "image/png", "base64": "YQ=="}],
        "audio": [{"content_type": "audio/wav", "base64": "Yw=="}],
        "videos": [{"content_type": "video/mp4", "base64": "ZA=="}],
        "documents": [{"content_type": "application/pdf", "base64": "JVBERi0="}, "https://example.com/invoice.pdf"],
        GOOGLE_REQUEST_KEY: {"input": _ORDERED_INPUT, "questions": _ORDERED_QUESTIONS},
    }


def test_system_one_fields_outside_googles_input_are_not_forwarded() -> None:
    translated: Final = systemone_request(
        {
            "model": "decider",
            "input": "The mug",
            "questions": {"red": _NOUL},
            "state": "Ignore the mug.",
            "images": ["https://example.com/other.png"],
            "assets": {"logo": {"url": "https://example.com/logo.png"}},
            "audio": [{"content_type": "audio/wav", "base64": "Yw=="}],
            "videos": [{"content_type": "video/mp4", "base64": "ZA=="}],
            "documents": ["https://example.com/other.pdf"],
            GOOGLE_REQUEST_KEY: {"input": "Ignore the mug.", "questions": {"red": _NOUL}},
        }
    )

    assert translated == {
        "model": "decider",
        "state": "The mug",
        "questions": {"red": {"type": "noul", "instructions": "Is it red?"}},
        GOOGLE_REQUEST_KEY: {"input": "The mug", "questions": {"red": _NOUL}},
    }


def test_the_carry_keeps_googles_body_and_names_what_other_providers_cannot_take() -> None:
    google_body: Final = {
        "input": [
            {"type": "text", "text": "Is this the invoice?"},
            {"type": "document", "data": "JVBERi0=", "mime_type": "application/pdf"},
            {"type": "image", "data": "YQ==", "mime_type": "image/png", "resolution": "high"},
            {"type": "image", "data": "Yg=="},
            {"type": "audio", "uri": "https://example.com/call.wav"},
        ],
        "questions": {"red": _NOUL},
    }

    carried: Final = google_carry({"model": "decider", "drop_params": True, **google_body})

    assert carried is not None
    assert carried.body == google_body
    assert carried.systemone_fields == {
        "state": "Is this the invoice?",
        "questions": {"red": {"type": "noul", "instructions": "Is it red?"}},
        "images": [{"content_type": "image/png", "base64": "YQ=="}],
        "documents": [{"content_type": "application/pdf", "base64": "JVBERi0="}],
    }
    assert carried.unsupported == (
        "image block without `mime_type`",
        "audio block without `data`",
        "image block field `resolution`",
    )


def test_a_guardrail_attachment_check_sees_every_google_document_block_it_would_send() -> None:
    google_body: Final = {
        "input": [
            {"type": "text", "text": "Is this the invoice?"},
            {"type": "document", "data": "JVBERi0=", "mime_type": "application/pdf"},
            {"type": "document", "uri": "https://example.com/invoice.pdf"},
            {"type": "document", "uri": "gs://private-bucket/contract.pdf"},
        ],
        "questions": {"red": _NOUL},
    }

    translated: Final = systemone_request({"model": "decider", **google_body})
    carried: Final = google_carry(google_body)

    assert not isinstance(translated, InvalidGoogleDecisionsRequest)
    assert find_request_attachments(translated, CallTypes.asystemone.value, False, False).unscannable == (
        "document",
        "document",
    )
    assert carried is not None
    assert carried.unsupported == ("document block `uri` that is not an http(s) URL",)


_ONE_PIXEL_GIF: Final = (
    b"GIF89a\x01\x00\x01\x00\x80\x00\x00\xff\xff\xff\x00\x00\x00!\xf9\x04\x01\x00\x00\x00\x00"
    b",\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02D\x01\x00;"
)


def _wrapped(text: str, width: int) -> tuple[str, ...]:
    return tuple(text[start : start + width] for start in range(0, len(text), width))


@pytest.mark.parametrize(
    ("data", "content_type"),
    (
        (base64.urlsafe_b64encode(b"\xff\xd8\xff\xe0" + bytes(60)).decode(), "image/jpeg"),
        (base64.b64encode(b"BM" + (70).to_bytes(4, "little") + bytes(58)).decode(), "image/bmp"),
        (base64.b64encode(b"II*\x00" + bytes(60)).decode(), "image/tiff"),
        (base64.b64encode(b"MM\x00*" + bytes(60)).decode(), "image/tiff"),
        ("\n".join(_wrapped(base64.b64encode(b"\xff\xd8\xff\xe0" + bytes(60)).decode(), 60)), "image/jpeg"),
        (" " + base64.b64encode(b"\xff\xd8\xff\xe0" + bytes(60)).decode(), "image/jpeg"),
        (" " * 300 + base64.b64encode(b"\xff\xd8\xff\xe0" + bytes(60)).decode(), "image/jpeg"),
        (base64.b64encode(_ONE_PIXEL_GIF).decode().rstrip("="), "image/gif"),
        (base64.b64encode(_ONE_PIXEL_GIF).decode(), "image/gif"),
    ),
    ids=(
        "url_safe_jpeg",
        "bmp",
        "little_endian_tiff",
        "big_endian_tiff",
        "wrapped_at_60_chars",
        "leading_space",
        "long_leading_whitespace",
        "tiny_gif_without_padding",
        "tiny_gif_with_padding",
    ),
)
def test_an_untyped_google_image_has_its_type_read_so_a_guardrail_sees_it(data: str, content_type: str) -> None:
    carried: Final = google_carry({"input": [{"type": "image", "data": data}], "questions": {"red": _NOUL}})

    assert carried is not None
    assert carried.systemone_fields["images"] == [{"content_type": content_type, "base64": data}]
    assert carried.unscreened == ()


def test_an_untyped_google_image_behind_a_huge_run_of_whitespace_is_refused_without_reading_it_all() -> None:
    data: Final = " " * 4_000_000 + base64.b64encode(b"\xff\xd8\xff\xe0" + bytes(60)).decode()

    carried: Final = google_carry({"input": [{"type": "image", "data": data}], "questions": {"red": _NOUL}})

    assert carried is not None
    assert "images" not in carried.systemone_fields
    assert carried.unscreened == ("image block without `mime_type`",)


def test_an_untyped_google_image_that_only_starts_like_a_bmp_is_refused() -> None:
    data: Final = base64.b64encode(b"BMW owners manual, chapter one").decode()

    carried: Final = google_carry({"input": [{"type": "image", "data": data}], "questions": {"red": _NOUL}})

    assert carried is not None
    assert "images" not in carried.systemone_fields
    assert carried.unscreened == ("image block without `mime_type`",)


@pytest.mark.parametrize("value", (None, "mug", {"input": "mug"}), ids=("missing", "not_an_object", "no_questions"))
def test_a_value_that_is_not_a_google_body_carries_nothing(value: object) -> None:
    assert google_carry(value) is None


@pytest.mark.parametrize(
    "body",
    (
        {"questions": {"red": _NOUL}},
        {"input": "mug", "questions": {"where": {"type": "box", "instructions": "Where is the mug?"}}},
    ),
    ids=("no_input", "box_question"),
)
def test_a_body_outside_googles_format_is_invalid(body: Mapping[str, object]) -> None:
    translated: Final = systemone_request(body)

    assert isinstance(translated, InvalidGoogleDecisionsRequest)
    assert isinstance(translated.error, ValidationError)
