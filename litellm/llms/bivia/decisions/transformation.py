import json
from collections.abc import Mapping
from typing import Final

import litellm
from litellm.llms.base_llm.decisions.transformation import BaseDecisionsConfig
from litellm.types.decisions import DecisionsIRRequest, DecisionsIRResponse, UnsupportedDecisionsRequest

_DATA_URL_PREFIX: Final = "data:"
_DEFAULT_API_BASE: Final = "https://api.articul8.ai/bivia"
_DEFAULT_INPUT_COST_PER_TOKEN: Final = 4.2e-08
_MAX_IMAGES: Final = 16
_MAX_IMAGE_BYTES: Final = 25 * 1024 * 1024
_URL_SAFE_TO_STANDARD_BASE64: Final = str.maketrans("-_", "+/")


def _normalize_b64(data: str) -> str:
    return data.translate(_URL_SAFE_TO_STANDARD_BASE64)


def _bivia_media_ref(item: object, default_mime: str) -> object:
    if isinstance(item, str):
        if item.lower().startswith(_DATA_URL_PREFIX):
            header, _, data = item[len(_DATA_URL_PREFIX) :].partition(",")
            mime: Final = header.split(";", 1)[0].strip().lower() or default_mime
            return {"b64": _normalize_b64(data), "mime": mime}
        return {"url": item}
    if isinstance(item, Mapping):
        if "url" in item:
            return dict(item)
        if "b64" in item:
            b64_val = item["b64"]
            return {**item, "b64": _normalize_b64(b64_val) if isinstance(b64_val, str) else b64_val}
        if "base64" in item:
            mime_val = item.get("content_type") or item.get("mime") or default_mime
            b64_val = item["base64"]
            return {"b64": _normalize_b64(b64_val) if isinstance(b64_val, str) else b64_val, "mime": mime_val}
    return item


def _fold_noul_criteria_into_instructions(question: Mapping[str, object]) -> Mapping[str, object]:
    instructions = question.get("instructions")
    if isinstance(instructions, str) and instructions.strip():
        return question
    criteria = question.get("criteria")
    if criteria is None:
        return question
    if isinstance(criteria, Mapping):
        parts = [f"{k}: {v}" for k, v in criteria.items()]
        folded = "; ".join(parts)
    else:
        folded = str(criteria)
    return {**question, "instructions": folded}


def _bivia_question(question: object) -> object:
    if not isinstance(question, Mapping):
        return question
    q_type = question.get("type")
    if q_type == "score" and "levels" not in question and isinstance(question.get("criteria"), list):
        return {
            **{k: v for k, v in question.items() if k != "criteria"},
            "levels": question["criteria"],
        }
    if q_type == "noul":
        return _fold_noul_criteria_into_instructions(question)
    return question


def _is_abstained_answer(answer: object) -> bool:
    if not isinstance(answer, Mapping):
        return False
    if answer.get("abstain") is True or answer.get("abstained") is True:
        return True
    answer_type: Final = answer.get("type")
    if answer_type == "choice":
        return answer.get("choice") is None or answer.get("confidence") is None
    if answer_type == "score":
        return answer.get("score") is None or answer.get("confidence") is None
    if answer_type == "box":
        return answer.get("box") is None
    if answer_type == "noul":
        return answer.get("noul") is None
    return False


def _normalize_bivia_score_answer(answer: object) -> object:
    """Ensure score answers use LiteLLM's 0..len(levels)-1 expected-index scale.

    Bivia's /v1/systemone may return score normalized in [0, 1] for 3+ levels;
    when probabilities over 0..N-1 are present and the reported score matches the
    normalized [0, 1] scale rather than the 0..N-1 expected index, rescale it.
    """
    if not isinstance(answer, Mapping) or answer.get("type") != "score":
        return answer
    score = answer.get("score")
    probabilities = answer.get("probabilities")
    if not isinstance(score, (int, float)) or isinstance(score, bool) or not isinstance(probabilities, Mapping):
        return answer
    n_levels = len(probabilities)
    if n_levels < 3:
        return answer
    try:
        expected_index = sum(int(k) * float(p) for k, p in probabilities.items())
    except (TypeError, ValueError):
        return answer
    score_f = float(score)
    if 0.0 <= score_f <= 1.0 and abs(score_f * (n_levels - 1) - expected_index) < abs(score_f - expected_index):
        return {**answer, "score": expected_index}
    return answer


class BiviaDecisionsConfig(BaseDecisionsConfig):
    api_key_env = ("A8_API_KEY", "BIVIA_API_KEY")
    api_base_env = ("BIVIA_API_BASE",)
    supports_images = True
    max_images = _MAX_IMAGES
    max_image_bytes = _MAX_IMAGE_BYTES

    def get_default_api_base(self) -> str | None:
        return _DEFAULT_API_BASE

    def supports_assets(self, headers: Mapping[str, str]) -> bool:
        return True

    def provider_reported_cost(self, response: DecisionsIRResponse) -> float | None:
        if response.usage is None:
            return None
        billable: Final = response.usage.extra.get("billable_tokens")
        if not isinstance(billable, int) or isinstance(billable, bool) or billable <= 0:
            return None
        model_info = litellm.model_cost.get(f"bivia/{response.model}") or litellm.model_cost.get("bivia/dec-1")
        rate = (
            float(model_info["input_cost_per_token"])
            if isinstance(model_info, Mapping) and isinstance(model_info.get("input_cost_per_token"), (int, float))
            else _DEFAULT_INPUT_COST_PER_TOKEN
        )
        return billable * rate

    def transform_decisions_request(
        self,
        model: str,
        request: DecisionsIRRequest,
        custom_llm_provider: str,
    ) -> Mapping[str, object] | UnsupportedDecisionsRequest:
        transformed: Final = super().transform_decisions_request(model, request, custom_llm_provider)
        if isinstance(transformed, UnsupportedDecisionsRequest):
            return transformed

        body: Final[dict[str, object]] = dict(transformed)
        state = body.get("state")
        if state is not None and not isinstance(state, str):
            body["state"] = json.dumps(state)

        questions = body.get("questions")
        if isinstance(questions, Mapping):
            body["questions"] = {name: _bivia_question(q) for name, q in questions.items()}

        images = body.get("images")
        if isinstance(images, list):
            body["images"] = [_bivia_media_ref(img, "image/png") for img in images]

        audio = body.get("audio")
        if isinstance(audio, list):
            body["audio"] = [_bivia_media_ref(clip, "audio/wav") for clip in audio]

        return body

    def unwrap_response(self, payload: object) -> object:
        if not isinstance(payload, Mapping):
            return payload
        answers = payload.get("answers")
        if not isinstance(answers, Mapping):
            return payload
        normalized_answers: Final = {
            name: _normalize_bivia_score_answer(answer)
            for name, answer in answers.items()
            if not _is_abstained_answer(answer)
        }
        return {**payload, "answers": normalized_answers}
