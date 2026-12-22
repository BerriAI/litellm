import re
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from pydantic import TypeAdapter, ValidationError

from litellm.litellm_core_utils.url_utils import join_api_base

DATABRICKS_AI_DECIDE_MODEL: Final = "ai_decide"
_AI_DECIDE_PATH: Final = "/api/2.0/ai-functions/ai-decide"
_SERVING_ENDPOINT_NAME: Final = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]*")
_MAPPING_ADAPTER: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])


def is_ai_decide_model(model: str) -> bool:
    return model == DATABRICKS_AI_DECIDE_MODEL


def validate_databricks_decisions_model(model: str) -> str:
    if is_ai_decide_model(model) or _SERVING_ENDPOINT_NAME.fullmatch(model) is not None:
        return model
    raise ValueError(
        f"Databricks decisions model must be {DATABRICKS_AI_DECIDE_MODEL!r} (the ai_decide AI Function) or a bare "
        "serving endpoint name (letters, digits, '-', '_' and '.', with no '/', '?', '#', spaces, or a leading '.'), "
        "e.g. databricks-openjev-qwen35-4b"
    )


def _workspace_host(api_base: str) -> str:
    return api_base.rstrip("/").removesuffix("/serving-endpoints")


def databricks_decisions_url(api_base: str, model: str) -> str:
    if is_ai_decide_model(model):
        return join_api_base(_workspace_host(api_base), _AI_DECIDE_PATH)
    return join_api_base(api_base, f"{validate_databricks_decisions_model(model)}/invocations")


def mapping_or_none(value: object) -> Mapping[str, object] | None:
    try:
        return _MAPPING_ADAPTER.validate_python(value)
    except ValidationError:
        return None


def _systemone_answer(answer: object) -> object:
    fields: Final = mapping_or_none(answer)
    if fields is None or fields.get("type") != "noul" or "probability" not in fields:
        return answer
    return MappingProxyType(
        {**{key: value for key, value in fields.items() if key != "probability"}, "noul": fields["probability"]}
    )


def ai_decide_response(payload: Mapping[str, object]) -> Mapping[str, object]:
    response: Final = mapping_or_none(payload.get("response"))
    answers: Final = None if response is None else mapping_or_none(response.get("answers"))
    if response is None or answers is None:
        return payload
    return MappingProxyType(
        {
            **{key: value for key, value in payload.items() if key != "response"},
            **response,
            "answers": MappingProxyType({key: _systemone_answer(answer) for key, answer in answers.items()}),
        }
    )
