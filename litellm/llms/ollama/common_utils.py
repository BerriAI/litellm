import base64
import io
from collections.abc import Iterable, Mapping, Sequence
from typing import Final, Protocol, overload

import httpx
from openai.types.chat import ChatCompletionChunk
from pydantic import BaseModel, TypeAdapter

import litellm
from litellm import verbose_logger
from litellm._uuid import uuid
from litellm.constants import (
    OLLAMA_PROVIDERS,
    RUNTIME_MODEL_INFO_LATE_ANSWER_TIMEOUT_SECONDS,
    RUNTIME_MODEL_INFO_LOOKUP_CACHE_SIZE,
    RUNTIME_MODEL_INFO_LOOKUP_CONNECT_TIMEOUT_SECONDS,
    RUNTIME_MODEL_INFO_LOOKUP_TIMEOUT_SECONDS,
)
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, require_attributes
from litellm.litellm_core_utils.model_cost_table import (
    AliasedCostEntry,
    AnsweredLate,
    FailedLookup,
    LookupUnanswered,
    VersionCached,
    published,
)
from litellm.litellm_core_utils.reasoning_effort_utils import warn_dropped_reasoning
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.types.llms.openai import ChatCompletionUsageBlock
from litellm.types.utils import ModelInfoBase, ModelResponse, ModelResponseStream, PromptTokensDetailsWrapper

_PROVIDER_FIELDS: Final = TypeAdapter(dict[str, object])
_THINK_ON_EFFORTS: Final = frozenset({"low", "medium", "high"})
_THINK_OFF_REASON: Final = "Ollama takes think only as on or off, and litellm maps this level to off."
_DECODED_JSON: Final = TypeAdapter(object)
_MODEL_INFO_LOOKUP_TIMEOUT: Final = httpx.Timeout(
    RUNTIME_MODEL_INFO_LATE_ANSWER_TIMEOUT_SECONDS, connect=RUNTIME_MODEL_INFO_LOOKUP_CONNECT_TIMEOUT_SECONDS
)


def cached_prompt_tokens_details(cached_tokens: object, prompt_eval_count: object) -> PromptTokensDetailsWrapper | None:
    if type(cached_tokens) is not int or type(prompt_eval_count) is not int:
        return None
    capped: Final = min(cached_tokens, prompt_eval_count)
    return PromptTokensDetailsWrapper(cached_tokens=capped) if capped > 0 else None


def done_chunk_usage(
    chunk: Mapping[str, object], prompt_tokens: int, completion_tokens: int
) -> ChatCompletionUsageBlock:
    details: Final = cached_prompt_tokens_details(chunk.get("prompt_eval_cached_count"), prompt_tokens)
    total_tokens: Final = prompt_tokens + completion_tokens
    if details is None:
        return ChatCompletionUsageBlock(
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, total_tokens=total_tokens
        )
    return ChatCompletionUsageBlock(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        prompt_tokens_details={"cached_tokens": details.cached_tokens},
    )


def _unknown_model_info(cost_map_key: str, provider: str) -> Mapping[str, object]:
    return {
        "key": cost_map_key,
        "litellm_provider": provider,
        "mode": "chat",
        "input_cost_per_token": 0.0,
        "output_cost_per_token": 0.0,
        "max_tokens": None,
        "max_input_tokens": None,
        "max_output_tokens": None,
    }


_MODEL_INFO_ANSWERS: Final = AnsweredLate[Mapping[str, object] | FailedLookup[Mapping[str, object]]](
    RUNTIME_MODEL_INFO_LOOKUP_TIMEOUT_SECONDS
)
_STATIC_ROW_PROVIDERS: Final = frozenset({None, *OLLAMA_PROVIDERS})
_ROW_IDENTITY_FIELDS: Final = frozenset({"key", "litellm_provider"})


def _is_row_of(row: object) -> bool:
    fields: Final = as_str_mapping(row)
    return fields is not None and fields.get("litellm_provider") in _STATIC_ROW_PROVIDERS


def _holds_a_loaded_value(row: object) -> bool:
    fields: Final = as_str_mapping(row)
    written: Final = row.registered_fields if isinstance(row, AliasedCostEntry) else frozenset()
    return fields is not None and any(
        value is not None for name, value in fields.items() if name not in _ROW_IDENTITY_FIELDS | written
    )


_FIELDS_MODEL_INFO_NEVER_READS_FROM_A_ROW: Final = frozenset({"supported_openai_params", "supports_sampling_params"})
_MODEL_INFO_FIELDS: Final = (
    frozenset(ModelInfoBase.__required_keys__ | ModelInfoBase.__optional_keys__)
    - _FIELDS_MODEL_INFO_NEVER_READS_FROM_A_ROW
)
_SERVER_REPORTED_FIELDS: Final = (
    "max_tokens",
    "max_input_tokens",
    "max_output_tokens",
    "supports_function_calling",
    "supports_vision",
    "supports_reasoning",
)


class _JsonLookup(Protocol):
    def get(self, key: str, default: object, /) -> object: ...


class _JsonItems(Protocol):
    def items(self) -> Iterable[tuple[str, object]]: ...


class OllamaResponseIdNormalizer:
    def __init__(self) -> None:
        self.response_id: str | None = None
        self.original_response_id: str | None = None

    def observe(self, response: object) -> None:
        if self.response_id is not None:
            return
        if not isinstance(response, (ModelResponse, ModelResponseStream, ChatCompletionChunk)):
            return
        if response.system_fingerprint != "fp_ollama":
            return
        fields: Final = _PROVIDER_FIELDS.validate_python(
            BaseModel.model_dump(response).get("provider_specific_fields") or {}
        )
        original_id: Final = fields.get("original_response_id")
        self.original_response_id = original_id if isinstance(original_id, str) else response.id
        self.response_id = response.id if isinstance(original_id, str) else f"chatcmpl-{uuid.uuid4()}"

    @overload
    def apply(self, response: ModelResponse) -> ModelResponse: ...

    @overload
    def apply(self, response: ModelResponseStream) -> ModelResponseStream: ...

    def apply(self, response: ModelResponse | ModelResponseStream) -> ModelResponse | ModelResponseStream:
        if self.response_id is None:
            return response
        fields: Final = _PROVIDER_FIELDS.validate_python(
            BaseModel.model_dump(response).get("provider_specific_fields") or {}
        )
        return response.model_copy(
            update={
                "id": self.response_id,
                "provider_specific_fields": {**fields, "original_response_id": self.original_response_id},
            }
        )


class OllamaError(BaseLLMException):
    def __init__(self, status_code: int, message: str, headers: dict | httpx.Headers):
        super().__init__(status_code=status_code, message=message, headers=headers)


def _carries_input_audio(message: object) -> bool:
    fields: Final = as_str_mapping(message.model_dump() if isinstance(message, BaseModel) else message) or {}
    parts: Final = as_object_list(fields.get("content")) or ()
    return any((as_str_mapping(part) or {}).get("type") == "input_audio" for part in parts)


def reject_input_audio(route: str, messages: Iterable[object], litellm_params: Mapping[str, object]) -> None:
    if litellm.drop_params is True or litellm_params.get("drop_params") is True:
        return
    if any(map(_carries_input_audio, messages)):
        raise OllamaError(
            status_code=400,
            message=f"{route} sends text and images only; remove input_audio from the message, or set drop_params: true to drop it",
            headers={},
        )


_JPEG_AND_PNG_SIGNATURES: Final = (b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n")


def convert_image(image: str) -> str:
    payload: Final = image.split(",")[-1] if image.startswith("data:") else image
    try:
        raw_image: Final = base64.b64decode(payload)
    except ValueError:
        return image
    if raw_image.startswith(_JPEG_AND_PNG_SIGNATURES):
        return payload
    try:
        from PIL import Image
    except ImportError:
        return payload
    try:
        picture: Final = Image.open(io.BytesIO(raw_image))
    except Exception:
        return image
    jpeg_image: Final = io.BytesIO()
    picture.convert("RGB").save(jpeg_image, "JPEG")
    return base64.b64encode(jpeg_image.getvalue()).decode("utf-8")


_convert_image = convert_image

from litellm.llms.base_llm.base_utils import BaseLLMModelInfo


def _without_ollama_prefix(model: str) -> str:
    if model.startswith("ollama/") or model.startswith("ollama_chat/"):
        return model.split("/", 1)[1]
    return model


def _ollama_names(model: str) -> tuple[str, ...]:
    stripped_model: Final = _without_ollama_prefix(model)
    return (model, stripped_model, "ollama/" + stripped_model, "ollama_chat/" + stripped_model)


def _keys_naming(model: str) -> tuple[str, ...]:
    names: Final = frozenset(name.lower() for name in _ollama_names(model))
    return tuple(key for key in (*published(),) if key.lower() in names)


_KEYS_NAMING: Final = VersionCached(_keys_naming, maxsize=RUNTIME_MODEL_INFO_LOOKUP_CACHE_SIZE)


class OllamaModelInfo(BaseLLMModelInfo):
    """
    Dynamic model listing for Ollama server.
    Fetches /api/models and /api/tags, then for each tag also /api/models?tag=...
    Returns the union of all model names.
    """

    def __init__(self, custom_llm_provider: str = "ollama") -> None:
        self.custom_llm_provider: Final = custom_llm_provider

    @staticmethod
    def get_api_key(api_key: str | None = None, ollama_chat_key: str | None = None) -> str | None:
        """Get API key from environment variables or litellm configuration"""
        import os

        import litellm
        from litellm.secret_managers.main import get_secret_str

        in_place_of_global_key: Final = ollama_chat_key if litellm.api_key else None
        return (
            api_key
            or os.environ.get("OLLAMA_API_KEY")
            or in_place_of_global_key
            or litellm.api_key
            or get_secret_str("OLLAMA_API_KEY")
            or ollama_chat_key
        )

    @staticmethod
    def get_api_base(api_base: str | None = None) -> str:
        from litellm.secret_managers.main import get_secret_str

        # env var OLLAMA_API_BASE or default
        return api_base or get_secret_str("OLLAMA_API_BASE") or "http://localhost:11434"

    @classmethod
    def get_server_api_base(cls, api_base: str | None = None) -> str:
        api_base = cls.get_api_base(api_base).rstrip("/")
        for suffix in (
            "/api/generate",
            "/api/chat",
            "/api/embed",
            "/api/embeddings",
            "/api/show",
            "/api/tags",
            "/v1/systemone",
            "/v1",
        ):
            if api_base.endswith(suffix):
                return api_base[: -len(suffix)]
        return api_base

    def get_models(self, api_key: str | None = None, api_base: str | None = None) -> list[str]:
        """
        List all models available on the Ollama server via /api/tags endpoint.
        """

        base, lookup_key = self._lookup_server_and_key(self.custom_llm_provider, api_base, api_key)
        headers: Final = {"Authorization": f"Bearer {lookup_key}"} if lookup_key else {}

        names: Final[set[str]] = set()
        try:
            resp: Final = httpx.get(join_api_base(base, "api/tags"), headers=headers)
            resp.raise_for_status()
            data: Final = _DECODED_JSON.validate_python(resp.json())
            # Expecting a dict with a 'models' list
            models_list = []
            if isinstance(data, dict) and "models" in data and isinstance(data["models"], list):
                models_list = data["models"]
            elif isinstance(data, list):
                models_list = data
            # Extract model names
            for entry in models_list:
                if not isinstance(entry, dict):
                    continue
                nm = entry.get("name") or entry.get("model")
                if isinstance(nm, str):
                    names.add(nm if nm.startswith("ollama/") else f"ollama/{nm}")
        except Exception as e:
            verbose_logger.warning("Error retrieving ollama tag endpoint: %s", e)
            # If tags endpoint fails, fall back to static list
            try:
                from litellm import models_by_provider

                static: Final = models_by_provider.get("ollama", []) or []
                return [f"ollama/{m}" for m in static]
            except Exception as e1:
                verbose_logger.warning("Error retrieving static ollama models as fallback: %s", e1)
                return []
        # assemble full model names
        result: Final = sorted(names)
        return result

    def _lookup_server_and_key(self, route: str, api_base: str | None, api_key: str | None) -> tuple[str, str | None]:
        if api_base is not None:
            return self.get_server_api_base(api_base), api_key or None
        route_key: Final = litellm.ollama_key if route == "ollama_chat" and not litellm.api_base else None
        return self.get_server_api_base(None), self.get_api_key(api_key, route_key)

    @staticmethod
    def _strip_ollama_model_prefix(model: str) -> str:
        return _without_ollama_prefix(model)

    @staticmethod
    def _named_rows(model: str) -> tuple[object, ...]:
        table: Final = published()
        return tuple(table[key] for key in _KEYS_NAMING(model) if key in table)

    @staticmethod
    def _static_rows(model: str) -> tuple[object, ...]:
        return tuple(row for row in OllamaModelInfo._named_rows(model) if _is_row_of(row))

    @staticmethod
    def is_named_in_price_map(model: str) -> bool:
        return len(OllamaModelInfo._named_rows(model)) > 0

    @staticmethod
    def _is_static_ollama_model(model: str) -> bool:
        return len(OllamaModelInfo._static_rows(model)) > 0

    @staticmethod
    def names_an_ollama_row(model: str) -> bool:
        return OllamaModelInfo._is_static_ollama_model(model)

    @staticmethod
    def is_in_loaded_cost_map(model: str) -> bool:
        """Whether the loaded cost map has a row for the model. A row that holds only what a router or
        ``register_model`` wrote does not count."""
        return any(_holds_a_loaded_value(row) for row in OllamaModelInfo._static_rows(model))

    @staticmethod
    def _set_fields(row: Mapping[str, object]) -> frozenset[str]:
        return frozenset(field for field, value in row.items() if value is not None)

    def _is_own_route_row(self, key: str, row: Mapping[str, object]) -> bool:
        provider: Final = row.get("litellm_provider")
        if provider is not None:
            return provider == self.custom_llm_provider
        route: Final = key.partition("/")[0] if "/" in key else None
        return route not in OLLAMA_PROVIDERS or route == self.custom_llm_provider

    def completes_a_registration(self, model: str) -> bool:
        return self._registration_to_complete(model) is not None

    def _registration_to_complete(self, model: str) -> tuple[str, Mapping[str, object]] | None:
        from litellm.utils import catalog_with_runtime_registrations, live_model_cost_rows, runtime_registration

        if self.is_in_loaded_cost_map(model):
            return None
        live: Final = live_model_cost_rows()
        registered: Final = catalog_with_runtime_registrations()
        keys: Final = tuple(
            dict.fromkeys((*_KEYS_NAMING(model), *(name for name in _ollama_names(model) if name in registered)))
        )
        tables: Final = tuple((key, live if key in live else registered) for key in keys)
        own_rows: Final = tuple((key, table) for key, table in tables if self._is_own_route_row(key, table[key]))
        registrations: Final = tuple((key, runtime_registration(key, table)) for key, table in own_rows)
        if any(row is None for _, row in registrations):
            return None
        written_by_register_model: Final = tuple(
            (key, row) for key, row in registrations if row is not None and key in registered
        )
        if not written_by_register_model:
            return None
        key, registration = written_by_register_model[0]
        return None if frozenset(_SERVER_REPORTED_FIELDS) <= self._set_fields(registration) else (key, registration)

    @staticmethod
    def _with_registration(
        looked_up: Mapping[str, object] | FailedLookup[Mapping[str, object]],
        key: str,
        registration: Mapping[str, object],
    ) -> Mapping[str, object] | FailedLookup[Mapping[str, object]]:
        runtime: Final = looked_up.value if isinstance(looked_up, FailedLookup) else looked_up
        registered: Final = {
            field: value
            for field, value in registration.items()
            if value is not None and field not in _FIELDS_MODEL_INFO_NEVER_READS_FROM_A_ROW
        }
        limits: Final = {**runtime, **registered}
        merged: Final = {
            **dict.fromkeys(_MODEL_INFO_FIELDS),
            **limits,
            "key": key,
            "max_tokens": limits.get("max_output_tokens") or limits.get("max_input_tokens"),
        }
        return FailedLookup(merged) if isinstance(looked_up, FailedLookup) else merged

    def look_up_server_reported_model_info(
        self, model: str, api_base: str | None, api_key: str | None
    ) -> Mapping[str, object] | FailedLookup[Mapping[str, object]]:
        if self.is_in_loaded_cost_map(model):
            return {}
        if not self._is_static_ollama_model(model):  # get_model_info asks the server about a model with no row
            return {}
        looked_up: Final = self._look_up_runtime_model_info(model=model, api_base=api_base, api_key=api_key)
        if isinstance(looked_up, FailedLookup):
            return FailedLookup({})
        return {name: looked_up[name] for name in _SERVER_REPORTED_FIELDS if looked_up.get(name) is not None}

    @staticmethod
    def _capabilities(ollama_model_info: object) -> frozenset[object]:
        capabilities: Final = require_attributes(ollama_model_info, _JsonLookup, "get").get("capabilities", None)
        return frozenset(as_object_list(capabilities) or ())

    @staticmethod
    def _supports_function_calling(ollama_model_info: object) -> bool:
        _template: Final[str] = str(require_attributes(ollama_model_info, _JsonLookup, "get").get("template", "") or "")
        return "tools" in OllamaModelInfo._capabilities(ollama_model_info) or "tools" in _template.lower()

    @staticmethod
    def _get_max_tokens(ollama_model_info: object) -> object:
        _model_info: Final = require_attributes(ollama_model_info, _JsonLookup, "get").get("model_info", {})

        for key, value in require_attributes(_model_info, _JsonItems, "items").items():
            if "context_length" in key:
                return value
        return None

    def get_runtime_model_info(
        self,
        model: str,
        api_base: str | None = None,
        api_key: str | None = None,
    ) -> dict[str, object]:
        looked_up: Final = self._look_up_runtime_model_info(model=model, api_base=api_base, api_key=api_key)
        return dict(looked_up.value if isinstance(looked_up, FailedLookup) else looked_up)

    def _look_up_runtime_model_info(
        self,
        model: str,
        api_base: str | None,
        api_key: str | None,
    ) -> Mapping[str, object] | FailedLookup[Mapping[str, object]]:
        route: Final = (
            model.partition("/")[0] if model.startswith(("ollama/", "ollama_chat/")) else self.custom_llm_provider
        )
        provider: Final = "ollama_chat" if model.startswith("ollama_chat/") else "ollama"
        cost_map_key: Final = model
        model = self._strip_ollama_model_prefix(model)
        server, lookup_key = self._lookup_server_and_key(route, api_base, api_key)
        try:
            return _MODEL_INFO_ANSWERS.result(
                (cost_map_key, server, lookup_key),
                lambda: self._ask_server_for_model_info(model, server, lookup_key, cost_map_key, provider),
            )
        except LookupUnanswered:
            verbose_logger.debug("OllamaError: Model info is still being looked up.")
            return FailedLookup(_unknown_model_info(cost_map_key, provider))

    def _ask_server_for_model_info(
        self, model: str, api_base: str, api_key: str | None, cost_map_key: str, provider: str
    ) -> Mapping[str, object] | FailedLookup[Mapping[str, object]]:
        from litellm import module_level_client

        headers: Final = {"Authorization": f"Bearer {api_key}"} if api_key else {}

        try:
            response: Final = module_level_client.post(
                url=join_api_base(api_base, "api/show"),
                json={"name": model},
                headers=headers,
                timeout=_MODEL_INFO_LOOKUP_TIMEOUT,
            )
            response.raise_for_status()
        except Exception:
            verbose_logger.debug("OllamaError: Could not get model info.")
            return FailedLookup(_unknown_model_info(cost_map_key, provider))

        model_info: Final = _DECODED_JSON.validate_python(response.json())
        max_tokens: Final = self._get_max_tokens(model_info)
        capabilities: Final = self._capabilities(model_info)

        return {
            "key": cost_map_key,
            "litellm_provider": provider,
            "mode": "chat",
            "supports_function_calling": self._supports_function_calling(model_info),
            "supports_vision": "vision" in capabilities,
            "supports_reasoning": "thinking" in capabilities,
            "input_cost_per_token": 0.0,
            "output_cost_per_token": 0.0,
            "max_tokens": max_tokens,
            "max_input_tokens": max_tokens,
            "max_output_tokens": max_tokens,
        }

    def get_model_info(
        self,
        model: str,
        api_base: str | None = None,
        api_key: str | None = None,
    ) -> dict[str, object] | None:
        looked_up: Final = self.look_up_model_info(model=model, api_base=api_base, api_key=api_key)
        if looked_up is None:
            return None
        return dict(looked_up.value if isinstance(looked_up, FailedLookup) else looked_up)

    def look_up_model_info(
        self,
        model: str,
        api_base: str | None = None,
        api_key: str | None = None,
    ) -> Mapping[str, object] | FailedLookup[Mapping[str, object]] | None:
        registration: Final = self._registration_to_complete(model)
        if registration is None and self._is_static_ollama_model(model):
            return None
        looked_up: Final = self._look_up_runtime_model_info(model=model, api_base=api_base, api_key=api_key)
        return looked_up if registration is None else self._with_registration(looked_up, *registration)

    def validate_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        messages: Sequence[object],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:
        """
        No-op environment validation for Ollama.
        """
        return {}

    @staticmethod
    def get_base_model(model: str) -> str:
        """
        Return the base model name for Ollama (no-op).
        """
        return model


def _look_up_server_reported_model_info(
    model: str, api_base: str | None, api_key: str | None
) -> Mapping[str, object] | FailedLookup[Mapping[str, object]]:
    return OllamaModelInfo().look_up_server_reported_model_info(model, api_base, api_key)


server_reported_model_info: Final = VersionCached(
    _look_up_server_reported_model_info, maxsize=RUNTIME_MODEL_INFO_LOOKUP_CACHE_SIZE
)


def ollama_think(model: str, reasoning_effort: object) -> object:
    if model.startswith("gpt-oss"):
        return reasoning_effort
    think: Final = reasoning_effort in _THINK_ON_EFFORTS
    if isinstance(reasoning_effort, str) and not think and reasoning_effort != "none":
        warn_dropped_reasoning("reasoning_effort", reasoning_effort, model, _THINK_OFF_REASON, drop_params_gated=False)
    return think


def with_bearer_authorization(
    headers: dict[str, object] | None,  # mutable-ok: logging holds this dict, so the header is added in place
    api_key: str | None,
) -> dict[str, object] | None:  # mutable-ok: the http handler adds its own headers to the returned dict
    if headers is not None and api_key is not None and "Authorization" not in headers:
        headers["Authorization"] = f"Bearer {api_key}"  # rebind-ok: logging reads this same dict
    return headers
