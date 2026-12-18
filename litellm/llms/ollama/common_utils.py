import base64
import io
import os
from collections.abc import Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Protocol, overload

import httpx
from openai.types.chat import ChatCompletionChunk
from pydantic import BaseModel, TypeAdapter

import litellm
from litellm import verbose_logger
from litellm._uuid import uuid
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, require_attributes
from litellm.litellm_core_utils.model_cost_table import FailedLookup
from litellm.litellm_core_utils.reasoning_effort_utils import warn_dropped_reasoning
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.types.utils import ModelResponse, ModelResponseStream

if TYPE_CHECKING:
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

_PROVIDER_FIELDS: Final = TypeAdapter(dict[str, object])
_THINK_ON_EFFORTS: Final = frozenset({"low", "medium", "high"})
_THINK_OFF_REASON: Final = "Ollama takes think only as on or off, and litellm maps this level to off."
_DECODED_JSON: Final = TypeAdapter(object)
_SERVER_LOOKUP_TIMEOUT: Final = httpx.Timeout(5.0)
_SERVER_REPORTED_FIELDS: Final = frozenset(
    {"max_tokens", "max_input_tokens", "max_output_tokens", "supports_function_calling"}
)


def ollama_chat_api_key(api_key: str | None) -> str | None:
    return api_key or litellm.ollama_key or os.environ.get("OLLAMA_API_KEY") or litellm.api_key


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


class OllamaModelInfo(BaseLLMModelInfo):
    """
    Dynamic model listing for Ollama server.
    Fetches /api/models and /api/tags, then for each tag also /api/models?tag=...
    Returns the union of all model names.
    """

    def __init__(self, custom_llm_provider: str = "ollama") -> None:
        self.custom_llm_provider: Final = custom_llm_provider

    @staticmethod
    def get_api_key(api_key: str | None = None) -> str | None:
        """Get API key from environment variables or litellm configuration"""
        import os

        import litellm
        from litellm.secret_managers.main import get_secret_str

        return (
            api_key
            or os.environ.get("OLLAMA_API_KEY")
            or litellm.api_key
            or litellm.openai_key
            or get_secret_str("OLLAMA_API_KEY")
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
        ):
            if api_base.endswith(suffix):
                return api_base[: -len(suffix)]
        return api_base

    def get_models(self, api_key: str | None = None, api_base: str | None = None) -> list[str]:
        """
        List all models available on the Ollama server via /api/tags endpoint.
        """

        passed_api_base: Final = api_base
        base: Final = self.get_server_api_base(api_base)
        api_key = self.get_api_key(api_key) if passed_api_base is None or api_key else None
        headers: Final = {"Authorization": f"Bearer {api_key}"} if api_key else {}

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

    @staticmethod
    def _strip_ollama_model_prefix(model: str) -> str:
        if model.startswith("ollama/") or model.startswith("ollama_chat/"):
            return model.split("/", 1)[1]
        return model

    @staticmethod
    def _potential_model_names(model: str) -> tuple[str, ...]:
        stripped_model: Final = OllamaModelInfo._strip_ollama_model_prefix(model)
        return (model, stripped_model, "ollama/" + stripped_model, "ollama_chat/" + stripped_model)

    @staticmethod
    def _cost_map_keys(model: str) -> tuple[str, ...]:
        from litellm.utils import live_model_cost_rows

        rows: Final = live_model_cost_rows()
        names: Final = OllamaModelInfo._potential_model_names(model)
        missed: Final = frozenset(name.casefold() for name in names if name not in rows)
        by_casefold: Final = MappingProxyType(
            {key.casefold(): key for key in rows if missed and key.casefold() in missed}
        )
        found: Final = (name if name in rows else by_casefold.get(name.casefold()) for name in names)
        return tuple(dict.fromkeys(key for key in found if key is not None))

    @staticmethod
    def _set_fields(row: Mapping[str, object]) -> frozenset[str]:
        return frozenset(field for field, value in row.items() if value is not None)

    def _own_registrations(
        self, rows: tuple[tuple[str, Mapping[str, object] | None], ...]
    ) -> tuple[tuple[str, Mapping[str, object]], ...] | None:
        unmapped: Final = tuple((key, row) for key, row in rows if row is not None)
        if len(unmapped) != len(rows):
            return None
        own: Final = tuple(
            (key, row) for key, row in unmapped if row.get("litellm_provider") in (None, self.custom_llm_provider)
        )
        return own if own or not unmapped else None

    def _registrations_to_complete(self, model: str) -> tuple[tuple[str, Mapping[str, object]], ...] | None:
        from litellm.utils import (
            catalog_with_runtime_registrations,
            lists_any,
            live_model_cost_rows,
            runtime_registration,
        )

        live: Final = live_model_cost_rows()
        registered: Final = catalog_with_runtime_registrations()
        registered_names: Final = (name for name in OllamaModelInfo._potential_model_names(model) if name in registered)
        keys: Final = tuple(dict.fromkeys((*OllamaModelInfo._cost_map_keys(model), *registered_names)))
        registrations: Final = self._own_registrations(
            tuple((key, runtime_registration(key, live if key in live else registered)) for key in keys)
        )
        if registrations is None:
            return None
        if registrations and not any(key in registered for key, _ in registrations):
            return None
        if registrations and _SERVER_REPORTED_FIELDS <= OllamaModelInfo._set_fields(registrations[0][1]):
            return None
        return None if lists_any(keys) else registrations

    @staticmethod
    def _with_registration(
        looked_up: Mapping[str, object] | FailedLookup[Mapping[str, object]],
        key: str,
        registration: Mapping[str, object],
    ) -> Mapping[str, object] | FailedLookup[Mapping[str, object]]:
        runtime: Final = looked_up.value if isinstance(looked_up, FailedLookup) else looked_up
        registered: Final = {field: value for field, value in registration.items() if value is not None}
        merged: Final = {**runtime, **registered, "key": key}
        return FailedLookup(merged) if isinstance(looked_up, FailedLookup) else merged

    @staticmethod
    def _supports_function_calling(ollama_model_info: object) -> bool:
        _template: Final[str] = str(require_attributes(ollama_model_info, _JsonLookup, "get").get("template", "") or "")
        return "tools" in _template.lower()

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
        timeout: httpx.Timeout | None = None,
    ) -> Mapping[str, object] | FailedLookup[Mapping[str, object]]:
        from litellm import module_level_client

        model = self._strip_ollama_model_prefix(model)
        passed_api_base: Final = api_base
        api_base = self.get_server_api_base(api_base)
        api_key = self.get_api_key(api_key) if passed_api_base is None or api_key else None
        headers: Final = {"Authorization": f"Bearer {api_key}"} if api_key else {}

        try:
            response: Final = module_level_client.post(
                url=join_api_base(api_base, "api/show"),
                json={"name": model},
                headers=headers,
                timeout=timeout,
            )
            response.raise_for_status()
        except Exception:
            verbose_logger.debug("OllamaError: Could not get model info.")
            return FailedLookup(
                {
                    "key": model,
                    "litellm_provider": "ollama",
                    "mode": "chat",
                    "input_cost_per_token": 0.0,
                    "output_cost_per_token": 0.0,
                    "max_tokens": None,
                    "max_input_tokens": None,
                    "max_output_tokens": None,
                }
            )

        model_info: Final = _DECODED_JSON.validate_python(response.json())
        max_tokens: Final = self._get_max_tokens(model_info)

        return {
            "key": model,
            "litellm_provider": "ollama",
            "mode": "chat",
            "supports_function_calling": self._supports_function_calling(model_info),
            "input_cost_per_token": 0.0,
            "output_cost_per_token": 0.0,
            "max_tokens": max_tokens,
            "max_input_tokens": max_tokens,
            "max_output_tokens": max_tokens,
        }

    def server_fields_to_discover(self, model: str) -> frozenset[str]:
        from litellm.utils import (
            catalog_with_runtime_registrations,
            lists_any,
            live_model_cost_rows,
            runtime_registration,
        )

        keys: Final = self._cost_map_keys(model)
        rows: Final = live_model_cost_rows()
        if self._own_registrations(tuple((key, runtime_registration(key, rows)) for key in keys)) is None:
            return frozenset()
        registered: Final = catalog_with_runtime_registrations()
        registrations: Final = self._own_registrations(
            tuple((key, runtime_registration(key, registered)) for key in keys if key in registered)
        )
        missing: Final = _SERVER_REPORTED_FIELDS - (
            self._set_fields(registrations[0][1]) if registrations else frozenset()
        )
        return frozenset() if not missing or lists_any(keys) else missing

    async def aget_server_model_info(
        self,
        model: str,
        api_base: str | None,
        headers: Mapping[str, str],
        client: "AsyncHTTPHandler",
        fields: frozenset[str],
    ) -> Mapping[str, int]:
        response: Final = await client.post(
            url=join_api_base(self.get_server_api_base(api_base), "api/show"),
            json={"name": self._strip_ollama_model_prefix(model)},
            headers=dict(headers),
            timeout=_SERVER_LOOKUP_TIMEOUT,
        )
        response.raise_for_status()
        model_info: Final = _DECODED_JSON.validate_python(response.json())
        context_length: Final = self._get_max_tokens(model_info)
        window: Final = (
            {"max_tokens": context_length, "max_input_tokens": context_length, "max_output_tokens": context_length}
            if isinstance(context_length, int) and not isinstance(context_length, bool)
            else {}
        )
        reported: Final = {**window, "supports_function_calling": self._supports_function_calling(model_info)}
        return MappingProxyType({field: value for field, value in reported.items() if field in fields})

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
        registrations: Final = self._registrations_to_complete(model)
        if registrations is None:
            return None
        looked_up: Final = self._look_up_runtime_model_info(
            model=model, api_base=api_base, api_key=api_key, timeout=_SERVER_LOOKUP_TIMEOUT if registrations else None
        )
        return self._with_registration(looked_up, *registrations[0]) if registrations else looked_up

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
