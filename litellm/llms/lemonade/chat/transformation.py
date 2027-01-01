"""
Translate from OpenAI's `/v1/chat/completions` to Lemonade's `/v1/chat/completions`
"""

from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Final, Protocol
from urllib.parse import quote

import httpx
from pydantic import ConfigDict, TypeAdapter

import litellm
from litellm._logging import verbose_logger
from litellm.constants import (
    RUNTIME_MODEL_INFO_LATE_ANSWER_TIMEOUT_SECONDS,
    RUNTIME_MODEL_INFO_LOOKUP_CONNECT_TIMEOUT_SECONDS,
    RUNTIME_MODEL_INFO_LOOKUP_TIMEOUT_SECONDS,
)
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.model_cost_table import AnsweredLate, FailedLookup, LookupUnanswered
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.secret_managers.main import get_secret_str
from litellm.types.utils import CompletionTokensDetailsWrapper
from litellm.types.llms.openai import (
    AllMessageValues,
)
from litellm.types.utils import ModelResponse

from ...openai_like.chat.transformation import OpenAILikeChatConfig

if TYPE_CHECKING:
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer

_JSON_DICT: Final = TypeAdapter(dict[str, object], config=ConfigDict(hide_input_in_errors=True))
_JSON_OBJECTS: Final = TypeAdapter(Iterable[Mapping[str, object]], config=ConfigDict(hide_input_in_errors=True))
_STR: Final = TypeAdapter(str)
_OPAQUE_VALUE: Final = TypeAdapter(object)
_MODEL_INFO_LOOKUP_TIMEOUT: Final = httpx.Timeout(
    RUNTIME_MODEL_INFO_LATE_ANSWER_TIMEOUT_SECONDS, connect=RUNTIME_MODEL_INFO_LOOKUP_CONNECT_TIMEOUT_SECONDS
)
_MODEL_INFO_ANSWERS: Final = AnsweredLate[Mapping[str, object] | FailedLookup[Mapping[str, object]]](
    RUNTIME_MODEL_INFO_LOOKUP_TIMEOUT_SECONDS
)


class _JsonResponse(Protocol):
    def json(self) -> object: ...


def _json_body(response: _JsonResponse) -> object:
    return response.json()


class LemonadeChatConfig(OpenAILikeChatConfig):
    _DEFAULT_API_KEY = "lemonade"

    repeat_penalty: float | None = None
    functions: list | None = None
    logit_bias: dict | None = None
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    n: int | None = None
    presence_penalty: int | None = None
    stop: str | list | None = None
    temperature: int | None = None
    top_p: int | None = None
    top_k: int | None = None
    response_format: dict | None = None
    tools: list | None = None

    def __init__(
        self,
        repeat_penalty: float | None = None,
        functions: Sequence[object] | None = None,
        logit_bias: Mapping[str, object] | None = None,
        max_completion_tokens: int | None = None,
        max_tokens: int | None = None,
        n: int | None = None,
        presence_penalty: int | None = None,
        stop: str | Sequence[object] | None = None,
        temperature: int | None = None,
        top_p: int | None = None,
        top_k: int | None = None,
        response_format: Mapping[str, object] | None = None,
        tools: Sequence[object] | None = None,
    ) -> None:
        locals_: Final[Mapping[str, object]] = dict(locals())
        for key, value in locals_.items():
            if key != "self" and value is not None:
                setattr(self.__class__, key, value)

    @property
    def custom_llm_provider(self) -> str | None:
        return "lemonade"

    @classmethod
    def get_config(cls):
        return super().get_config()

    def get_models(self, api_key: str | None = None, api_base: str | None = None):
        """
        Get available models from Lemonade API.

        This method queries the Lemonade /models endpoint to retrieve the list of available models.

        Args:
            api_key: Optional API key for authenticated Lemonade servers
            api_base: Optional API base URL (defaults to LEMONADE_API_BASE env var or http://localhost:8000)

        Returns:
            List of model names prefixed with "lemonade/"
        """
        api_base, api_key = self._get_openai_compatible_provider_info(api_base=api_base, api_key=api_key)

        if api_base is None:
            raise ValueError(
                "LEMONADE_API_BASE is not set. Please set the environment variable to query Lemonade's /models endpoint."
            )

        # Getting the list of models from lemonade
        try:
            response: Final = litellm.module_level_client.get(
                url=join_api_base(api_base, "models"),
                headers=self._get_auth_headers(api_key),
            )
        except Exception as e:
            raise ValueError(
                f"Failed to fetch models from Lemonade. Set Lemonade API Base via `LEMONADE_API_BASE` environment variable. Error: {e}"
            )

        if response.status_code != 200:
            raise ValueError(
                f"Failed to fetch models from Lemonade. Status code: {response.status_code}, Response: {response.text}"
            )

        model_list: Final = _JSON_OBJECTS.validate_python(_JSON_DICT.validate_python(response.json()).get("data", []))
        return ["lemonade/" + _STR.validate_python(model["id"]) for model in model_list]

    @staticmethod
    def _get_positive_int(value: object) -> int | None:
        if isinstance(value, bool):
            return None
        if isinstance(value, int) and value > 0:
            return value
        if isinstance(value, str):
            try:
                parsed: Final = int(value)
            except ValueError:
                return None
            if parsed > 0:
                return parsed
        return None

    @staticmethod
    def _get_provider_specific_entry(model_info: Mapping[str, object]) -> dict[str, object]:
        provider_specific_entry = model_info.get("provider_specific_entry")
        if not isinstance(provider_specific_entry, dict):
            provider_specific_entry = {}
        else:
            provider_specific_entry = provider_specific_entry.copy()

        for key in ("recipe_options", "context_window", "max_context_window"):
            if key in model_info:
                provider_specific_entry[key] = model_info[key]

        return provider_specific_entry

    def _get_context_window(self, model_info: Mapping[str, object]) -> int | None:
        provider_specific_entry: Final = self._get_provider_specific_entry(model_info)
        recipe_options = provider_specific_entry.get("recipe_options")
        if not isinstance(recipe_options, dict):
            recipe_options = {}

        for value in (
            recipe_options.get("ctx_size"),
            model_info.get("max_input_tokens"),
            provider_specific_entry.get("context_window"),
            provider_specific_entry.get("max_context_window"),
        ):
            parsed = self._get_positive_int(_OPAQUE_VALUE.validate_python(value))
            if parsed is not None:
                return parsed
        return None

    def _get_default_model_info(self, model: str) -> dict[str, object]:
        return {
            "key": "lemonade/" + model,
            "litellm_provider": "lemonade",
            "mode": "chat",
            "input_cost_per_token": 0.0,
            "output_cost_per_token": 0.0,
            "max_tokens": None,
            "max_input_tokens": None,
            "max_output_tokens": None,
        }

    def get_model_info(
        self,
        model: str,
        api_base: str | None = None,
        api_key: str | None = None,
    ) -> dict[str, object]:
        looked_up: Final = self.look_up_model_info(model=model, api_base=api_base, api_key=api_key)
        return dict(looked_up.value if isinstance(looked_up, FailedLookup) else looked_up)

    def look_up_model_info(
        self,
        model: str,
        api_base: str | None = None,
        api_key: str | None = None,
    ) -> Mapping[str, object] | FailedLookup[Mapping[str, object]]:
        if model.startswith("lemonade/"):
            model = model.split("/", 1)[1]

        api_base, api_key = self._get_openai_compatible_provider_info(api_base=api_base, api_key=api_key)
        server_api_base: Final = str(api_base).rstrip("/").removesuffix("/chat/completions")
        try:
            return _MODEL_INFO_ANSWERS.result(
                (model, server_api_base, api_key),
                lambda: self._ask_server_for_model_info(model, server_api_base, api_key),
            )
        except LookupUnanswered:
            verbose_logger.debug("LemonadeError: Model info is still being looked up.")
            return FailedLookup(self._get_default_model_info(model))

    def _ask_server_for_model_info(
        self, model: str, server_api_base: str, api_key: str | None
    ) -> Mapping[str, object] | FailedLookup[Mapping[str, object]]:
        try:
            response: Final = litellm.module_level_client.get(
                url=join_api_base(server_api_base, f"models/{quote(model, safe='')}"),
                headers=self._get_auth_headers(api_key),
                timeout=_MODEL_INFO_LOOKUP_TIMEOUT,
            )
            response.raise_for_status()
            model_info: Final = _json_body(response)
        except Exception:
            verbose_logger.debug("LemonadeError: Could not get model info.")
            return FailedLookup(self._get_default_model_info(model))

        model_info_fields: Final = _JSON_DICT.validate_python(model_info)
        max_input_tokens: Final = self._get_context_window(model_info_fields)
        max_output_tokens: Final = self._get_positive_int(model_info_fields.get("max_output_tokens"))
        max_tokens: Final = self._get_positive_int(model_info_fields.get("max_tokens"))
        provider_specific_entry: Final = self._get_provider_specific_entry(model_info_fields)

        model_info_response: Final = self._get_default_model_info(model)
        model_info_response.update(
            {
                "max_tokens": max_tokens or max_output_tokens,
                "max_input_tokens": max_input_tokens,
                "max_output_tokens": max_output_tokens,
            }
        )
        if provider_specific_entry:
            model_info_response["provider_specific_entry"] = provider_specific_entry
        return model_info_response

    def _get_openai_compatible_provider_info(
        self, api_base: str | None, api_key: str | None
    ) -> tuple[str | None, str | None]:
        # lemonade is openai compatible, we just need to set this to custom_openai and have the api_base be lemonade's endpoint
        passed_api_base: Final = api_base
        api_base = api_base or get_secret_str("LEMONADE_API_BASE") or "http://localhost:8000/api/v1"
        key = self._DEFAULT_API_KEY
        if passed_api_base is None or api_key:
            key = api_key or litellm.lemonade_key or get_secret_str("LEMONADE_API_KEY") or self._DEFAULT_API_KEY
        return api_base, key

    def get_openai_compatible_provider_info(
        self,
        api_base: str | None,
        api_key: str | None,
    ) -> tuple[str | None, str | None]:
        return self._get_openai_compatible_provider_info(api_base, api_key)

    def _get_auth_headers(self, api_key: str | None) -> dict[str, str]:
        if api_key is None or api_key == self._DEFAULT_API_KEY:
            return {}
        return {"Authorization": f"Bearer {api_key}"}

    def transform_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: ModelResponse,
        logging_obj: LiteLLMLoggingObj,
        request_data: dict[str, object],
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        encoding: "Tokenizer | None",
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> ModelResponse:
        model_response = super().transform_response(
            model=model,
            model_response=model_response,
            raw_response=raw_response,
            messages=messages,
            logging_obj=logging_obj,
            request_data=request_data,
            encoding=encoding,
            optional_params=optional_params,
            json_mode=json_mode,
            litellm_params=litellm_params,
            api_key=api_key,
        )

        # Storing lemonade in the model response for easier cost calculation later
        setattr(model_response, "model", "lemonade/" + model)

        self._fill_reasoning_tokens(model_response, encoding)

        return model_response

    # ---------------------------------------------------------------------------------------------
    # Reasoning accounting
    #
    # Lemonade's llama.cpp backends report only prompt_tokens / completion_tokens / total_tokens.
    # llama.cpp predicts reasoning and answer tokens through the same counter, so the split cannot be
    # read from `usage` - but the reasoning TEXT is in the response, so it can be measured here.
    # Mirrors what the provider transformation modules do for Anthropic (`thinking`), Bedrock
    # (`reasoningContent`) and Gemini (`thoughtsTokenCount`): never override a reported value.
    # ---------------------------------------------------------------------------------------------
    @staticmethod
    def _reasoning_text(choice: object) -> str:
        message = getattr(choice, "message", None)
        value = getattr(message, "reasoning_content", None) if message is not None else None
        return value if isinstance(value, str) else ""

    def _fill_reasoning_tokens(
        self,
        model_response: ModelResponse,
        encoding: "Tokenizer | None",
    ) -> None:
        usage = getattr(model_response, "usage", None)
        if usage is None:
            return

        details = getattr(usage, "completion_tokens_details", None)
        if details is not None and getattr(details, "reasoning_tokens", None):
            return  # the provider reported the split - never override it

        reasoning = "".join(self._reasoning_text(choice) for choice in (getattr(model_response, "choices", None) or []))
        if not reasoning:
            return  # no reasoning text means nothing to account for

        count: int | None = None
        try:
            if encoding is not None:
                # exact: the tokenizer the request was already built with
                count = len(encoding.encode(reasoning))
            else:
                # approximate: no tokenizer in scope, so fall back to the generic counter
                count = litellm.token_counter(text=reasoning)
        except Exception:
            verbose_logger.debug("lemonade: could not tokenize reasoning text, leaving usage untouched")
            count = None

        completion_tokens = getattr(usage, "completion_tokens", None)
        if not count or (completion_tokens is not None and count > completion_tokens):
            return  # a reasoning count larger than the completion count would be a lie

        try:
            usage.completion_tokens_details = CompletionTokensDetailsWrapper(reasoning_tokens=count)
        except Exception:
            verbose_logger.debug("lemonade: could not set reasoning_tokens on the usage object")
