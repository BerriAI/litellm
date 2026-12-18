from pydantic import StrictBool

from litellm.cost.provider_config.base import BaseProviderConfig


class GeminiProviderConfig(BaseProviderConfig):
    """A cost map row's `gemini_provider_config`: what depends on Google AI Studio serving the model.

    A default is what a new model on Google AI Studio gets when its row leaves the key out. `model_fields_set` holds the keys
    the row wrote, so a row that writes `null` stays unset and a reader can prefer the row's flat value.
    """

    supports_prompt_caching: StrictBool | None = True
    supports_response_schema: StrictBool | None = True
    supports_tool_choice: StrictBool | None = True
    supports_web_search: StrictBool | None = True

    supports_logprobs: StrictBool | None = None
    supports_search_tools_with_functions: StrictBool | None = None
    supports_speech_metadata: StrictBool | None = None
    supports_url_context: StrictBool | None = None
    uses_v1alpha_api: StrictBool | None = None
