from litellm.types.agents import LiteLLMSendMessageResponse
from litellm.types.fine_tuning_job import LiteLLMFineTuningJob
from litellm.types.llms.anthropic_messages.anthropic_response import AnthropicMessagesResponse
from litellm.types.llms.openai import OpenAIFileObject
from litellm.types.llms.openai_responses import ResponsesAPIResponse
from litellm.types.utils import EmbeddingResponse, ImageResponse, LiteLLMBatch, ModelResponse

LLMResponseTypes = (
    ModelResponse
    | EmbeddingResponse
    | ImageResponse
    | OpenAIFileObject
    | LiteLLMBatch
    | LiteLLMFineTuningJob
    | AnthropicMessagesResponse
    | ResponsesAPIResponse
    | LiteLLMSendMessageResponse
)
