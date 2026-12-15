from typing_extensions import override

from litellm.llms.openai_like.chat.handler import OpenAILikeChatHandler
from litellm.llms.vertex_ai.vertex_ai_partner_models.mistral.transformation import VertexAIMistralConfig


class VertexAIMistralChatHandler(OpenAILikeChatHandler):
    @override
    def normalize_response(self, response_json: object) -> object:
        return VertexAIMistralConfig.content_chunks_as_text(response_json)
