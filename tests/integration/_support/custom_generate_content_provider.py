"""Customer-owned providers for the proxy's `custom_provider_map`, one for each way generateContent reaches them."""

import json
from collections.abc import AsyncIterator, Mapping
from typing import Final

import httpx2 as httpx

from litellm.llms.custom_llm import CustomLLM
from litellm.types.utils import ModelResponse


async def _relay(api_base: object, route: str, model: str) -> Mapping[str, object]:
    async with httpx.AsyncClient(trust_env=False) as client:
        reply: Final = await client.post(f"{api_base}/{route}", json={"model": model})
    return reply.json()


class RelayChatProvider(CustomLLM):
    async def acompletion(self, model: str, messages: list[object], api_base: str, **kwargs: object) -> ModelResponse:
        return ModelResponse(**await _relay(api_base, "complete", model))


class RelayGenerateContentProvider(CustomLLM):
    async def agenerate_content(self, model: str, contents: object, **kwargs: object) -> Mapping[str, object]:
        return await _relay(kwargs.get("api_base"), "generate", model)

    async def agenerate_content_stream(
        self, model: str, contents: object, **kwargs: object
    ) -> AsyncIterator[Mapping[str, object]]:
        async with (
            httpx.AsyncClient(trust_env=False) as client,
            client.stream("POST", f"{kwargs.get('api_base')}/stream-generate", json={"model": model}) as reply,
        ):
            async for line in reply.aiter_lines():
                if line.startswith("data: "):
                    yield json.loads(line.removeprefix("data: "))


CHAT_HANDLER: Final = RelayChatProvider()
GENERATE_CONTENT_HANDLER: Final = RelayGenerateContentProvider()
