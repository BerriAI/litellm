from collections.abc import AsyncIterator

from litellm.types.utils import ModelResponseStream


class ProviderStream:
    def __init__(self, *chunks: ModelResponseStream) -> None:
        self.chunks = chunks

    async def __aiter__(self) -> AsyncIterator[ModelResponseStream]:
        for chunk in self.chunks:
            yield chunk

    async def aclose(self) -> None:
        pass
