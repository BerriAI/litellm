from collections.abc import Mapping
from typing import Final

from litellm.integrations.custom_logger import CustomLogger

FAKE_OPENAI_BASE_URL: Final = "http://openai-embeddings.test/v1"


class EmbeddingCallMetadata(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.calls: Final[list[Mapping[str, object]]] = []  # mutable-ok: the logging hook appends each call it sees

    def log_pre_api_call(self, model: object, messages: object, kwargs: Mapping[str, object]) -> None:
        litellm_params: Final = kwargs["litellm_params"]
        assert isinstance(litellm_params, Mapping)
        metadata: Final = litellm_params["metadata"]
        assert isinstance(metadata, Mapping)
        self.calls.append(dict(metadata))
