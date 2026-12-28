from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

from litellm.integrations.custom_logger import CustomLogger

FAKE_OPENAI_BASE_URL: Final = "http://openai-embeddings.test/v1"


@dataclass(frozen=True, slots=True)
class EmbeddingCall:
    metadata: Mapping[str, object]
    logging_params: Mapping[str, object]


class EmbeddingCallMetadata(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.calls: Final[list[EmbeddingCall]] = []  # mutable-ok: the logging hook appends each call it sees

    def log_pre_api_call(self, model: object, messages: object, kwargs: Mapping[str, object]) -> None:
        litellm_params: Final = kwargs["litellm_params"]
        assert isinstance(litellm_params, Mapping)
        metadata: Final = litellm_params["metadata"]
        assert isinstance(metadata, Mapping)
        logging_params: Final = kwargs["standard_callback_dynamic_params"]
        assert isinstance(logging_params, Mapping)
        self.calls.append(EmbeddingCall(metadata=dict(metadata), logging_params=dict(logging_params)))
