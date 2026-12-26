from types import SimpleNamespace

import pytest

from litellm.llms.bedrock.chat.invoke_transformations.amazon_mistral_transformation import (
    AmazonMistralConfig,
)
from litellm.llms.bedrock.common_utils import BedrockError


@pytest.mark.parametrize(
    "completion_response",
    [
        {"choices": []},
        {"outputs": []},
    ],
)
def test_mistral_parse_response_empty_choices_or_outputs_raises_bedrock_error(
    completion_response,
):
    cfg = AmazonMistralConfig()
    model_response = SimpleNamespace(choices=[SimpleNamespace(finish_reason=None)])
    with pytest.raises(BedrockError, match="Unexpected mistral completion response"):
        cfg._parse_response(completion_response, model_response)
