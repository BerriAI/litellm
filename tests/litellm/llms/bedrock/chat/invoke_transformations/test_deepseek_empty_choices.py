from types import SimpleNamespace
from unittest.mock import patch

from litellm.llms.bedrock.chat.invoke_transformations.amazon_deepseek_transformation import (
    AmazonDeepSeekTransformation,
)


def test_deepseek_transform_response_empty_choices():
    transform = AmazonDeepSeekTransformation()
    empty_response = SimpleNamespace(choices=[])
    with patch(
        "litellm.llms.bedrock.chat.invoke_transformations.base_invoke_transformation.AmazonInvokeConfig.transform_response",
        return_value=empty_response,
    ):
        result = transform.transform_response(
            model="us.deepseek.r1-v1:0",
            raw_response=SimpleNamespace(),
            model_response=empty_response,
            logging_obj=SimpleNamespace(),
            request_data={"prompt": "test <think>"},
            messages=[],
            optional_params={},
            litellm_params={},
            encoding=None,
        )
    assert result is empty_response
