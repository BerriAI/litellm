import traceback
from unittest.mock import Mock

import httpx
import pytest

from litellm.llms.infinity.common_utils import InfinityError
from litellm.llms.infinity.rerank.transformation import InfinityRerankConfig
from litellm.types.rerank import RerankResponse


def test_infinity_rerank_truncated_reply_stays_out_of_the_error():
    with pytest.raises(InfinityError) as exc_info:
        InfinityRerankConfig().transform_rerank_response(
            model="bge-reranker",
            raw_response=httpx.Response(
                200,
                content=b'{"results": [{"document": {"text": "CANARY-REPLY-TEXT',
                headers={"content-type": "application/json"},
                request=httpx.Request("POST", "https://example.invalid"),
            ),
            model_response=RerankResponse(),
            logging_obj=Mock(),
        )

    assert exc_info.value.status_code == 200
    assert "CANARY-REPLY-TEXT" not in str(exc_info.value)
    assert "CANARY-REPLY-TEXT" not in "".join(traceback.format_exception(exc_info.value))
