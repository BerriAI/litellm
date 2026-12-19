import traceback

import httpx
import pytest

from litellm.llms.replicate.common_utils import ReplicateError, replicate_prediction


@pytest.mark.parametrize(
    "body",
    [b'{"id": "pred-1", "output": "CANARY-REPLY-TEXT', b'["CANARY-REPLY-TEXT"]'],
)
def test_replicate_prediction_keeps_an_unparseable_reply_out_of_the_error(body: bytes):
    with pytest.raises(ReplicateError) as exc_info:
        replicate_prediction(
            httpx.Response(
                200,
                content=body,
                headers={"content-type": "application/json"},
                request=httpx.Request("GET", "https://example.invalid"),
            )
        )

    assert exc_info.value.status_code == 200
    assert exc_info.value.message.startswith(
        f"The provider's 200 response could not be parsed (application/json, {len(body)} bytes): "
    )
    assert exc_info.value.message.count("could not be parsed") == 1
    assert "CANARY-REPLY-TEXT" not in str(exc_info.value)
    assert "CANARY-REPLY-TEXT" not in "".join(traceback.format_exception(exc_info.value))


def test_replicate_prediction_on_an_error_status_keeps_the_provider_error_text():
    with pytest.raises(ReplicateError) as exc_info:
        replicate_prediction(
            httpx.Response(
                502,
                content=b"upstream connect error",
                headers={"content-type": "text/plain"},
                request=httpx.Request("GET", "https://example.invalid"),
            )
        )

    assert exc_info.value.status_code == 502
    assert exc_info.value.message == "Replicate returned a non-JSON response: upstream connect error"
