import traceback
from typing import Final

import httpx
import pytest

from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.types.utils import LlmProviders
from litellm.utils import ProviderConfigManager

MARKER: Final = "CANARY-REPLY-TEXT"


@pytest.mark.parametrize(
    "body",
    (
        pytest.param(b'{"model": "CANARY-REPLY-TEXT', id="truncated-json"),
        pytest.param(b'{"model": "CANARY-REPLY-TEXT"}', id="not-an-extraction-response"),
    ),
)
def test_an_unparseable_reply_raises_a_500_that_does_not_echo_the_reply(body: bytes) -> None:
    config: Final = ProviderConfigManager.get_provider_extraction_config("clairic", LlmProviders.CLOUDFLARE)
    assert config is not None
    reply: Final = httpx.Response(
        200,
        content=body,
        headers={"content-type": "application/json"},
        request=httpx.Request("POST", "https://example.invalid"),
    )

    with pytest.raises(BaseLLMException) as raised:
        config.transform_extraction_response("@cf/cloudflare/clairic", "cloudflare", reply)

    assert raised.value.status_code == 500
    assert "Extraction provider 'cloudflare' returned an unexpected response" in str(raised.value)
    assert MARKER not in str(raised.value)
    assert MARKER not in "".join(traceback.format_exception(raised.value))
