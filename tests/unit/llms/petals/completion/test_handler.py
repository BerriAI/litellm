import httpx
import pytest
import respx

import litellm

API_BASE = "https://petals.example/api/v1/generate"


@respx.mock
def test_a_failed_generation_reported_by_a_remote_petals_api_surfaces_the_server_error():
    respx.post(API_BASE).mock(
        return_value=httpx.Response(200, json={"ok": False, "traceback": "RuntimeError: no servers"})
    )

    with pytest.raises(litellm.APIConnectionError, match="RuntimeError: no servers"):
        litellm.completion(
            model="petals/petals-team/StableBeluga2",
            messages=[{"role": "user", "content": "hello"}],
            api_base=API_BASE,
        )
