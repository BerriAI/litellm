import json
import os
import uuid
from pathlib import Path
from typing import Final

import httpx2 as httpx
import pytest

from tests.integration._support.client import Gateway
from tests.integration._support.process import owned_proxy

LANGUAGE_SDK: Final = """
from types import SimpleNamespace


class LanguageServiceClient:
    def moderate_text(self, request):
        confidence = 0.998 if "mortgage" in request.document.content else 0.857
        return SimpleNamespace(moderation_categories=[SimpleNamespace(name="Finance", confidence=confidence)])


class Document(SimpleNamespace):
    Type = SimpleNamespace(PLAIN_TEXT=1)


ModerateTextRequest = SimpleNamespace
types = SimpleNamespace(Document=Document)
"""


def _ask(proxy: Gateway, model: str, text: str) -> httpx.Response:
    return proxy.request(
        "POST", "/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": text}]}
    )


@pytest.mark.parametrize(
    ("threshold_key", "threshold"),
    [
        ("finance_confidence_threshold", 0.99),
        ("google_moderation_confidence_threshold", "os.environ/TEXT_MODERATION_THRESHOLD"),
    ],
)
def test_threshold_listed_after_callbacks_is_applied(
    gateway: Gateway, tmp_path: Path, threshold_key: str, threshold: float | str
) -> None:
    assert os.environ.get("LITELLM_LICENSE"), "LITELLM_LICENSE must be set: google_text_moderation is enterprise only"
    sdk: Final = tmp_path / "vendor" / "google" / "cloud" / "language_v1.py"
    sdk.parent.mkdir(parents=True)
    sdk.write_text(LANGUAGE_SDK)
    model: Final = f"integration-text-moderation-{uuid.uuid4().hex}"
    deployment: Final = {
        "model": f"openai/{model}",
        "api_base": f"{gateway.upstream_url}/v1",
        "api_key": "integration-provider-key",
    }
    config: Final = tmp_path / "text_moderation.yaml"
    config.write_text(
        json.dumps(
            {
                "model_list": [{"model_name": model, "litellm_params": deployment}],
                "litellm_settings": {"callbacks": ["google_text_moderation"], threshold_key: threshold},
                "general_settings": {
                    "master_key": "os.environ/LITELLM_MASTER_KEY",
                    "database_url": "os.environ/DATABASE_URL",
                },
            }
        )
    )
    environment: Final = {
        "STORE_MODEL_IN_DB": "False",
        "TEXT_MODERATION_THRESHOLD": "0.99",
        "PYTHONPATH": os.pathsep.join((str(tmp_path / "vendor"), os.environ["PYTHONPATH"])),
    }

    with owned_proxy(gateway, tmp_path, environment, config=config, workers=2) as proxy:
        over: Final = _ask(proxy, model, "refinance my mortgage")
        assert over.status_code == 400, over.text
        assert "Violated content safety policy" in over.text

        under: Final = _ask(proxy, model, "buy stocks")
        assert under.status_code == 200, under.text
