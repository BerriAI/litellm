from collections.abc import Iterator

import pytest

import litellm
from litellm.litellm_core_utils import url_utils
from litellm.litellm_core_utils.prompt_templates import image_handling
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from tests.unit.litellm_core_utils.fake_secret_vault import FakeSecretVault
from tests.unit.litellm_core_utils.image_probe_server import ProbeServer, running_probe_server


@pytest.fixture
def secret_vault_factory() -> type[FakeSecretVault]:
    return FakeSecretVault


@pytest.fixture
def probe_server(monkeypatch: pytest.MonkeyPatch) -> Iterator[ProbeServer]:
    monkeypatch.setattr(litellm, "user_url_validation", False)
    monkeypatch.setattr(image_handling, "safe_get", url_utils.safe_get)
    monkeypatch.setattr(litellm, "module_level_client", HTTPHandler())
    monkeypatch.setattr(litellm, "module_level_aclient", AsyncHTTPHandler())
    with running_probe_server() as server:
        yield server
