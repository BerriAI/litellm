import pytest

from litellm.proxy.common_utils.state_cache import StateCache
from litellm.proxy import proxy_server


@pytest.fixture(autouse=True)
def fresh_ui_settings_cache(monkeypatch):
    """UI settings are cached process-wide for ten minutes, so each test starts with none cached."""
    monkeypatch.setattr(proxy_server, "ui_settings_cache", StateCache())
