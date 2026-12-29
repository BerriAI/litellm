from typing import Final

import pytest

from litellm.proxy import proxy_server

_SETTING: Final = "enable_custom_roles"


def switch_roles(monkeypatch: pytest.MonkeyPatch, on: bool | str | None) -> None:
    """Sets the general setting for one test. None leaves it unset."""
    if on is None:
        monkeypatch.delitem(proxy_server.general_settings, _SETTING, raising=False)
    else:
        monkeypatch.setitem(proxy_server.general_settings, _SETTING, on)
