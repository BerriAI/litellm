from __future__ import annotations

import pytest

_VARIABLE = "LITELLM_ENABLE_AGENT_CHANGE_REQUESTS"


def switch_change_requests(monkeypatch: pytest.MonkeyPatch, on: bool | None) -> None:
    """Turns agent change requests on or off for one test. None leaves the switch unset."""
    if on is None:
        monkeypatch.delenv(_VARIABLE, raising=False)
    else:
        monkeypatch.setenv(_VARIABLE, "true" if on else "false")
