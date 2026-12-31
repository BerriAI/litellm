from __future__ import annotations

from litellm.proxy.common_utils.general_settings_flag import general_setting_is_on


def change_requests_enabled() -> bool:
    """Whether this proxy has the `enable_change_requests` general setting on. Without a proxy it is off."""
    return general_setting_is_on("enable_change_requests")
