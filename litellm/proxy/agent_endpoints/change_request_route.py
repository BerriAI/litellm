from __future__ import annotations

from typing_extensions import override

from litellm.proxy.agent_endpoints.change_request_flag import change_requests_enabled
from litellm.proxy.common_utils.switched_route import SwitchedRoute


class ChangeRequestGatedRoute(SwitchedRoute):
    listed = True
    ui_setting = "change_requests_own_route_only"

    @property
    @override
    def switched_off(self) -> bool:
        return not change_requests_enabled()
