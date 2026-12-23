from __future__ import annotations

from typing_extensions import override

from litellm.proxy.agent_endpoints.change_request_flag import change_requests_enabled
from litellm.proxy.common_utils.switched_route import SwitchedRoute


class ChangeRequestGatedRoute(SwitchedRoute):
    """A route that does not exist while change requests are off. The API docs list it either way."""

    listed = True

    @property
    @override
    def switched_off(self) -> bool:
        return not change_requests_enabled()
