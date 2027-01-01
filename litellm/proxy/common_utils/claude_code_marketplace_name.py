from typing import Final

from pydantic import ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.types.proxy.claude_code_endpoints import (
    CLAUDE_CODE_MARKETPLACE_NAME_ADAPTER,
    CLAUDE_CODE_MARKETPLACE_NAME_SETTING,
    DEFAULT_CLAUDE_CODE_MARKETPLACE_NAME,
)


def marketplace_name() -> str:
    from litellm.proxy.proxy_server import general_settings_view

    configured: Final = general_settings_view().get(CLAUDE_CODE_MARKETPLACE_NAME_SETTING)
    if configured is None:
        return DEFAULT_CLAUDE_CODE_MARKETPLACE_NAME
    try:
        return CLAUDE_CODE_MARKETPLACE_NAME_ADAPTER.validate_python(configured)
    except ValidationError:
        verbose_proxy_logger.warning(
            "general_settings.%s %r is not a valid marketplace name, serving %r",
            CLAUDE_CODE_MARKETPLACE_NAME_SETTING,
            configured,
            DEFAULT_CLAUDE_CODE_MARKETPLACE_NAME,
        )
        return DEFAULT_CLAUDE_CODE_MARKETPLACE_NAME
