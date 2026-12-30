#### Analytics Endpoints #####
import os
import re
from functools import cache
from typing import Final

from fastapi import APIRouter, Request, Response

from litellm._logging import verbose_proxy_logger
from litellm.proxy.auth.user_api_key_auth import has_iap_jwt
from litellm.proxy.common_utils.claude_code_marketplace_auth import marketplace_auth_required
from litellm.proxy.common_utils.html_forms.default_credentials_hint import should_hide_default_credentials_hint
from litellm.proxy.mcp_server.stdio_gate import is_mcp_stdio_enabled
from litellm.types.proxy.discovery_endpoints.ui_discovery_endpoints import (
    LITELLM_UI_CONFIG_PATH,
    UI_CONFIG_PATH,
    UiDiscoveryEndpoints,
)

router: Final = APIRouter()

SSO_FALLBACK_COOKIE: Final = "litellm_sso_fallback"
_MORE_THAN_ONE_URL: Final = re.compile(r"^\s*(?:https?://)?[^/]*,|,\s*https?://", re.IGNORECASE)


@cache
def _gateway_base_url(configured: str) -> str | None:
    if _MORE_THAN_ONE_URL.search(configured):
        verbose_proxy_logger.warning(
            "Ignoring LITELLM_GATEWAY_URL because it holds more than one URL. Set a single URL, and add regional URLs "
            "under Gateway URLs in the Admin UI settings."
        )
        return None
    return configured.strip().rstrip("/") or None


@router.get(UI_CONFIG_PATH, response_model=UiDiscoveryEndpoints)
@router.get(LITELLM_UI_CONFIG_PATH, response_model=UiDiscoveryEndpoints)
async def get_ui_config(request: Request, response: Response) -> UiDiscoveryEndpoints:
    from litellm.proxy.auth.auth_utils import has_user_setup_sso
    from litellm.proxy.proxy_server import general_settings, general_settings_view
    from litellm.proxy.utils import get_proxy_base_url, get_server_root_path

    auto_redirect_ui_login_to_sso: Final = (
        os.getenv("AUTO_REDIRECT_UI_LOGIN_TO_SSO", "false").lower() == "true"
        or general_settings.get("auto_redirect_ui_login_to_sso", False) is True
    )
    admin_ui_disabled: Final = os.getenv("DISABLE_ADMIN_UI", "false").lower() == "true"
    use_si_terminology: Final = os.getenv("LITELLM_UI_USE_SI_TERMINOLOGY", "false").lower() == "true"
    hide_default_credentials_hint: Final = should_hide_default_credentials_hint(general_settings)

    settings: Final = general_settings_view()
    app: Final[object] = getattr(request, "app", None)
    state: Final[object] = getattr(app, "state", None)
    iap_request: Final = not admin_ui_disabled and has_iap_jwt(request, settings)
    if settings.get("enable_jwt_auth") is True and settings.get("litellm_key_header_name") is not None:
        response.headers.update({"Cache-Control": "no-store"})
    sso_configured: Final = iap_request or has_user_setup_sso()

    from litellm.proxy.proxy_server import proxy_config

    is_control_plane: Final = len(proxy_config.worker_registry) > 0

    return UiDiscoveryEndpoints(
        server_root_path=get_server_root_path(),
        proxy_base_url=get_proxy_base_url(),
        gateway_base_url=_gateway_base_url(os.getenv("LITELLM_GATEWAY_URL", "")),
        auto_redirect_to_sso=sso_configured
        and (iap_request or auto_redirect_ui_login_to_sso)
        and request.cookies.get(SSO_FALLBACK_COOKIE) != "1",
        admin_ui_disabled=admin_ui_disabled,
        agent_discovery_enabled=not admin_ui_disabled
        and settings.get("show_discovery_tab") is True
        and getattr(state, "discovery", None) is not None,
        sso_configured=sso_configured,
        hide_default_credentials_hint=hide_default_credentials_hint,
        is_control_plane=is_control_plane,
        workers=proxy_config.worker_registry if is_control_plane else [],
        mcp_stdio_enabled=is_mcp_stdio_enabled(),
        use_si_terminology=use_si_terminology,
        claude_code_marketplace_auth_required=marketplace_auth_required(),
    )
