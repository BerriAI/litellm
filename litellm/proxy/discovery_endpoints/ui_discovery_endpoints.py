#### Analytics Endpoints #####
import os
import re
from typing import Final

from fastapi import APIRouter, Request, Response

from litellm._logging import verbose_proxy_logger
from litellm.proxy.auth.user_api_key_auth import has_iap_jwt
from litellm.proxy.common_utils.claude_code_marketplace_auth import marketplace_auth_required
from litellm.proxy.common_utils.html_forms.default_credentials_hint import should_hide_default_credentials_hint
from litellm.proxy.mcp_server.stdio_gate import is_mcp_stdio_enabled
from litellm.types.proxy.discovery_endpoints.ui_discovery_endpoints import (
    UiDiscoveryEndpoints,
)

router: Final = APIRouter()

SSO_FALLBACK_COOKIE: Final = "litellm_sso_fallback"

DEFAULT_UI_CURRENCY: Final = "USD"


def _ui_currency() -> str:
    raw: Final = os.getenv("LITELLM_UI_CURRENCY", "").strip()
    if not raw:
        return DEFAULT_UI_CURRENCY
    if re.fullmatch("[A-Za-z]{3}", raw):
        return raw.upper()
    verbose_proxy_logger.warning(
        "LITELLM_UI_CURRENCY=%r is not a 3-letter ISO 4217 code, the Admin UI shows %s instead",
        raw,
        DEFAULT_UI_CURRENCY,
    )
    return DEFAULT_UI_CURRENCY


@router.get("/.well-known/litellm-ui-config", response_model=UiDiscoveryEndpoints)
@router.get("/litellm/.well-known/litellm-ui-config", response_model=UiDiscoveryEndpoints)  # if mounted at root path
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
    iap_request: Final = not admin_ui_disabled and has_iap_jwt(request, settings)
    if settings.get("enable_jwt_auth") is True and settings.get("litellm_key_header_name") is not None:
        response.headers.update({"Cache-Control": "no-store"})
    sso_configured: Final = iap_request or has_user_setup_sso()

    from litellm.proxy.proxy_server import proxy_config

    is_control_plane: Final = len(proxy_config.worker_registry) > 0

    raw_gateway_base_url: Final[str | None] = os.getenv("LITELLM_GATEWAY_URL")
    gateway_base_url: Final[str | None] = (
        raw_gateway_base_url.strip().rstrip("/") or None if raw_gateway_base_url is not None else None
    )

    return UiDiscoveryEndpoints(
        server_root_path=get_server_root_path(),
        proxy_base_url=get_proxy_base_url(),
        gateway_base_url=gateway_base_url,
        auto_redirect_to_sso=sso_configured
        and (iap_request or auto_redirect_ui_login_to_sso)
        and request.cookies.get(SSO_FALLBACK_COOKIE) != "1",
        admin_ui_disabled=admin_ui_disabled,
        sso_configured=sso_configured,
        hide_default_credentials_hint=hide_default_credentials_hint,
        is_control_plane=is_control_plane,
        workers=proxy_config.worker_registry if is_control_plane else [],
        mcp_stdio_enabled=is_mcp_stdio_enabled(),
        use_si_terminology=use_si_terminology,
        currency=_ui_currency(),
        claude_code_marketplace_auth_required=marketplace_auth_required(),
    )
