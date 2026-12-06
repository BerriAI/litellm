import os
from collections.abc import Mapping
from dataclasses import dataclass
from html import escape
from typing import Final
from urllib.parse import urlsplit


@dataclass(frozen=True, slots=True)
class CliSsoBranding:
    platform_name: str | None = None
    logo_url: str | None = None
    logo_url_dark: str | None = None
    favicon_url: str | None = None

    @property
    def name_html(self) -> str:
        return escape(self.platform_name or "LiteLLM")

    @property
    def favicon_html(self) -> str:
        return f'<link rel="icon" href="{escape(self.favicon_url)}">' if self.favicon_url else ""

    @property
    def logo_html(self) -> str:
        if not self.logo_url:
            return ""
        image: Final = f'<img class="cli-brand-logo" src="{escape(self.logo_url)}" alt="">'
        if not self.logo_url_dark:
            return image
        dark_source: Final = escape(self.logo_url_dark)
        return f'<picture><source media="(prefers-color-scheme: dark)" srcset="{dark_source}">{image}</picture>'


DEFAULT_CLI_SSO_BRANDING: Final = CliSsoBranding()


def _public_asset_url(value: str) -> bool:
    try:
        parsed: Final = urlsplit(value)
    except ValueError:
        return False
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def _asset_url(stored: object, env_value: str, proxied_url: str) -> str | None:
    if isinstance(stored, str) and _public_asset_url(stored.strip()):
        return stored.strip()
    value: Final = env_value.strip()
    if not value:
        return None
    return value if _public_asset_url(value) else proxied_url


def resolve_cli_sso_branding(
    settings: Mapping[str, object], asset_base_url: str, *, environment: Mapping[str, str] | None = None
) -> CliSsoBranding:
    platform_name: Final = settings.get("cli_platform_name")
    base: Final = asset_base_url.rstrip("/")
    light_asset: Final = f"{base}/get_image?theme=light"
    env: Final = os.environ if environment is None else environment
    logo_dark: Final = _asset_url(
        settings.get("logo_url_dark"), env.get("UI_LOGO_PATH_DARK", ""), f"{base}/get_image?theme=dark"
    )
    logo: Final = _asset_url(settings.get("logo_url"), env.get("UI_LOGO_PATH", ""), light_asset)
    return CliSsoBranding(
        platform_name=(platform_name.strip() or None) if isinstance(platform_name, str) else None,
        logo_url=logo or (light_asset if logo_dark else None),
        logo_url_dark=logo_dark,
        favicon_url=_asset_url(settings.get("favicon_url"), env.get("LITELLM_FAVICON_URL", ""), f"{base}/get_favicon"),
    )
