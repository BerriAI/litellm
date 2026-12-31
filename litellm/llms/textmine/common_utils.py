from collections.abc import Mapping
from typing import Final

from litellm.secret_managers.main import get_secret_str

_EU: Final = "https://eu.documents.textmine.com/v1"
_US: Final = "https://us.documents.textmine.com/v1"


def connection(api_base: str | None, api_key: str | None) -> tuple[str | None, str | None]:
    key: Final = api_key or get_secret_str("TEXTMINE_DOCUMENT_KEY")
    base: Final = api_base.rstrip("/") if api_base else None
    if not key:
        return base, None
    regional: Final = _EU if key.startswith("tdai_eu_") else _US if key.startswith("tdai_us_") else None
    if not api_key and (not regional or base not in (None, regional)):
        return base, None
    if regional:
        if base is not None and base != regional:
            raise ValueError("The TextMine key and API base must be in the same region")
        return regional, key
    if key.startswith("tdai_") or not base:
        raise ValueError("Use a regional TextMine Document AI key or supply an explicit private base and key")
    return base, api_key


def authorization(api_key: str | None, headers: Mapping[str, object]) -> Mapping[str, object]:
    if not api_key:
        raise ValueError("Set TEXTMINE_DOCUMENT_KEY or pass api_key for the requested TextMine region")
    return {
        **{k: v for k, v in headers.items() if k.lower() not in ("authorization", "content-type", "host")},
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }


def endpoint(api_base: str | None, operation: str) -> str:
    if not api_base:
        raise ValueError("A TextMine regional key or an explicit API base is required")
    return f"{api_base.rstrip('/')}/{operation}"
