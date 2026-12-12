"""Check that the MCP server presets an admin picks from in the UI work on a default proxy."""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final
from urllib.parse import quote

import httpx2

REGISTRY_PATH: Final = Path("litellm/proxy/mcp_registry.json")
UI_CONFIG_PATH: Final = "/.well-known/litellm-ui-config"
STDIO_DISABLED: Final = "stdio disabled by default"
PACKAGE_MISSING: Final = "package not published"
PACKAGE_DEPRECATED: Final = "package deprecated"
URL_UNREACHABLE: Final = "url unreachable"
LOCAL_HOSTS: Final = ("localhost", "127.0.0.1", "0.0.0.0")


@dataclass(frozen=True)
class PackageStatus:
    exists: bool
    deprecated: bool


@dataclass(frozen=True)
class PresetCheck:
    name: str
    transport: str
    target: str
    problems: tuple[str, ...]


def load_presets(litellm_root: Path) -> list[Mapping[str, object]]:
    path: Final = litellm_root / REGISTRY_PATH
    return list(json.loads(path.read_text())["servers"]) if path.exists() else []


def package_name(preset: Mapping[str, object]) -> str | None:
    args: Final = [str(arg) for arg in preset.get("args") or [] if not str(arg).startswith("-")]
    return args[0] if preset.get("command") in ("npx", "uvx") and args else None


def classify(
    preset: Mapping[str, object],
    stdio_enabled: bool,
    package: PackageStatus | None,
    url_status: int | None,
) -> PresetCheck:
    transport: Final = str(preset.get("transport", ""))
    url: Final = str(preset.get("url") or "")
    problems: list[str] = []
    if transport == "stdio" and not stdio_enabled:
        problems.append(STDIO_DISABLED)
    if package is not None and not package.exists:
        problems.append(PACKAGE_MISSING)
    if package is not None and package.deprecated:
        problems.append(PACKAGE_DEPRECATED)
    if url and (url_status is None or url_status in (404, 410) or url_status >= 500):
        problems.append(URL_UNREACHABLE)
    return PresetCheck(str(preset.get("name", "")), transport, package_name(preset) or url or "", tuple(problems))


async def _npm(client: httpx2.AsyncClient, name: str) -> PackageStatus:
    response: Final = await client.get(f"https://registry.npmjs.org/{quote(name, safe='@')}")
    if response.status_code == 404:
        return PackageStatus(False, False)
    response.raise_for_status()
    document: Final = response.json()
    latest: Final = document.get("dist-tags", {}).get("latest")
    return PackageStatus(True, bool(document.get("versions", {}).get(latest, {}).get("deprecated")))


async def _pypi(client: httpx2.AsyncClient, name: str) -> PackageStatus:
    response: Final = await client.get(f"https://pypi.org/pypi/{name}/json")
    if response.status_code == 404:
        return PackageStatus(False, False)
    response.raise_for_status()
    classifiers: Final = response.json().get("info", {}).get("classifiers", [])
    return PackageStatus(True, any("Inactive" in classifier for classifier in classifiers))


async def _url_status(client: httpx2.AsyncClient, url: str) -> int | None:
    if httpx2.URL(url).host in LOCAL_HOSTS:
        return None
    try:
        return (await client.get(url, headers={"Accept": "application/json, text/event-stream"})).status_code
    except httpx2.HTTPError:
        return None


async def _check(client: httpx2.AsyncClient, preset: Mapping[str, object], stdio_enabled: bool) -> PresetCheck:
    name: Final = package_name(preset)
    lookup: Final = _npm if preset.get("command") == "npx" else _pypi
    package: Final = await lookup(client, name) if name else None
    url: Final = str(preset.get("url") or "")
    return classify(preset, stdio_enabled, package, await _url_status(client, url) if url else None)


async def check_presets(presets: Sequence[Mapping[str, object]], stdio_enabled: bool) -> list[PresetCheck]:
    async with httpx2.AsyncClient(timeout=httpx2.Timeout(15), follow_redirects=True) as client:
        return list(await asyncio.gather(*(_check(client, preset, stdio_enabled) for preset in presets)))


async def proxy_stdio_enabled(client: httpx2.AsyncClient, proxy_url: str) -> bool:
    response: Final = await client.get(proxy_url + UI_CONFIG_PATH)
    return bool(response.json().get("mcp_stdio_enabled", True)) if response.is_success else True


def preset_report(checks: Sequence[PresetCheck], stdio_enabled: bool) -> dict[str, object]:
    usable: Final = [check for check in checks if not check.problems]
    return {
        "score": round(len(usable) / len(checks), 2) if checks else None,
        "presets": len(checks),
        "usable": len(usable),
        "stdio_enabled": stdio_enabled,
        "problems": dict(Counter(problem for check in checks for problem in check.problems)),
        "broken": {check.name: list(check.problems) for check in checks if check.problems},
    }
