import asyncio
import os
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import yaml
from pydantic import TypeAdapter

from litellm.proxy.auth.master_key_boot_check import DISABLE_MASTER_KEY_SETTING
from litellm.proxy.common_utils.config_includes import resolve_include_file_path, resolve_includes
from litellm.proxy.rust_forward.mode import SWITCH_ENV
from litellm.proxy.rust_forward.platform import Platform
from litellm.proxy.rust_forward.server import Listener, PythonServer, Server

_SECTION: Final = TypeAdapter[Mapping[str, object]](Mapping[str, object])


@dataclass(frozen=True, slots=True)
class StartupError:
    reason: str


def gateway_binary(platform: Platform, scripts_dir: str) -> str | None:
    return shutil.which(os.path.join(scripts_dir, platform.gateway_name))


def startup_check(platform: Platform, server: PythonServer, binary: str | None) -> str | StartupError:
    if server.server in (Server.HYPERCORN, Server.GRANIAN):
        return StartupError(f"{SWITCH_ENV} does not support {server.server.value}")
    if server.server not in platform.servers:
        return StartupError(f"{SWITCH_ENV} does not support {server.server.value} on {platform.name}")
    if server.listener is not Listener.TCP:
        return StartupError(f"{SWITCH_ENV} does not support {server.listener.value} on the public port")
    if _disables_the_master_key(server.config_path):
        return StartupError(f"{SWITCH_ENV} does not support general_settings.{DISABLE_MASTER_KEY_SETTING}")
    if binary is None:
        return StartupError(f"{SWITCH_ENV} requires the litellm-gateway binary from the litellm-proxy package")
    return binary


def _disables_the_master_key(config_path: str | None) -> bool:
    """Whether the config file, with its includes merged as the proxy merges them, sets
    ``general_settings.disable_master_key``, which the gateway does not read. A config that cannot be read counts as
    setting it, since the proxy refuses to start on it anyway."""
    if config_path is None:
        return False
    root: Final = os.path.abspath(config_path)
    try:
        config: Final = asyncio.run(
            resolve_includes(
                config=_mapping(root),
                location=root,
                resolve=lambda entry, declared_in: resolve_include_file_path(entry, declared_in, root),
                read=_read_mapping,
            )
        )
        general_settings: Final = _SECTION.validate_python(config.get("general_settings") or {})
    except (OSError, yaml.YAMLError, ValueError):
        return True
    return bool(general_settings.get(DISABLE_MASTER_KEY_SETTING))


def _mapping(location: str) -> Mapping[str, object]:
    return _SECTION.validate_python(yaml.safe_load(Path(location).read_text()) or {})


async def _read_mapping(location: str) -> Mapping[str, object]:
    return _mapping(location)
