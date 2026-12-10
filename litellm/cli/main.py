"""Backward-compatible re-export of :mod:`litellm_cli.main`."""

from litellm_cli.main import (
    CLI_PACKAGE,
    SDK_PACKAGE,
    cli,
    litellm_proxy_cli,
    proxy_server,
    proxy_worker_app,
    without_gc_pauses,
)

__all__ = [
    "CLI_PACKAGE",
    "SDK_PACKAGE",
    "cli",
    "litellm_proxy_cli",
    "proxy_server",
    "proxy_worker_app",
    "without_gc_pauses",
]
