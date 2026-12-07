"""Binding between a delegated resource grant and the Moyai deployment the admin connected."""

from __future__ import annotations

import hashlib
from typing import Final

MOYAI_CALLBACK_PATH: Final = "/auth/litellm/callback"
HOSTED_DEPLOYMENT_ID: Final = "hosted_deployment_id"


def deployment_id_for_callback(callback: str) -> str:
    return hashlib.sha256(callback.encode()).hexdigest()


def is_connected_deployment(binding: object, connected_url: str | None) -> bool:
    if not connected_url:
        return False
    return binding == deployment_id_for_callback(connected_url.rstrip("/") + MOYAI_CALLBACK_PATH)


async def connected_moyai_url() -> str | None:
    from litellm.proxy.ui_crud_endpoints.proxy_setting_endpoints import get_connected_moyai_url

    return await get_connected_moyai_url()
