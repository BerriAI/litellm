from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from typing import Final

import pytest
from integration.security.test_hide_secrets_tool_traffic import SECRET, TEXT, tool_rig
from pydantic import JsonValue

OPAQUE_ID: Final = base64.b64encode(hashlib.sha256(b"opaque-id").digest() * 2).decode().rstrip("=")


@pytest.mark.parametrize(
    ("detect_secrets_config", "opaque_id_kept"),
    (
        (None, False),
        ({"plugins_removed": [{"name": "Base64HighEntropyString"}]}, True),
    ),
    ids=("bundled-defaults", "plugins-removed"),
)
def test_plugins_removed_drops_only_the_named_detector(
    tmp_path: Path, detect_secrets_config: dict[str, JsonValue] | None, opaque_id_kept: bool
) -> None:
    def configure(configuration: dict[str, JsonValue]) -> None:
        guardrails: Final = configuration["guardrails"]
        assert isinstance(guardrails, list) and isinstance(guardrails[0], dict)
        params: Final = guardrails[0]["litellm_params"]
        assert isinstance(params, dict)
        params["detect_secrets_config"] = detect_secrets_config

    with tool_rig(tmp_path, configure=configure) as rig:
        rig.wire.drain()
        response: Final = rig.proxy.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": "gpt",
                "cache": {"no-cache": True},
                "messages": [{"role": "user", "content": f'{TEXT}\n{{"ref": "{OPAQUE_ID}"}}'}],
            },
        )
        assert response.status_code == 200, response.text
        sent: Final = rig.wire.drain()
        assert len(sent) == 1
        content: Final = json.loads(sent[0].body)["messages"][0]["content"]
        assert SECRET not in content and "[REDACTED]" in content, content
        assert (OPAQUE_ID in content) is opaque_id_kept, content
