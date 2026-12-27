import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Final

import litellm

SCRIPT: Final = """
import json
import sys
sys.path.insert(0, sys.argv[1])
from fastapi import FastAPI
from fastapi.testclient import TestClient
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.management_endpoints import mcp_management_endpoints
from litellm.proxy.management_endpoints.policy_endpoints import endpoints as policy_endpoints

app = FastAPI()
app.include_router(mcp_management_endpoints.router)
app.include_router(policy_endpoints.router)
app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
client = TestClient(app)
sys.stdout.write(json.dumps({
    "openapi_registry": client.get("/v1/mcp/openapi-registry").json(),
    "policy_templates": client.get("/policy/templates").json(),
}))
"""


def test_bundled_admin_data_is_served_unchanged_by_an_interpreter_whose_locale_encoding_is_not_utf8() -> None:
    package_dir: Final = Path(litellm.__file__).parent
    openapi_registry_text: Final = (package_dir / "proxy" / "openapi_registry.json").read_text(encoding="utf-8")
    policy_templates_text: Final = (package_dir / "policy_templates_backup.json").read_text(encoding="utf-8")
    assert not any(text.isascii() for text in (openapi_registry_text, policy_templates_text))

    result: Final = subprocess.run(
        [sys.executable, "-I", "-X", "utf8=0", "-c", SCRIPT, str(package_dir.parent)],
        env={
            **os.environ,
            "LC_ALL": "C",
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            "LITELLM_LOCAL_POLICY_TEMPLATES": "true",
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "openapi_registry": json.loads(openapi_registry_text),
        "policy_templates": json.loads(policy_templates_text),
    }
