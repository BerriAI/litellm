import json
from typing import Final

from litellm.litellm_core_utils.cli_keyring import SYSTEM_KEYRING, SecretVault
from litellm.litellm_core_utils.cli_token_utils import CliTokenRecord, is_cli_token_fresh, read_cli_token

MCP_HEADERS_FLAG: Final = "--mcp-headers"
MCP_API_KEY_HEADER: Final = "x-litellm-api-key"


def fresh_login_mcp_headers(gateway: str, *, vault: SecretVault = SYSTEM_KEYRING) -> str | None:
    login: Final = read_cli_token(vault=vault)
    if not isinstance(login, CliTokenRecord) or login.base_url != gateway.rstrip("/"):
        return None
    if not login.key or not is_cli_token_fresh(login):
        return None
    return json.dumps({MCP_API_KEY_HEADER: f"Bearer {login.key}"})
