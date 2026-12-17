import base64
import hashlib
import hmac
import json
from typing import Final

import pytest
from fastapi import HTTPException

from litellm.proxy.credential_endpoints.scoped import verify

_KEY: Final = "test-installation-signature-key-for-unit-tests"
_BODY: Final = b'{"action":"list"}'
_NOW: Final = 1800000000


def _assertion() -> str:
    payload = {"timestamp": _NOW, "user": "alice", "team": "red", "nonce": "a" * 32, "installation": "example"}
    encoded = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")
    message = f"credentials.{encoded}.{hashlib.sha256(_BODY).hexdigest()}"
    return f"{encoded}.{hmac.digest(_KEY.encode(), message.encode(), 'sha256').hex()}"


def test_verified_principal_at_clock_skew_boundary() -> None:
    principal = verify(_assertion(), _BODY, "credentials", _KEY, "example", _NOW + 30)
    assert (principal.user, principal.team, principal.admin) == ("alice", "red", False)


@pytest.mark.parametrize(
    ("body", "purpose", "key", "installation", "now"),
    [
        (b'{"action":"shell"}', "credentials", _KEY, "example", _NOW),
        (_BODY, "tool", _KEY, "example", _NOW),
        (_BODY, "credentials", _KEY, "another", _NOW),
        (_BODY, "credentials", "", "example", _NOW),
        (_BODY, "credentials", _KEY, "example", _NOW + 31),
        (_BODY, "credentials", _KEY, "example", _NOW - 31),
    ],
)
def test_rejects_repurposed_or_stale_assertion(
    body: bytes, purpose: str, key: str, installation: str, now: int
) -> None:
    with pytest.raises(HTTPException) as failure:
        verify(_assertion(), body, purpose, key, installation, now)
    assert failure.value.status_code == 403
