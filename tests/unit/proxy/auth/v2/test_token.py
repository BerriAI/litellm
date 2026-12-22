import base64
from typing import Final

import pytest

from litellm.litellm_core_utils.secret_redaction import redact_string
from litellm.proxy._types import UserAPIKeyAuth, hash_token
from litellm.proxy.auth.v2.token import PREFIX, is_personal_access_token, mint


def test_a_minted_token_is_the_prefix_then_32_random_bytes_as_unpadded_base64url() -> None:
    secret: Final = mint()
    body: Final = secret.removeprefix(PREFIX)
    assert secret == PREFIX + body
    assert "=" not in body
    assert len(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4))) == 32
    assert is_personal_access_token(secret)


def test_two_minted_tokens_differ() -> None:
    assert mint() != mint()


@pytest.mark.parametrize(
    "token",
    [None, "", "sk-" + "a" * 43, "Bearer " + PREFIX + "a" * 43, PREFIX.upper() + "a" * 43, "pat-" + "a" * 43],
    ids=["no_credential", "empty", "virtual_key", "bearer_scheme_left_on", "other_case", "prefix_without_sk"],
)
def test_a_token_that_does_not_start_with_the_prefix_is_not_token_shaped(token: str | None) -> None:
    assert not is_personal_access_token(token)


def test_a_minted_token_is_hashed_and_redacted_wherever_a_virtual_key_is() -> None:
    secret: Final = mint()
    assert UserAPIKeyAuth(api_key=secret).api_key == hash_token(secret)
    assert secret not in redact_string(f"Authorization: Bearer {secret}")
