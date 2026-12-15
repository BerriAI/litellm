from collections.abc import Sequence
from typing import TYPE_CHECKING, Final, Protocol
from urllib.parse import quote

from pydantic import ConfigDict, SecretStr

from litellm.litellm_core_utils.attribute_shapes import require_attributes
from litellm.types.llms.base import LiteLLMBaseModel

if TYPE_CHECKING:
    from google.auth.credentials import Credentials

_IAM: Final = "https://iamcredentials.googleapis.com/v1/projects/-/serviceAccounts"


class _GoogleAuth(Protocol):
    def default(self, *, scopes: Sequence[str]) -> tuple["Credentials", str | None]: ...


class _IdToken(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)
    token: SecretStr


def google_service_account_id_token(service_account: str, audience: str) -> str | None:
    import google.auth
    from google.auth.transport.requests import AuthorizedSession

    auth: Final = require_attributes(google.auth, _GoogleAuth, "default")
    credentials, _ = auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    with AuthorizedSession(credentials) as session:
        response: Final = session.post(
            f"{_IAM}/{quote(service_account, safe='@')}:generateIdToken",
            json={"audience": audience, "includeEmail": False},
            allow_redirects=False,
            timeout=10,
        )
    if response.status_code != 200:
        return None
    return _IdToken.model_validate_json(response.content).token.get_secret_value()
