import json
from typing import Final

import google.auth
import pytest
import responses
from google.oauth2.credentials import Credentials

from litellm.llms.base_llm.auth.google_id_token import google_service_account_id_token

_ACCOUNT: Final = "developer@example.iam.gserviceaccount.com"
_ENDPOINT: Final = f"https://iamcredentials.googleapis.com/v1/projects/-/serviceAccounts/{_ACCOUNT}:generateIdToken"


@responses.activate
def test_user_adc_only_needs_generate_id_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(google.auth, "default", lambda scopes: (Credentials(token="user-access"), None))
    responses.post(_ENDPOINT, json={"token": "identity"})

    assert google_service_account_id_token(_ACCOUNT, "recipient") == "identity"
    (call,) = responses.calls
    assert call.request.headers["Authorization"] == "Bearer " + "user-access"
    assert json.loads(call.request.body) == {"audience": "recipient", "includeEmail": False}


@responses.activate
def test_iam_redirect_is_not_followed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(google.auth, "default", lambda scopes: (Credentials(token="user-access"), None))
    responses.post(_ENDPOINT, status=307, headers={"Location": "https://elsewhere.invalid/"})

    assert google_service_account_id_token(_ACCOUNT, "recipient") is None
    assert len(responses.calls) == 1
