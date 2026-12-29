import base64
import uuid
from collections.abc import Iterator
from hashlib import sha256
from typing import Final

import jwt
import pytest
from integration._support.client import Gateway, string_value
from integration._support.process import OwnedState, owned_proxy

CURRENT_USER: Final = "/management/v1/users/me"
ADMIN_EMAIL: Final = f"sso-admin-{uuid.uuid4().hex}@example.com"


@pytest.fixture(scope="module")
def experimental_login_proxy(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    with owned_proxy(
        session_gateway,
        tmp_path_factory.mktemp("experimental-ui-login"),
        {"EXPERIMENTAL_UI_LOGIN": "True", "UI_USERNAME": ADMIN_EMAIL},
        state=OwnedState.PRIVATE,
    ) as proxy:
        yield proxy


def _dashboard_session_key(proxy: Gateway) -> str:
    response: Final = proxy.client.post("/v2/login", json={"username": ADMIN_EMAIL, "password": proxy.key})
    assert response.status_code == 200, response.text
    claims: Final = jwt.decode(string_value(response.json()["token"]), options={"verify_signature": False})
    return string_value(claims["key"])


def test_experimental_dashboard_session_reports_the_saved_email_of_its_user(experimental_login_proxy: Gateway) -> None:
    opaque_alias: Final = base64.b64encode(uuid.uuid4().bytes + uuid.uuid4().bytes).decode()
    with experimental_login_proxy.scenario() as scenario:
        user_id: Final = scenario.user(user_email=ADMIN_EMAIL, user_alias=opaque_alias, user_role="proxy_admin")
        session_key: Final = _dashboard_session_key(experimental_login_proxy)
        assert (
            experimental_login_proxy.rows(
                'SELECT token FROM "LiteLLM_VerificationToken" WHERE token = %s',
                (sha256(session_key.encode()).hexdigest(),),
            )
            == []
        ), "the session must be the stateless experimental token, which no key row backs"

        current_user: Final = experimental_login_proxy.request("GET", CURRENT_USER, key=session_key)

        assert current_user.status_code == 200, current_user.text
        assert current_user.json() == {
            "user_id": user_id,
            "user_role": "proxy_admin",
            "user_email": ADMIN_EMAIL,
            "user_alias": opaque_alias,
        }


def test_experimental_dashboard_session_keeps_the_alias_for_a_user_saved_without_an_email(
    experimental_login_proxy: Gateway,
) -> None:
    session_key: Final = _dashboard_session_key(experimental_login_proxy)
    before: Final = experimental_login_proxy.request("GET", CURRENT_USER, key=session_key)
    assert before.status_code == 200, before.text
    admin_id: Final = string_value(before.json()["user_id"])
    assert experimental_login_proxy.rows(
        'SELECT user_email FROM "LiteLLM_UserTable" WHERE user_id = %s', (admin_id,)
    ) == [{"user_email": None}], "the signed-in admin must be saved without an email"
    experimental_login_proxy.post("/user/update", {"user_id": admin_id, "user_alias": "Saved Alias"})

    current_user: Final = experimental_login_proxy.request("GET", CURRENT_USER, key=session_key)

    assert current_user.status_code == 200, current_user.text
    assert current_user.json() == {
        "user_id": admin_id,
        "user_role": "proxy_admin",
        "user_email": None,
        "user_alias": "Saved Alias",
    }
