"""A person's dashboard login, through the same route the dashboard posts to."""

import uuid
from typing import Final

import jwt

from .client import Gateway, Scenario, string_value
from .database import write_rows


def signed_in(gateway: Gateway, scenario: Scenario, user_id: str) -> str:
    """The key the dashboard sends for this user after they sign in with a password."""
    email: Final = f"{user_id}@example.com"
    password: Final = f"Aa1!{uuid.uuid4().hex}"
    gateway.post("/user/update", {"user_id": user_id, "user_email": email, "password": password})
    write_rows(
        'UPDATE "LiteLLM_UserTable" SET password_reset_required = false WHERE user_id = %s',
        (user_id,),
        database_url=gateway.database_url,
    )
    response: Final = gateway.client.post("/v2/login", json={"username": email, "password": password})
    assert response.status_code == 200, response.text
    claims: Final = jwt.decode(string_value(response.json()["token"]), options={"verify_signature": False})
    key: Final = string_value(claims["key"])
    scenario.cleanups.callback(scenario.delete_key, key)
    return key
