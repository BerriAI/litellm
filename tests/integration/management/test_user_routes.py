import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Final

from tests.integration._support.client import Gateway, object_value
from tests.integration._support.database import read_rows


def test_concurrent_user_creation_persists_models_and_aliases(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        model: Final = scenario.model()
        alias: Final = f"alias-{uuid.uuid4().hex}"
        with ThreadPoolExecutor(max_workers=10) as pool:
            users: Final = list(pool.map(lambda _: scenario.user(models=[model], aliases={alias: model}), range(10)))
        assert len(set(users)) == 10
        rows: Final = [
            read_rows('SELECT models FROM "LiteLLM_UserTable" WHERE user_id = %s', (user,)) for user in users
        ]
        assert rows == [[{"models": [model]}]] * len(users)


def test_user_info_serves_admin_and_self_and_denies_other_users(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        user: Final = scenario.user(user_role="internal_user")
        own_key: Final = scenario.key(user_id=user)
        other: Final = scenario.user(user_role="internal_user")
        other_key: Final = scenario.key(user_id=other)
        admin: Final = object_value(gateway.get("/user/info", {"user_id": user})["user_info"])
        assert admin["user_id"] == user
        own: Final = gateway.request("GET", "/user/info", params={"user_id": user}, key=own_key)
        assert own.status_code == 200, own.text
        assert object_value(object_value(own.json())["user_info"])["user_id"] == user
        denied: Final = gateway.request("GET", "/user/info", params={"user_id": user}, key=other_key)
        assert denied.status_code == 403, denied.text


def test_user_info_resolves_space_user_id_encoded_with_plus_and_percent20(gateway: Gateway) -> None:
    suffix: Final = uuid.uuid4().hex[:8]
    spaced_user_id: Final = f"John Doe {suffix}"
    plus_encoded: Final = spaced_user_id.replace(" ", "+")
    percent_encoded: Final = spaced_user_id.replace(" ", "%20")

    with gateway.scenario() as scenario:
        user: Final = scenario.user(user_id=spaced_user_id, user_role="internal_user")
        own_key: Final = scenario.key(user_id=user)
        other_user: Final = scenario.user(user_role="internal_user")
        other_key: Final = scenario.key(user_id=other_user)

        for path in (
            f"/v2/user/info?user_id={plus_encoded}",
            f"/v2/user/info?user_id={percent_encoded}",
        ):
            admin_resp = gateway.request("GET", path)
            assert admin_resp.status_code == 200, f"{path}: {admin_resp.text}"
            assert object_value(admin_resp.json())["user_id"] == spaced_user_id

        own_v2 = gateway.request("GET", f"/v2/user/info?user_id={plus_encoded}", key=own_key)
        assert own_v2.status_code == 200, own_v2.text
        assert object_value(own_v2.json())["user_id"] == spaced_user_id

        denied_v2 = gateway.request("GET", f"/v2/user/info?user_id={plus_encoded}", key=other_key)
        assert denied_v2.status_code in (403, 404), denied_v2.text

        for path in (
            f"/user/info?user_id={plus_encoded}",
            f"/user/info?user_id={percent_encoded}",
        ):
            admin_v1 = gateway.request("GET", path)
            assert admin_v1.status_code == 200, f"{path}: {admin_v1.text}"
            assert object_value(object_value(admin_v1.json())["user_info"])["user_id"] == spaced_user_id

        own_v1 = gateway.request("GET", f"/user/info?user_id={plus_encoded}", key=own_key)
        assert own_v1.status_code == 200, own_v1.text
        assert object_value(object_value(own_v1.json())["user_info"])["user_id"] == spaced_user_id

        denied_v1 = gateway.request("GET", f"/user/info?user_id={plus_encoded}", key=other_key)
        assert denied_v1.status_code == 403, denied_v1.text


def test_user_info_preserves_literal_plus_user_id_and_blocks_cross_user_lookup(gateway: Gateway) -> None:
    suffix: Final = uuid.uuid4().hex[:8]
    plus_user_id: Final = f"alice+ops-{suffix}@example.com"
    space_user_id: Final = f"alice ops-{suffix}@example.com"
    encoded_plus: Final = plus_user_id.replace("+", "%2B").replace("@", "%40")

    with gateway.scenario() as scenario:
        scenario.user(user_id=plus_user_id, user_role="internal_user")
        space_user: Final = scenario.user(user_id=space_user_id, user_role="internal_user")
        space_user_key: Final = scenario.key(user_id=space_user)

        for path in (
            f"/v2/user/info?user_id={plus_user_id}",
            f"/v2/user/info?user_id={encoded_plus}",
        ):
            resp = gateway.request("GET", path)
            assert resp.status_code == 200, f"{path}: {resp.text}"
            assert object_value(resp.json())["user_id"] == plus_user_id

        for path in (
            f"/user/info?user_id={plus_user_id}",
            f"/user/info?user_id={encoded_plus}",
        ):
            resp = gateway.request("GET", path)
            assert resp.status_code == 200, f"{path}: {resp.text}"
            assert object_value(object_value(resp.json())["user_info"])["user_id"] == plus_user_id

        v2_self = gateway.request("GET", f"/v2/user/info?user_id={plus_user_id}", key=space_user_key)
        assert v2_self.status_code == 200, v2_self.text
        assert object_value(v2_self.json())["user_id"] == space_user_id

        v1_self = gateway.request("GET", f"/user/info?user_id={plus_user_id}", key=space_user_key)
        assert v1_self.status_code == 200, v1_self.text
        assert object_value(object_value(v1_self.json())["user_info"])["user_id"] == space_user_id
