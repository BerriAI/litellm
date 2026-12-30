import hashlib
import re
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Final

import httpx
import psycopg
import yaml
from pydantic import JsonValue, TypeAdapter

from tests.integration._support.client import Gateway, string_value
from tests.integration._support.database import scratch_database, write_rows
from tests.integration._support.process import owned_proxy_process

_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_TOKEN: Final = re.compile(r"litellm-setup-[A-Za-z0-9_-]+")
_ROUTE: Final = "/setup/first_admin"
_REMOVED: Final = ("DATABASE_URL_READ_REPLICA", "LITELLM_MASTER_KEY")


def _config(directory: Path) -> Path:
    path: Final = directory / f"first-admin-{uuid.uuid4().hex}.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "model_list": [],
                "general_settings": {"store_model_in_db": False, "disable_master_key": True},
                "litellm_settings": {"cache": False},
            }
        )
    )
    return path


@contextmanager
def _proxy_without_master_key(
    gateway: Gateway, directory: Path, database_url: str, workers: int = 2
) -> Iterator[tuple[Gateway, frozenset[str]]]:
    with owned_proxy_process(
        gateway,
        directory,
        {"DATABASE_URL": database_url},
        config=_config(directory),
        remove_environment=_REMOVED,
        workers=workers,
    ) as owned:
        yield owned.gateway, frozenset(_TOKEN.findall(owned.log.read_text()))


def _claim(proxy: Gateway, token: str, user_id: str | None = None) -> httpx.Response:
    return proxy.client.post(_ROUTE, json={"setup_token": token, **({"user_id": user_id} if user_id else {})})


def test_the_setup_token_creates_one_first_admin_and_then_stops_working(gateway: Gateway, tmp_path: Path) -> None:
    admin_id: Final = f"integration-first-admin-{uuid.uuid4().hex}"
    with scratch_database() as database_url:
        with _proxy_without_master_key(gateway, tmp_path, database_url) as (_, first_boot):
            pass
        with _proxy_without_master_key(gateway, tmp_path, database_url) as (proxy, second_boot):
            no_credential: Final = proxy.client.post("/key/generate", json={}).status_code
            wrong: Final = _claim(proxy, f"litellm-setup-{uuid.uuid4().hex}").status_code
            (token,) = second_boot
            with ThreadPoolExecutor(max_workers=2) as pool:
                racing: Final = tuple(pool.map(lambda _: _claim(proxy, token, admin_id), range(2)))
            won: Final = [_JSON_OBJECT.validate_json(reply.content) for reply in racing if reply.status_code == 200]
            admin_key: Final = string_value(won[0]["key"])
            minted: Final = proxy.request("POST", "/key/generate", {}, key=admin_key).status_code
            info: Final = proxy.request("GET", "/user/info", params={"user_id": admin_id}, key=admin_key)
            reused: Final = _claim(proxy, token).status_code
        with _proxy_without_master_key(gateway, tmp_path, database_url) as (restarted, after_admin):
            after_restart: Final = _claim(restarted, token).status_code

    assert len(first_boot) == 1
    assert second_boot == first_boot
    assert (no_credential, wrong) == (401, 401)
    assert sorted(reply.status_code for reply in racing) == [200, 410]
    assert string_value(won[0]["user_id"]) == admin_id
    assert minted == 200
    assert info.status_code == 200
    user_info: Final = _JSON_OBJECT.validate_python(_JSON_OBJECT.validate_json(info.content)["user_info"])
    assert user_info["user_role"] == "proxy_admin"
    assert reused == 410
    assert after_admin == frozenset()
    assert after_restart == 410


def test_claiming_an_existing_cached_user_makes_its_new_key_an_admin_key_at_once(
    gateway: Gateway, tmp_path: Path
) -> None:
    user_id: Final = f"integration-existing-user-{uuid.uuid4().hex}"
    user_key: Final = f"sk-integration-{uuid.uuid4().hex}"
    with scratch_database() as database_url:
        with _proxy_without_master_key(gateway, tmp_path, database_url, workers=1) as (proxy, boot):
            write_rows(
                'INSERT INTO "LiteLLM_UserTable" (user_id, user_role) VALUES (%s, %s)',
                (user_id, "internal_user"),
                database_url=database_url,
            )
            write_rows(
                'INSERT INTO "LiteLLM_VerificationToken" (token, user_id) VALUES (%s, %s)',
                (hashlib.sha256(user_key.encode()).hexdigest(), user_id),
                database_url=database_url,
            )
            as_user: Final = proxy.request("GET", "/user/info", params={"user_id": user_id}, key=user_key).status_code
            (token,) = boot
            claimed: Final = _claim(proxy, token, user_id)
            admin_key: Final = string_value(_JSON_OBJECT.validate_json(claimed.content)["key"])
            created: Final = proxy.request(
                "POST", "/user/new", {"user_id": f"integration-made-by-admin-{uuid.uuid4().hex}"}, key=admin_key
            ).status_code

    assert as_user == 200
    assert claimed.status_code == 200
    assert created == 200


def test_a_held_setup_lock_never_blocks_startup_and_an_admin_retires_the_printed_token(
    gateway: Gateway, tmp_path: Path
) -> None:
    admin_id: Final = f"integration-other-admin-{uuid.uuid4().hex}"
    with scratch_database() as database_url:
        with _proxy_without_master_key(gateway, tmp_path, database_url, workers=1) as (_, first_boot):
            pass
        write_rows(
            'INSERT INTO "LiteLLM_UserTable" (user_id, user_role) VALUES (%s, %s)',
            (admin_id, "proxy_admin"),
            database_url=database_url,
        )
        with psycopg.connect(database_url, autocommit=True) as holder:
            holder.execute("SELECT pg_advisory_lock(hashtext(%s))", ("first_admin_setup_token",))
            with _proxy_without_master_key(gateway, tmp_path, database_url, workers=1) as (_, while_locked):
                pass
        with _proxy_without_master_key(gateway, tmp_path, database_url, workers=1) as (_, with_admin):
            pass
        write_rows(
            'UPDATE "LiteLLM_UserTable" SET user_role = %s WHERE user_id = %s',
            ("internal_user", admin_id),
            database_url=database_url,
        )
        with _proxy_without_master_key(gateway, tmp_path, database_url, workers=1) as (proxy, after_demotion):
            (printed_before_the_admin,) = first_boot
            reused: Final = _claim(proxy, printed_before_the_admin).status_code

    assert len(first_boot) == 1
    assert while_locked == frozenset()
    assert with_admin == frozenset()
    assert len(after_demotion) == 1
    assert after_demotion != first_boot
    assert reused == 401


def test_the_setup_route_is_not_found_on_a_proxy_with_a_master_key(gateway: Gateway) -> None:
    assert gateway.client.post(_ROUTE, json={"setup_token": f"litellm-setup-{uuid.uuid4().hex}"}).status_code == 404
