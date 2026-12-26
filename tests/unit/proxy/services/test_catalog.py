from collections.abc import Mapping

import pytest
from pydantic import ValidationError

from litellm.models.agent_session import SessionStanding
from litellm.proxy.services.catalog import parse_config_services, usable_services
from litellm.types.proxy.services import SERVICE_DEFINITION, HttpService, PostgresService

KEY_PLACE = {"in": "header", "name": "Authorization", "ref": "agent/key"}


def definition(**changes: object) -> dict[str, object]:
    return {"name": "stripe", "url": "https://api.example.com", "auth": [KEY_PLACE], **changes}


def stored(**changes: object) -> dict[str, object]:
    settings = {"url": "https://api.example.com", **changes.pop("settings", {})}
    shared = {
        "name": "stripe",
        "type": "http",
        "source": "default",
        "auth": [KEY_PLACE],
        "how_to_use": "",
        "enabled": True,
    }
    return {"service_id": "s1", **shared, "settings": settings, **changes}


def standing(*rows: Mapping[str, object]) -> SessionStanding:
    return SessionStanding.model_validate(
        {
            "agent_usable": True,
            "agent_models": [],
            "team_usable": True,
            "person_usable": True,
            "person_in_team": True,
            "session_live": True,
            "agent_services": ["stripe", "github"],
            "team_services": ["stripe", "github"],
            "person_services": [],
            "stored_services": rows,
        }
    )


def test_services_come_from_the_config_file_and_the_database() -> None:
    configured = parse_config_services([definition(name="github")])
    assert list(usable_services(standing(stored()), configured, "alice")) == ["github", "stripe"]


def test_a_name_in_both_places_is_used_from_neither() -> None:
    configured = parse_config_services([definition(url="https://other.example.com")])
    assert not usable_services(standing(stored()), configured, "alice")


@pytest.mark.parametrize(
    "broken",
    [
        {"auth": []},
        {"type": "ftp"},
        {"settings": {"url": "http://api.example.com"}},
        {"settings": {"allow": [{"methods": ["ANY"]}]}},
    ],
)
def test_a_stored_service_with_wrong_settings_is_left_out_and_the_rest_work(broken: Mapping[str, object]) -> None:
    rows = (stored(**broken), stored(name="github", service_id="s2"))
    assert list(usable_services(standing(*rows), {}, "alice")) == ["github"]


def test_two_config_services_with_one_name_stop_the_proxy() -> None:
    with pytest.raises(ValueError, match="same name"):
        parse_config_services([definition(), definition()])


@pytest.mark.parametrize(
    "changes",
    [
        {"name": "Stripe"},
        {"name": "a/b"},
        {"name": ".."},
        {"url": "http://api.example.com"},
        {"url": "https://" + ":".join(("user", "word")) + "@api.example.com"},
        {"url": "https://user@api.example.com"},
        {"url": "https://api.example.com?x=1"},
        {"url": "https://api.example.com/a/../b"},
        {"url": "file:///etc/passwd"},
        {"url": "https://"},
        {"extra_hosts": ["https://files.example.com"]},
        {"extra_hosts": ["files.example.com/path"]},
        {"extra_hosts": ["a@files.example.com"]},
        {"allow": []},
        {"allow": [{"methods": ["TRACE"], "paths": ["/*"]}]},
        {"allow": [{"methods": ["GET"], "paths": ["v1"]}]},
        {"allow": [{"methods": ["GET"], "paths": ["/a/../b"]}]},
        {"auth": []},
        {"auth": [{**KEY_PLACE, "name": "X\r\nY"}]},
        {"auth": [{**KEY_PLACE, "ref": "agent/../master"}]},
        {"auth": [KEY_PLACE, {"in": "basic", "ref": "agent/other"}]},
        {"auth": [KEY_PLACE, {**KEY_PLACE, "name": "AUTHORIZATION"}]},
        {"auth": [{**KEY_PLACE, "key": "x"}]},
        {"typo": True},
        {"auth": [{"in": "header", "name": "Authorization"}]},
        {"source": "user"},
        {"source": "user", "auth": [{"in": "query", "name": "key"}, {"in": "basic"}]},
        {"source": "user", "auth": []},
    ],
    ids=str,
)
def test_unsafe_settings_are_rejected(changes: Mapping[str, object]) -> None:
    with pytest.raises(ValidationError):
        SERVICE_DEFINITION.validate_python(definition(**changes))


@pytest.mark.parametrize(
    "url", ["http://localhost:8080", "http://127.0.0.1:9", "http://[::1]:9", "https://a.example.com/v2/"]
)
def test_https_and_local_addresses_are_accepted(url: str) -> None:
    assert HttpService.model_validate(definition(url=url)).url == url.rstrip("/")


def postgres(**changes: object) -> dict[str, object]:
    login = {"username_ref": "agent/user", "password_ref": "agent/password"}
    return {
        "name": "analytics",
        "type": "postgres",
        "host": "db.internal",
        "database": "warehouse",
        "auth": login,
        **changes,
    }


@pytest.mark.parametrize(
    ("host", "address"),
    [
        ("db.internal", ("db.internal", 5432)),
        ("db.internal:6432", ("db.internal", 6432)),
        ("[::1]:6432", ("::1", 6432)),
    ],
)
def test_a_database_is_reached_on_the_usual_port_unless_it_names_one(host: str, address: tuple[str, int]) -> None:
    assert PostgresService.model_validate(postgres(host=host)).address == address


@pytest.mark.parametrize(
    "changes",
    [
        {"source": "user"},
        {"host": "postgres://db.internal"},
        {"host": "user:password@db.internal"},
        {"database": "warehouse?sslmode=disable"},
        {"tls": "preferred"},
        {"auth": {"username_ref": "agent/user"}},
        {"auth": {"username": "reader", "password_ref": "agent/password"}},
        {"url": "https://api.example.com"},
        {"type": "mysql"},
    ],
    ids=str,
)
def test_unsafe_database_settings_are_rejected(changes: Mapping[str, object]) -> None:
    with pytest.raises(ValidationError):
        SERVICE_DEFINITION.validate_python(postgres(**changes))
