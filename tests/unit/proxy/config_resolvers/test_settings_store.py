from __future__ import annotations

from typing import Final
from unittest.mock import patch

import pytest

from litellm.proxy.config_resolvers.settings_rules import JsonValue
from litellm.proxy.config_resolvers.settings_store import ConfigOwnedKeyError, SettingsStore


def test_general_settings_view_reuses_resolution_but_not_the_callers_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server

    store: Final = SettingsStore("general_settings")
    store.load_yaml({"max_file_size_mb": 5})
    monkeypatch.setattr(proxy_server, "general_settings", store)
    first: Final = proxy_server.general_settings_view()
    original: Final = SettingsStore._resolution_for
    resolutions: Final[list[str]] = []

    def counted(self: SettingsStore, key: str):
        resolutions.append(key)
        return original(self, key)

    with patch.object(
        SettingsStore, "_resolution_for", counted
    ):  # test-quality-ok: count redundant work on a warm read
        second: Final = proxy_server.general_settings_view()

    assert first == second == {"max_file_size_mb": 5}
    assert first is not second
    assert resolutions == []


def test_settings_snapshots_follow_writes_without_changing_earlier_reads() -> None:
    store: Final = SettingsStore("general_settings")
    empty: Final = store.resolved()
    store.load_yaml({"configured": None})
    configured: Final = store.resolved()
    store.apply_db_row("general_settings", {"stored": 1, "configured": 2})
    stored: Final = store.resolved()
    store.apply_runtime_values({"stored": 3})
    runtime: Final = store.resolved()
    store["temporary"] = False
    added: Final = store.resolved()
    del store["stored"]
    removed: Final = store.resolved()
    store.clear()
    cleared: Final = store.resolved()
    store.apply_db_row("general_settings", {"stored": 4})

    assert empty == {}
    assert configured == {"configured": None}
    assert stored == {"configured": None, "stored": 1}
    assert runtime == {"configured": None, "stored": 3}
    assert added == {"configured": None, "stored": 3, "temporary": False}
    assert removed == {"configured": None, "temporary": False}
    assert cleared == {"configured": None}
    assert store.resolved() == {"configured": None, "stored": 4}


def test_settings_store_matches_plain_dict_mapping_operations() -> None:
    store: Final = SettingsStore("general_settings")

    store["none"] = None
    store["false"] = False
    store["zero"] = 0
    store["empty_list"] = []
    store["empty_string"] = ""
    store.update({"updated": "value"})
    defaulted: Final = store.setdefault("defaulted", "default")
    existing: Final = store.setdefault("updated", "other")
    popped: Final = store.pop("updated")

    assert defaulted == "default"
    assert existing == "value"
    assert popped == "value"
    assert store.get("missing") is None
    assert store["none"] is None
    assert "false" in store
    assert tuple(store) == ("none", "false", "zero", "empty_list", "empty_string", "defaulted")
    assert len(store) == 6
    assert dict(store) == {
        "none": None,
        "false": False,
        "zero": 0,
        "empty_list": [],
        "empty_string": "",
        "defaulted": "default",
    }


@pytest.mark.parametrize("operation", ("set", "update", "setdefault", "pop", "delete"))
@pytest.mark.parametrize("initial_value", (None, False, 0, [], ""))
def test_settings_store_mapping_operations_match_a_plain_dict(operation: str, initial_value: JsonValue) -> None:
    expected: dict[str, JsonValue] = {"value": initial_value}
    store: Final = SettingsStore("general_settings")
    store["value"] = initial_value

    match operation:
        case "set":
            expected["value"] = "replacement"
            store["value"] = "replacement"
        case "update":
            expected.update({"value": "replacement", "other": initial_value})
            store.update({"value": "replacement", "other": initial_value})
        case "setdefault":
            assert store.setdefault("value", "replacement") == expected.setdefault("value", "replacement")
            assert store.setdefault("other", initial_value) == expected.setdefault("other", initial_value)
        case "pop":
            assert store.pop("value") == expected.pop("value")
        case "delete":
            del expected["value"]
            del store["value"]
        case _:
            raise AssertionError(f"unexpected operation: {operation}")

    assert dict(store) == expected
    assert tuple(store) == tuple(expected)
    assert len(store) == len(expected)
    assert ("value" in store) is ("value" in expected)


def test_settings_store_keeps_unaffected_runtime_values_on_a_db_row_refresh() -> None:
    store: Final = SettingsStore("general_settings")
    store.load_yaml({"template": "os.environ/SETTING"})
    store.apply_runtime_values({"template": "resolved", "changed": "resolved-runtime"})

    store.apply_db_row("general_settings", {"changed": "database"})

    assert store["template"] == "resolved"
    assert store["changed"] == "database"
    assert store.source("changed") == "db"


def test_settings_store_keeps_a_config_owned_key_when_a_db_row_disagrees() -> None:
    store: Final = SettingsStore("general_settings")
    store.load_yaml({"changed": "config"})

    store.apply_db_row("general_settings", {"changed": "database"})

    assert store["changed"] == "config"
    assert store.source("changed") == "config"


def test_settings_store_keeps_the_resolved_value_of_a_config_owned_key_across_a_db_row() -> None:
    store: Final = SettingsStore("general_settings")
    store.load_yaml({"changed": "os.environ/SETTING"})
    store.apply_runtime_values({"changed": "resolved-config"})

    store.apply_db_row("general_settings", {"changed": "database"})

    assert store["changed"] == "resolved-config"
    assert store.source("changed") == "config"


def test_settings_store_removes_only_runtime_values_affected_by_a_cleared_db_row() -> None:
    store: Final = SettingsStore("general_settings")
    store.load_yaml({"template": "os.environ/SETTING"})
    store.apply_db_row("ui_settings", {"allow_public_health_readiness_details": True})
    store.apply_runtime_values({"template": "resolved", "allow_public_health_readiness_details": True})

    store.apply_db_row("ui_settings", {})

    assert store["template"] == "resolved"
    assert "allow_public_health_readiness_details" not in store


def test_settings_store_preserves_falsy_config_values_and_provenance() -> None:
    store: Final = SettingsStore("general_settings")
    yaml_values: Final = {"none": None, "false": False, "zero": 0, "empty_list": [], "empty_string": ""}

    store.load_yaml(yaml_values)

    assert dict(store) == yaml_values
    assert tuple(store.source(key) for key in yaml_values) == ("config",) * len(yaml_values)


@pytest.mark.parametrize(
    ("yaml_value", "db_value", "expected_value", "expected_source"),
    (
        ("from-config", "from-db", "from-config", "config"),
        ("from-config", None, "from-config", "config"),
        (None, "from-db", None, "config"),
        (None, None, None, "config"),
    ),
)
def test_settings_store_resolves_a_db_row_with_provenance(
    yaml_value: object,
    db_value: object,
    expected_value: object,
    expected_source: str,
) -> None:
    store: Final = SettingsStore("general_settings")
    store.load_yaml({"ordinary": yaml_value})
    store.apply_db_row("general_settings", {"ordinary": db_value})

    assert store["ordinary"] == expected_value
    assert store.source("ordinary") == expected_source


def test_settings_store_gives_every_config_declared_key_to_the_config_file() -> None:
    store: Final = SettingsStore("general_settings")
    store.load_yaml({"max_file_size_mb": 7, "max_parallel_requests": 3})
    store.apply_db_row("general_settings", {"max_file_size_mb": 9, "max_parallel_requests": 11})

    assert dict(store) == {"max_file_size_mb": 7, "max_parallel_requests": 3}
    assert store.source("max_file_size_mb") == "config"
    assert store.source("max_parallel_requests") == "config"


def test_settings_store_gives_a_key_the_config_file_omits_to_the_database() -> None:
    store: Final = SettingsStore("general_settings")
    store.load_yaml({"max_file_size_mb": 7})
    store.apply_db_row("general_settings", {"max_file_size_mb": 9, "max_parallel_requests": 11})

    assert dict(store) == {"max_file_size_mb": 7, "max_parallel_requests": 11}
    assert store.source("max_parallel_requests") == "db"


def test_settings_store_refuses_a_runtime_write_to_a_config_owned_key() -> None:
    store: Final = SettingsStore("general_settings")
    store.load_yaml({"max_parallel_requests": 3})

    with pytest.raises(ConfigOwnedKeyError) as write:
        store["max_parallel_requests"] = 11
    with pytest.raises(ConfigOwnedKeyError):
        del store["max_parallel_requests"]

    assert "max_parallel_requests" in str(write.value)
    assert store["max_parallel_requests"] == 3
    assert store.source("max_parallel_requests") == "config"


def test_settings_store_accepts_a_write_that_does_not_change_a_config_owned_value() -> None:
    store: Final = SettingsStore("general_settings")
    store.load_yaml({"master_key": "os.environ/MASTER_KEY"})
    store.apply_runtime_values({"master_key": "sk-resolved"})

    store["master_key"] = "sk-resolved"

    assert store["master_key"] == "sk-resolved"
    assert store.source("master_key") == "config"


@pytest.mark.timeout(10)
def test_settings_store_clear_removes_every_key_the_config_file_does_not_own() -> None:
    store: Final = SettingsStore("general_settings")
    store.load_yaml({"master_key": "os.environ/MASTER_KEY"})
    store.apply_db_row("general_settings", {"max_parallel_requests": 3, "alerting": ["slack"]})
    store.apply_runtime_values({"master_key": "sk-resolved", "alerting": ["slack"]})
    store["allow_requests_on_db_unavailable"] = True
    del store["alerting"]

    store.clear()

    assert dict(store) == {"master_key": "sk-resolved"}
    assert "alerting" not in store
    with pytest.raises(KeyError):
        store["max_parallel_requests"]


@pytest.mark.timeout(10)
def test_settings_store_clear_then_refill_matches_a_plain_dict() -> None:
    refilled: Final[dict[str, JsonValue]] = {"alerting": ["email"], "max_parallel_requests": 11}
    store: Final = SettingsStore("general_settings")
    store.update({"max_parallel_requests": 3, "alerting": ["slack"]})

    store.clear()
    store.update(refilled)

    assert dict(store) == refilled
    assert tuple(store) == tuple(refilled)
    assert len(store) == len(refilled)


@pytest.mark.timeout(10)
@pytest.mark.parametrize("clear", (False, True))
def test_settings_store_survives_a_patch_dict_round_trip_when_the_config_file_owns_a_key(clear: bool) -> None:
    store: Final = SettingsStore("general_settings")
    store.load_yaml({"master_key": "os.environ/MASTER_KEY"})
    store.apply_db_row("general_settings", {"max_parallel_requests": 3})
    store.apply_runtime_values({"master_key": "sk-resolved", "max_parallel_requests": 3})
    before: Final = dict(store)

    with patch.dict(store, {"allow_requests_on_db_unavailable": True}, clear=clear):
        assert store["allow_requests_on_db_unavailable"] is True
        assert store["master_key"] == "sk-resolved"
        assert ("max_parallel_requests" in store) is not clear

    assert dict(store) == before


def test_settings_store_reports_the_config_owned_keys_a_write_would_change() -> None:
    store: Final = SettingsStore("general_settings")
    store.load_yaml({"max_parallel_requests": 3, "ui_access_mode": "admin_only"})

    rejected: Final = store.rejected_writes(
        {"max_parallel_requests": 11, "ui_access_mode": "admin_only", "global_max_parallel_requests": 5}
    )

    assert rejected == ("max_parallel_requests",)


def test_settings_store_resolved_view_is_read_only() -> None:
    store: Final = SettingsStore("general_settings")
    store.load_yaml({"configured": "value"})
    resolved: Final = store.resolved()

    with pytest.raises(TypeError):
        resolved["configured"] = "changed"

    assert store["configured"] == "value"


def test_settings_store_omits_a_null_database_overlay_value() -> None:
    store: Final = SettingsStore("router_settings")
    store.apply_db_row("router_settings", {"fallbacks": None})

    assert "fallbacks" not in store
    assert dict(store) == {}
    assert store.source("fallbacks") == "unset"


def test_settings_store_keeps_an_empty_database_list_without_a_config_value() -> None:
    store: Final = SettingsStore("router_settings")
    store.apply_db_row("router_settings", {"fallbacks": []})

    assert store["fallbacks"] == []
    assert store.source("fallbacks") == "db"


@pytest.mark.asyncio
async def test_load_config_returns_and_binds_the_general_settings_store(tmp_path, monkeypatch) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.proxy_server import ProxyConfig

    config_path = tmp_path / "config.yaml"
    config_path.write_text("model_list: []\ngeneral_settings:\n  max_file_size_mb: 5\n")
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "store_model_in_db", False)
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)

    proxy_config: Final = ProxyConfig()
    _router, _models, returned_store = await proxy_config.load_config(router=None, config_file_path=str(config_path))

    config_state: Final = proxy_config.get_config_state()

    assert returned_store is proxy_config.settings
    assert proxy_server.general_settings is proxy_config.settings
    assert isinstance(config_state["general_settings"], dict)
    assert config_state["general_settings"]["max_file_size_mb"] == 5


def test_settings_store_leaves_pass_through_endpoints_to_the_database() -> None:
    store: Final = SettingsStore("general_settings")
    store.load_yaml({"pass_through_endpoints": [{"path": "/config"}]})
    store.apply_db_row("general_settings", {"pass_through_endpoints": [{"path": "/db"}]})

    assert store["pass_through_endpoints"] == [{"path": "/db"}]
    assert store.source("pass_through_endpoints") == "db"
    assert store.rejected_writes({"pass_through_endpoints": [{"path": "/ui"}]}) == ()


def test_settings_store_keeps_serving_pass_through_endpoints_while_the_config_file_reloads() -> None:
    store: Final = SettingsStore("general_settings")
    store.load_yaml({"pass_through_endpoints": [{"path": "/config"}], "max_parallel_requests": 1})
    store["pass_through_endpoints"] = [{"path": "/config", "auth": False}]
    store["allowed_ips"] = ["1.2.3.4"]

    store.load_yaml({"pass_through_endpoints": [{"path": "/config"}], "max_parallel_requests": 1})

    assert store["pass_through_endpoints"] == [{"path": "/config", "auth": False}]
    assert "allowed_ips" not in store


def test_settings_store_starts_with_an_unset_source() -> None:
    store: Final = SettingsStore("general_settings")

    assert store.source("unknown") == "unset"


def test_settings_store_still_accepts_a_write_to_a_key_the_config_does_not_own() -> None:
    store: Final = SettingsStore("general_settings")
    store.load_yaml({"allowed_ips": ["1.2.3.4"]})

    store["max_parallel_requests"] = 7

    assert store["max_parallel_requests"] == 7


def test_settings_store_reports_a_config_owned_key_whose_stored_value_differs() -> None:
    store: Final = SettingsStore("general_settings")
    store.load_yaml({"allowed_ips": ["1.2.3.4"]})
    store.apply_db_row("general_settings", {"allowed_ips": ["1.2.3.4", "5.6.7.8"], "max_parallel_requests": 7})

    assert store.shadowed_db_keys() == ("allowed_ips",)
    assert store.shadows_db_value("allowed_ips") is True
    assert store.shadows_db_value("max_parallel_requests") is False
    assert store["max_parallel_requests"] == 7


def test_settings_store_reports_no_shadowing_when_the_stored_value_agrees() -> None:
    store: Final = SettingsStore("general_settings")
    store.load_yaml({"allowed_ips": ["1.2.3.4"]})
    store.apply_db_row("general_settings", {"allowed_ips": ["1.2.3.4"]})

    assert store.shadowed_db_keys() == ()
    assert store.shadows_db_value("allowed_ips") is False


def test_settings_store_says_the_stored_value_is_ignored_when_it_refuses_a_write() -> None:
    store: Final = SettingsStore("general_settings")
    store.load_yaml({"allowed_ips": ["1.2.3.4"]})
    store.apply_db_row("general_settings", {"allowed_ips": ["1.2.3.4", "5.6.7.8"]})

    with pytest.raises(ConfigOwnedKeyError) as refused:
        store["allowed_ips"] = ["9.9.9.9"]

    assert refused.value.shadows_db_value is True
    assert "stored in the database" in str(refused.value)


def test_settings_store_refusal_stays_quiet_about_the_database_when_nothing_is_stored() -> None:
    store: Final = SettingsStore("general_settings")
    store.load_yaml({"allowed_ips": ["1.2.3.4"]})

    with pytest.raises(ConfigOwnedKeyError) as refused:
        store["allowed_ips"] = ["9.9.9.9"]

    assert refused.value.shadows_db_value is False
    assert "stored in the database" not in str(refused.value)
    assert "config file" in str(refused.value)


def test_settings_store_keeps_a_resolved_runtime_value_when_a_db_row_repeats_it() -> None:
    store: Final = SettingsStore("general_settings")
    store.apply_db_row("general_settings", {"litellm_key_header_name": "os.environ/HDR"})
    store.apply_runtime_values({"litellm_key_header_name": "X-Resolved-Header"})

    store.apply_db_row("general_settings", {"litellm_key_header_name": "os.environ/HDR"})

    assert store["litellm_key_header_name"] == "X-Resolved-Header"


def test_settings_store_drops_a_resolved_runtime_value_when_a_db_row_changes_it() -> None:
    store: Final = SettingsStore("general_settings")
    store.apply_db_row("general_settings", {"litellm_key_header_name": "os.environ/HDR"})
    store.apply_runtime_values({"litellm_key_header_name": "X-Resolved-Header"})

    store.apply_db_row("general_settings", {"litellm_key_header_name": "os.environ/OTHER"})

    assert store["litellm_key_header_name"] == "os.environ/OTHER"


def test_settings_store_accepts_the_writes_it_does_not_report_as_rejected() -> None:
    store: Final = SettingsStore("general_settings")
    store.load_yaml({"litellm_key_header_name": "os.environ/HDR"})
    store.apply_runtime_values({"litellm_key_header_name": "X-Resolved-Header"})
    incoming: Final[dict[str, JsonValue]] = {"litellm_key_header_name": "X-Resolved-Header"}

    assert store.rejected_writes(incoming) == ()
    store["litellm_key_header_name"] = "X-Resolved-Header"
    assert store["litellm_key_header_name"] == "X-Resolved-Header"


def test_settings_store_reports_a_rejected_write_the_store_itself_refuses() -> None:
    store: Final = SettingsStore("general_settings")
    store.load_yaml({"litellm_key_header_name": "os.environ/HDR"})
    store.apply_runtime_values({"litellm_key_header_name": "X-Resolved-Header"})

    assert store.rejected_writes({"litellm_key_header_name": "X-Other-Header"}) == ("litellm_key_header_name",)
    with pytest.raises(ConfigOwnedKeyError):
        store["litellm_key_header_name"] = "X-Other-Header"


def test_settings_store_reports_no_shadowing_when_the_database_repeats_the_config_template() -> None:
    store: Final = SettingsStore("general_settings")
    store.load_yaml({"litellm_key_header_name": "os.environ/HDR"})
    store.apply_db_row("general_settings", {"litellm_key_header_name": "os.environ/HDR"})
    store.apply_runtime_values({"litellm_key_header_name": "X-Resolved-Header"})

    assert store.shadowed_db_keys() == ()
    assert store.shadows_db_value("litellm_key_header_name") is False


def test_settings_store_still_reports_shadowing_when_the_database_holds_another_template() -> None:
    store: Final = SettingsStore("general_settings")
    store.load_yaml({"litellm_key_header_name": "os.environ/HDR"})
    store.apply_db_row("general_settings", {"litellm_key_header_name": "os.environ/OTHER"})
    store.apply_runtime_values({"litellm_key_header_name": "X-Resolved-Header"})

    assert store.shadowed_db_keys() == ("litellm_key_header_name",)


def test_settings_store_truthiness_stops_at_the_first_key() -> None:
    store: Final = SettingsStore("general_settings")
    store.load_yaml({f"key_{index}": index for index in range(25)})
    resolutions: Final[list[str]] = []
    original: Final = SettingsStore._resolution_for

    def counted(self: SettingsStore, key: str):
        resolutions.append(key)
        return original(self, key)

    with patch.object(SettingsStore, "_resolution_for", counted):  # test-quality-ok: counting resolutions is the only way to observe that truthiness short-circuits
        assert bool(store) is True
        truthiness_resolutions: Final = len(resolutions)
        resolutions.clear()
        assert len(store) == 25

    assert len(resolutions) == 25
    assert truthiness_resolutions <= 1


def test_settings_store_truthiness_matches_emptiness() -> None:
    store: Final = SettingsStore("general_settings")

    assert bool(store) is False
    store["max_parallel_requests"] = 3
    assert bool(store) is True
    del store["max_parallel_requests"]
    assert bool(store) is False


def test_settings_store_ignores_stored_keys_outside_its_managed_db_keys_and_still_applies_them_from_yaml() -> None:
    store: Final = SettingsStore("general_settings", managed_db_keys=frozenset({"max_parallel_requests"}))
    stored_row: Final[dict[str, JsonValue]] = {"enforce_user_param": True, "max_parallel_requests": 5}

    store.apply_db_row("general_settings", stored_row)

    assert dict(store) == {"max_parallel_requests": 5}
    assert store.source("enforce_user_param") == "unset"
    assert store.unmanaged_db_keys() == ("enforce_user_param",)

    store.load_yaml({"enforce_user_param": True})
    store.apply_db_row("general_settings", stored_row)

    assert dict(store) == {"enforce_user_param": True, "max_parallel_requests": 5}
    assert store.source("enforce_user_param") == "config"
    assert store.unmanaged_db_keys() == ("enforce_user_param",)


def test_settings_store_managed_db_keys_leave_other_rows_and_unrestricted_stores_whole() -> None:
    restricted: Final = SettingsStore("general_settings", managed_db_keys=frozenset())
    unrestricted: Final = SettingsStore("general_settings")

    restricted.apply_db_row("ui_settings", {"disable_custom_api_keys": True})
    unrestricted.apply_db_row("general_settings", {"enforce_user_param": True})

    assert dict(restricted) == {"disable_custom_api_keys": True}
    assert restricted.unmanaged_db_keys() == ()
    assert dict(unrestricted) == {"enforce_user_param": True}
    assert unrestricted.unmanaged_db_keys() == ()


def test_yaml_best_effort_owns_drop_params_over_the_database() -> None:
    store: Final = SettingsStore("litellm_settings")
    store.load_yaml({"best_effort": False})
    store.apply_db_row("litellm_settings", {"drop_params": True})

    assert store["drop_params"] is False
    assert store.owned_by_config("drop_params")
