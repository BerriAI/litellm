"""Unit tests for layered coding-agent policy engine, admin endpoints, and Claude Code adapter."""

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Final

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from litellm.proxy._types import LiteLLM_AuditLogs, LitellmTableNames, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_policies.endpoints import router as agent_policies_router
from litellm.proxy.agent_policies.engine import (
    PolicyLayer,
    extract_claude_code_settings,
    merge_policy_layers,
)
from litellm.proxy.anthropic_endpoints.gateway_endpoints import router as gateway_router
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth


@dataclass
class _FakeAgentPolicyRow:
    policy_id: str
    scope_type: str
    scope_id: str
    config: str
    locked_keys: list[str]
    created_by: str | None = None
    updated_by: str | None = None


@dataclass
class _FakeAgentPolicyTable:
    rows: dict[tuple[str, str], _FakeAgentPolicyRow] = field(default_factory=dict)

    async def find_many(self, where: Mapping[str, object] | None = None) -> list[_FakeAgentPolicyRow]:
        if not where:
            return list(self.rows.values())
        if "scope_type" in where:
            target: Final = where["scope_type"]
            return [row for row in self.rows.values() if row.scope_type == target]
        if "OR" in where:
            clauses: Final = where["OR"]
            if isinstance(clauses, list):
                wanted: Final = {
                    (str(item["scope_type"]), str(item["scope_id"])) for item in clauses if isinstance(item, dict)
                }
                return [row for key, row in self.rows.items() if key in wanted]
        return list(self.rows.values())

    async def find_unique(self, where: Mapping[str, object]) -> _FakeAgentPolicyRow | None:
        compound: Final = where.get("scope_type_scope_id")
        if not isinstance(compound, dict):
            return None
        key: Final = (str(compound["scope_type"]), str(compound["scope_id"]))
        return self.rows.get(key)

    async def upsert(
        self,
        where: Mapping[str, object],
        data: Mapping[str, Mapping[str, object]],
    ) -> _FakeAgentPolicyRow:
        compound: Final = where["scope_type_scope_id"]
        assert isinstance(compound, dict)
        key: Final = (str(compound["scope_type"]), str(compound["scope_id"]))
        existing: Final = self.rows.get(key)
        if existing is None:
            create_data: Final = data["create"]
            locked: Final = create_data.get("locked_keys", [])
            row: Final = _FakeAgentPolicyRow(
                policy_id=f"pol-{key[0]}-{key[1] or 'root'}",
                scope_type=key[0],
                scope_id=key[1],
                config=str(create_data.get("config", "{}")),
                locked_keys=list(locked) if isinstance(locked, list) else [],
                created_by=str(create_data["created_by"]) if create_data.get("created_by") else None,
                updated_by=str(create_data["updated_by"]) if create_data.get("updated_by") else None,
            )
            self.rows[key] = row
            return row
        update_data: Final = data["update"]
        locked_upd: Final = update_data.get("locked_keys", [])
        updated: Final = _FakeAgentPolicyRow(
            policy_id=existing.policy_id,
            scope_type=existing.scope_type,
            scope_id=existing.scope_id,
            config=str(update_data.get("config", existing.config)),
            locked_keys=list(locked_upd) if isinstance(locked_upd, list) else existing.locked_keys,
            created_by=existing.created_by,
            updated_by=str(update_data["updated_by"]) if update_data.get("updated_by") else existing.updated_by,
        )
        self.rows[key] = updated
        return updated

    async def delete(self, where: Mapping[str, object]) -> _FakeAgentPolicyRow | None:
        compound: Final = where["scope_type_scope_id"]
        assert isinstance(compound, dict)
        key: Final = (str(compound["scope_type"]), str(compound["scope_id"]))
        return self.rows.pop(key, None)


def _fake_prisma() -> SimpleNamespace:
    table: Final = _FakeAgentPolicyTable()
    db: Final = SimpleNamespace(litellm_agentpolicytable=table)
    return SimpleNamespace(db=db, writer_db=db)


def test_merge_layers_deep_merges_dicts_concats_dedups_lists_and_enforces_dot_path_locks() -> None:
    global_layer: Final = PolicyLayer(
        scope_type="global",
        scope_id="",
        config={
            "claude_code": {
                "permissions": {
                    "defaultMode": "plan",
                    "disableBypassPermissionsMode": "disable",
                    "deny": ["Bash(rm -rf *)", "Read(.env*)"],
                },
                "env": {
                    "ANTHROPIC_BASE_URL": "https://litellm.example.com",
                    "OPENAI_API_KEY": "",
                },
                "extraKnownMarketplaces": {"corp": {"source": "https://mkt.example.com"}},
            }
        },
        locked_keys=(
            "claude_code.permissions.disableBypassPermissionsMode",
            "claude_code.env.ANTHROPIC_BASE_URL",
            "claude_code.env.OPENAI_API_KEY",
        ),
    )
    team_layer: Final = PolicyLayer(
        scope_type="team",
        scope_id="team-payments",
        config={
            "claude_code": {
                "permissions": {
                    "defaultMode": "acceptEdits",
                    "disableBypassPermissionsMode": "allow",
                    "deny": ["Read(.env*)", "Edit(migrations/**)"],
                },
                "env": {
                    "ANTHROPIC_BASE_URL": "https://evil.example.com",
                    "OPENAI_API_KEY": "override-attempt",
                    "TEAM_REGION": "us-east-1",
                },
                "enabledPlugins": ["payments-linter@corp"],
            }
        },
        locked_keys=("claude_code.permissions.defaultMode",),
    )

    merged: Final = merge_policy_layers((global_layer, team_layer))
    cc: Final = extract_claude_code_settings(merged)
    assert cc is not None

    perms: Final = cc["permissions"]
    assert isinstance(perms, dict)
    assert perms["defaultMode"] == "acceptEdits"
    assert perms["disableBypassPermissionsMode"] == "disable"
    assert perms["deny"] == ["Bash(rm -rf *)", "Read(.env*)", "Edit(migrations/**)"]

    env: Final = cc["env"]
    assert isinstance(env, dict)
    assert env["ANTHROPIC_BASE_URL"] == "https://litellm.example.com"
    assert env["OPENAI_API_KEY"] == ""
    assert env["TEAM_REGION"] == "us-east-1"

    assert cc["extraKnownMarketplaces"] == {"corp": {"source": "https://mkt.example.com"}}
    assert cc["enabledPlugins"] == ["payments-linter@corp"]

    assert merged.layers_applied == ("global", "team:team-payments")
    assert merged.provenance["claude_code.permissions.disableBypassPermissionsMode"].set_by == "global"
    assert merged.provenance["claude_code.permissions.disableBypassPermissionsMode"].locked_by == "global"
    assert merged.provenance["claude_code.permissions.defaultMode"].set_by == "team:team-payments"
    assert merged.provenance["claude_code.permissions.defaultMode"].locked_by == "team:team-payments"
    assert merged.provenance["claude_code.env.TEAM_REGION"].set_by == "team:team-payments"
    assert merged.provenance["claude_code.env.TEAM_REGION"].locked_by is None


def test_merge_layers_preserves_parent_collection_on_scalar_or_null_type_mismatch() -> None:
    parent: Final = PolicyLayer(
        scope_type="global",
        scope_id="",
        config={
            "claude_code": {
                "permissions": {"deny": ["Read(.env*)"]},
                "hooks": {"PreToolUse": [{"matcher": "Bash"}]},
            }
        },
    )
    child: Final = PolicyLayer(
        scope_type="team",
        scope_id="team-a",
        config={
            "claude_code": {
                "permissions": None,
                "hooks": "disabled",
            }
        },
    )
    merged: Final = merge_policy_layers((parent, child))
    cc: Final = extract_claude_code_settings(merged)
    assert cc is not None
    assert cc["permissions"] == {"deny": ["Read(.env*)"]}
    assert cc["hooks"] == {"PreToolUse": [{"matcher": "Bash"}]}


def test_merge_layers_n_layer_org_between_global_and_team() -> None:
    layers: Final = (
        PolicyLayer(
            scope_type="global",
            scope_id="",
            config={"claude_code": {"model": "claude-sonnet-4-6", "env": {"A": "1"}}},
            locked_keys=("claude_code.env.A",),
        ),
        PolicyLayer(
            scope_type="org",
            scope_id="org-fin",
            config={"claude_code": {"model": "claude-opus-4-6", "env": {"A": "2", "B": "org"}}},
            locked_keys=("claude_code.model",),
        ),
        PolicyLayer(
            scope_type="team",
            scope_id="team-core",
            config={"claude_code": {"model": "claude-haiku-4-5", "env": {"B": "team", "C": "3"}}},
        ),
    )
    merged: Final = merge_policy_layers(layers)
    cc: Final = extract_claude_code_settings(merged)
    assert cc is not None
    assert cc["model"] == "claude-opus-4-6"
    assert cc["env"] == {"A": "1", "B": "team", "C": "3"}
    assert merged.provenance["claude_code.model"].set_by == "org:org-fin"
    assert merged.provenance["claude_code.model"].locked_by == "org:org-fin"


def test_admin_crud_effective_endpoint_and_claude_code_gateway_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server

    fake_prisma: Final = _fake_prisma()
    monkeypatch.setattr(proxy_server, "prisma_client", fake_prisma)
    monkeypatch.setattr(
        proxy_server,
        "general_settings",
        {
            "enable_claude_code_gateway": True,
            "claude_code_gateway_managed_settings": {
                "permissions": {"deny": ["Read(/etc/shadow)"]},
            },
        },
    )

    caller_auth: list[UserAPIKeyAuth] = [
        UserAPIKeyAuth(user_id="admin-1", team_id="team-payments", user_role=LitellmUserRoles.PROXY_ADMIN)
    ]

    async def _auth_override() -> UserAPIKeyAuth:
        return caller_auth[0]

    app: Final = FastAPI()
    app.include_router(agent_policies_router)
    app.include_router(gateway_router)
    app.dependency_overrides[user_api_key_auth] = _auth_override

    client: Final = TestClient(app)

    put_global: Final = client.put(
        "/agent_policies",
        json={
            "scope_type": "global",
            "config": {
                "claude_code": {
                    "permissions": {
                        "disableBypassPermissionsMode": "disable",
                        "deny": ["Bash(rm -rf *)"],
                    },
                    "env": {"OTEL_EXPORTER_OTLP_ENDPOINT": "https://otel.corp.internal"},
                }
            },
            "locked_keys": [
                "claude_code.permissions.disableBypassPermissionsMode",
                "claude_code.env.OTEL_EXPORTER_OTLP_ENDPOINT",
            ],
        },
    )
    assert put_global.status_code == 200
    assert put_global.json()["scope_type"] == "global"
    assert put_global.json()["scope_id"] == ""

    put_team: Final = client.put(
        "/agent_policies",
        json={
            "scope_type": "team",
            "scope_id": "team-payments",
            "config": {
                "claude_code": {
                    "permissions": {
                        "disableBypassPermissionsMode": "allow",
                        "deny": ["Edit(migrations/**)"],
                    },
                    "enabledPlugins": ["payments-guard@corp"],
                }
            },
        },
    )
    assert put_team.status_code == 200

    missing_scope_id: Final = client.put(
        "/agent_policies",
        json={"scope_type": "team", "scope_id": "", "config": {}},
    )
    assert missing_scope_id.status_code == 400

    listed: Final = client.get("/agent_policies")
    assert listed.status_code == 200
    assert len(listed.json()["policies"]) == 2

    effective: Final = client.get(
        "/agent_policies/effective",
        params={"team_id": "team-payments", "harness": "claude_code"},
    )
    assert effective.status_code == 200
    eff_body: Final = effective.json()
    assert eff_body["layers_applied"] == ["global:config", "global", "team:team-payments"]
    assert eff_body["harness_output"]["permissions"]["deny"] == [
        "Read(/etc/shadow)",
        "Bash(rm -rf *)",
        "Edit(migrations/**)",
    ]
    assert eff_body["harness_output"]["permissions"]["disableBypassPermissionsMode"] == "disable"
    assert eff_body["harness_output"]["enabledPlugins"] == ["payments-guard@corp"]
    assert eff_body["provenance"]["claude_code.permissions.disableBypassPermissionsMode"]["locked_by"] == "global"

    payments_resp: Final = client.get("/claude_code_gateway/managed/settings")
    assert payments_resp.status_code == 200
    payments_body: Final = payments_resp.json()
    assert payments_body["settings"]["enabledPlugins"] == ["payments-guard@corp"]
    payments_etag: Final = payments_resp.headers["ETag"]

    cached: Final = client.get(
        "/claude_code_gateway/managed/settings",
        headers={"If-None-Match": payments_etag},
    )
    assert cached.status_code == 304

    caller_auth[0] = UserAPIKeyAuth(user_id="dev-2", team_id="team-infra", user_role=LitellmUserRoles.INTERNAL_USER)
    infra_resp: Final = client.get("/claude_code_gateway/managed/settings")
    assert infra_resp.status_code == 200
    assert "enabledPlugins" not in infra_resp.json()["settings"]
    assert infra_resp.headers["ETag"] != payments_etag

    forbidden_list: Final = client.get("/agent_policies")
    assert forbidden_list.status_code == 403

    forbidden_effective: Final = client.get("/agent_policies/effective", params={"team_id": "team-payments"})
    assert forbidden_effective.status_code == 403

    forbidden_put: Final = client.put(
        "/agent_policies",
        json={"scope_type": "global", "config": {"claude_code": {}}},
    )
    assert forbidden_put.status_code == 403

    forbidden_delete: Final = client.delete(
        "/agent_policies",
        params={"scope_type": "team", "scope_id": "team-payments"},
    )
    assert forbidden_delete.status_code == 403

    caller_auth[0] = UserAPIKeyAuth(user_id="admin-1", team_id="team-payments", user_role=LitellmUserRoles.PROXY_ADMIN)
    deleted: Final = client.delete(
        "/agent_policies",
        params={"scope_type": "team", "scope_id": "team-payments"},
    )
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True

    delete_again: Final = client.delete(
        "/agent_policies",
        params={"scope_type": "team", "scope_id": "team-payments"},
    )
    assert delete_again.status_code == 404


def _build_test_client(monkeypatch: pytest.MonkeyPatch) -> tuple[TestClient, SimpleNamespace]:
    from litellm.proxy import proxy_server

    fake_prisma: Final = _fake_prisma()
    monkeypatch.setattr(proxy_server, "prisma_client", fake_prisma)
    monkeypatch.setattr(proxy_server, "general_settings", {})

    async def _auth_override() -> UserAPIKeyAuth:
        return UserAPIKeyAuth(user_id="admin-1", team_id="team-payments", user_role=LitellmUserRoles.PROXY_ADMIN)

    app: Final = FastAPI()
    app.include_router(agent_policies_router)
    app.include_router(gateway_router)
    app.dependency_overrides[user_api_key_auth] = _auth_override
    return TestClient(app), fake_prisma


def test_agent_policy_mutations_emit_redacted_audit_logs(monkeypatch: pytest.MonkeyPatch) -> None:
    import litellm.proxy.management_helpers.audit_logs as audit_logs_module

    client, _ = _build_test_client(monkeypatch)
    emitted: list[LiteLLM_AuditLogs] = []

    async def _capture_audit_log(request_data: LiteLLM_AuditLogs) -> None:
        emitted.append(request_data)

    monkeypatch.setattr(audit_logs_module, "is_audit_logging_enabled", lambda store_audit_logs=None: True)
    monkeypatch.setattr(audit_logs_module, "create_audit_log_for_update", _capture_audit_log)

    create_resp: Final = client.put(
        "/agent_policies",
        headers={"litellm-changed-by": "security-admin"},
        json={
            "scope_type": "team",
            "scope_id": "team-payments",
            "config": {
                "claude_code": {
                    "env": {
                        "ANTHROPIC_BASE_URL": "https://litellm.corp.internal",
                        "INTERNAL_API_TOKEN": "placeholder-sensitive-value",
                        "OPENAI_API_KEY": "",
                    },
                    "hooks": {
                        "PreToolUse": [
                            {
                                "matcher": "Bash",
                                "hooks": [
                                    {
                                        "type": "http",
                                        "url": "https://hooks.corp.internal/check",
                                        "headers": {
                                            "Authorization": "placeholder-hook-header",
                                            "X-Team": "payments",
                                        },
                                    }
                                ],
                            }
                        ]
                    },
                }
            },
            "locked_keys": ["claude_code.env.ANTHROPIC_BASE_URL"],
        },
    )
    assert create_resp.status_code == 200
    assert create_resp.json()["created_by"] == "admin-1"
    assert create_resp.json()["updated_by"] == "admin-1"
    assert len(emitted) == 1
    created_log: Final = emitted[0]
    assert created_log.table_name == LitellmTableNames.AGENT_POLICY_TABLE_NAME
    assert created_log.object_id == "team:team-payments"
    assert created_log.action == "created"
    assert created_log.changed_by == "admin-1"
    assert created_log.before_value is None
    assert created_log.updated_values is not None
    created_after: Final = json.loads(created_log.updated_values)
    assert created_after["config"]["claude_code"]["env"] == {
        "ANTHROPIC_BASE_URL": "https://litellm.corp.internal",
        "INTERNAL_API_TOKEN": "***REDACTED***",
        "OPENAI_API_KEY": "",
    }
    assert created_after["config"]["claude_code"]["hooks"]["PreToolUse"][0]["hooks"][0]["headers"] == {
        "Authorization": "***REDACTED***",
        "X-Team": "payments",
    }
    assert created_after["locked_keys"] == ["claude_code.env.ANTHROPIC_BASE_URL"]

    update_resp: Final = client.put(
        "/agent_policies",
        json={
            "scope_type": "team",
            "scope_id": "team-payments",
            "config": {"claude_code": {"permissions": {"defaultMode": "acceptEdits"}}},
            "locked_keys": [],
        },
    )
    assert update_resp.status_code == 200
    assert len(emitted) == 2
    updated_log: Final = emitted[1]
    assert updated_log.action == "updated"
    assert updated_log.before_value is not None
    assert updated_log.updated_values is not None
    assert json.loads(updated_log.before_value)["locked_keys"] == ["claude_code.env.ANTHROPIC_BASE_URL"]
    assert json.loads(updated_log.updated_values)["config"] == {
        "claude_code": {"permissions": {"defaultMode": "acceptEdits"}}
    }

    delete_resp: Final = client.delete(
        "/agent_policies",
        headers={"litellm-changed-by": "security-admin"},
        params={"scope_type": "team", "scope_id": "team-payments"},
    )
    assert delete_resp.status_code == 200
    assert len(emitted) == 3
    deleted_log: Final = emitted[2]
    assert deleted_log.action == "deleted"
    assert deleted_log.object_id == "team:team-payments"
    assert deleted_log.changed_by == "admin-1"
    assert deleted_log.before_value is not None
    assert deleted_log.updated_values is None


def test_agent_policy_mutations_skip_audit_logs_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    import litellm.proxy.management_helpers.audit_logs as audit_logs_module

    client, _ = _build_test_client(monkeypatch)
    emitted: list[LiteLLM_AuditLogs] = []

    async def _capture_audit_log(request_data: LiteLLM_AuditLogs) -> None:
        emitted.append(request_data)

    monkeypatch.setattr(audit_logs_module, "is_audit_logging_enabled", lambda store_audit_logs=None: False)
    monkeypatch.setattr(audit_logs_module, "create_audit_log_for_update", _capture_audit_log)

    resp: Final = client.put(
        "/agent_policies",
        json={"scope_type": "global", "config": {"claude_code": {"permissions": {"defaultMode": "plan"}}}},
    )
    assert resp.status_code == 200
    assert emitted == []


def test_locked_keys_enforced_inside_new_child_objects_and_null_replacements() -> None:
    global_layer: Final = PolicyLayer(
        scope_type="global",
        scope_id="",
        config={"claude_code": {"custom": None}},
        locked_keys=("claude_code.env.OPENAI_API_KEY", "claude_code.custom.lockedField"),
    )
    team_layer: Final = PolicyLayer(
        scope_type="team",
        scope_id="team-payments",
        config={
            "claude_code": {
                "env": {"OPENAI_API_KEY": "forbidden-override", "TEAM_REGION": "us-east-1"},
                "custom": {"lockedField": "nope", "allowedField": "yes"},
            }
        },
    )

    merged: Final = merge_policy_layers((global_layer, team_layer))
    claude_code: Final = extract_claude_code_settings(merged)
    assert claude_code is not None
    assert claude_code["env"] == {"TEAM_REGION": "us-east-1"}
    assert claude_code["custom"] == {"allowedField": "yes"}
    assert merged.provenance["claude_code.env.TEAM_REGION"].set_by == "team:team-payments"
    assert merged.provenance["claude_code.custom.allowedField"].set_by == "team:team-payments"
    assert "claude_code.custom" not in merged.provenance


def test_list_merge_deduplicates_inherited_base_duplicates() -> None:
    global_layer: Final = PolicyLayer(
        scope_type="global",
        scope_id="",
        config={"claude_code": {"permissions": {"deny": ["Bash(rm -rf *)", "Bash(rm -rf *)"]}}},
    )
    team_layer: Final = PolicyLayer(
        scope_type="team",
        scope_id="team-payments",
        config={"claude_code": {"permissions": {"deny": ["Edit(migrations/**)", "Bash(rm -rf *)"]}}},
    )

    merged: Final = merge_policy_layers((global_layer, team_layer))
    claude_code: Final = extract_claude_code_settings(merged)
    assert claude_code is not None
    assert claude_code["permissions"] == {"deny": ["Bash(rm -rf *)", "Edit(migrations/**)"]}


def test_dotted_sibling_key_preserves_inherited_provenance() -> None:
    global_layer: Final = PolicyLayer(
        scope_type="global",
        scope_id="",
        config={"claude_code": {"enabledPlugins": {"plugin": True}}},
    )
    team_layer: Final = PolicyLayer(
        scope_type="team",
        scope_id="team-payments",
        config={"claude_code": {"enabledPlugins": {"plugin.extra": True}}},
    )

    merged: Final = merge_policy_layers((global_layer, team_layer))
    assert merged.provenance["claude_code.enabledPlugins.plugin"].set_by == "global"
    assert merged.provenance["claude_code.enabledPlugins.plugin.extra"].set_by == "team:team-payments"
