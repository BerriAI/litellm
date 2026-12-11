import uuid
from typing import Final

from pydantic import BaseModel, JsonValue

from tests.integration._support.client import Gateway, eventually
from tests.integration._support.database import read_rows


class _KeyAllocation(BaseModel):
    api_key: str
    key_alias: str | None = None
    tpm_limit: int
    peak_tpm: float
    median_tpm: float
    peak_utilization_pct: float
    rate_limit_429_count: int
    is_underutilized: bool


class _TeamAllocation(BaseModel):
    team_id: str
    team_alias: str | None = None
    tpm_limit: int


class _DeploymentInfo(BaseModel):
    model_id: str
    model_name: str


class _ModelGroupAllocation(BaseModel):
    model_group: str
    deployments: list[_DeploymentInfo]
    provider_tpm_quota: int | None = None
    granted_key_tpm: int
    granted_team_tpm: int
    total_granted_tpm: int
    granted_vs_quota_pct: float | None = None
    peak_tpm: float
    median_tpm: float
    used_vs_quota_pct: float | None = None
    total_429_count: int
    underutilized_key_count: int
    keys: list[_KeyAllocation]
    teams: list[_TeamAllocation]


class _TpmAllocationResponse(BaseModel):
    model_groups: list[_ModelGroupAllocation]


def _fetch_allocation(gateway: Gateway, model_group: str) -> _ModelGroupAllocation | None:
    response: Final = gateway.request("GET", "/tpm-allocation/activity", None)
    assert response.status_code == 200, response.text
    parsed: Final = _TpmAllocationResponse.model_validate_json(response.content)
    return next((group for group in parsed.model_groups if group.model_group == model_group), None)


def test_tpm_allocation_sums_granted_tpm_and_tracks_usage_429s_and_underutilization(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        group: Final = scenario.model()
        scenario.model(name=group)

        team_id: Final = scenario.team(
            team_alias=f"tpm-team-{uuid.uuid4().hex[:6]}",
            metadata={"model_tpm_limit": {group: 500}},
        )
        active_alias: Final = f"active-key-{uuid.uuid4().hex[:6]}"
        idle_alias: Final = f"idle-key-{uuid.uuid4().hex[:6]}"
        active_key: Final = scenario.key(
            key_alias=active_alias,
            models=[group],
            metadata={"model_tpm_limit": {group: 45}},
        )
        scenario.key(
            key_alias=idle_alias,
            models=[group],
            metadata={"model_tpm_limit": {group: 1000}},
        )

        hit_429 = False
        for _ in range(5):
            chat_response = gateway.request(
                "POST",
                "/v1/chat/completions",
                {"model": group, "messages": [{"role": "user", "content": "tpm allocation check"}]},
                key=active_key,
            )
            if chat_response.status_code == 429:
                hit_429 = True
                break
            assert chat_response.status_code == 200, chat_response.text
        assert hit_429, "Expected active key to hit model_per_key TPM 429 limit"

        eventually(
            lambda: read_rows(
                'SELECT status FROM "LiteLLM_SpendLogs" WHERE model_group = %s OR model = %s',
                (group, group),
            ),
            lambda rows: any(r["status"] == "failure" for r in rows) and any(r["status"] != "failure" for r in rows),
            seconds=70,
        )

        entry: Final = _fetch_allocation(gateway, group)
        assert entry is not None, f"Model group {group} missing from /tpm-allocation/activity"
        assert len(entry.deployments) == 2, entry.deployments
        assert entry.granted_key_tpm == 1045, entry
        assert entry.granted_team_tpm == 500, entry
        assert entry.total_granted_tpm == 1545, entry
        assert entry.peak_tpm > 0, entry
        assert entry.median_tpm > 0, entry
        assert entry.total_429_count >= 1, entry
        assert entry.underutilized_key_count == 1, entry

        by_alias: Final = {k.key_alias: k for k in entry.keys}
        assert active_alias in by_alias, by_alias
        assert idle_alias in by_alias, by_alias

        active_row: Final = by_alias[active_alias]
        assert active_row.tpm_limit == 45, active_row
        assert active_row.peak_tpm > 0, active_row
        assert active_row.median_tpm > 0, active_row
        assert active_row.rate_limit_429_count >= 1, active_row
        assert active_row.is_underutilized is False, active_row

        idle_row: Final = by_alias[idle_alias]
        assert idle_row.tpm_limit == 1000, idle_row
        assert idle_row.peak_tpm == 0, idle_row
        assert idle_row.peak_utilization_pct == 0.0, idle_row
        assert idle_row.is_underutilized is True, idle_row

        assert any(t.team_id == team_id and t.tpm_limit == 500 for t in entry.teams), entry.teams


def test_provider_tpm_quota_persists_and_computes_granted_and_used_ratios(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        group: Final = scenario.model()
        scenario.key(
            key_alias=f"quota-key-{uuid.uuid4().hex[:6]}",
            models=[group],
            metadata={"model_tpm_limit": {group: 600}},
        )

        set_response: Final = gateway.request(
            "PUT",
            "/tpm-allocation/provider-quota",
            {"model_group": group, "provider_tpm_quota": 500},
        )
        assert set_response.status_code == 200, set_response.text
        scenario.cleanups.callback(
            gateway.request,
            "PUT",
            "/tpm-allocation/provider-quota",
            {"model_group": group, "provider_tpm_quota": None},
        )

        entry: Final = _fetch_allocation(gateway, group)
        assert entry is not None, f"Model group {group} missing after setting provider quota"
        assert entry.provider_tpm_quota == 500, entry
        assert entry.granted_vs_quota_pct == 120.0, entry

        clear_response: Final = gateway.request(
            "PUT",
            "/tpm-allocation/provider-quota",
            {"model_group": group, "provider_tpm_quota": None},
        )
        assert clear_response.status_code == 200, clear_response.text
        cleared: Final = _fetch_allocation(gateway, group)
        assert cleared is not None
        assert cleared.provider_tpm_quota is None, cleared
        assert cleared.granted_vs_quota_pct is None, cleared


def test_tpm_allocation_endpoints_enforce_admin_authorization_and_validation(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        non_admin_key: Final = scenario.key(key_alias=f"non-admin-{uuid.uuid4().hex[:6]}")
        get_resp: Final = gateway.request("GET", "/tpm-allocation/activity", None, key=non_admin_key)
        assert get_resp.status_code in (401, 403), get_resp.text

        put_resp: Final = gateway.request(
            "PUT",
            "/tpm-allocation/provider-quota",
            {"model_group": "any-model", "provider_tpm_quota": 1000},
            key=non_admin_key,
        )
        assert put_resp.status_code in (401, 403), put_resp.text

        invalid_body: Final[dict[str, JsonValue]] = {"model_group": "any-model", "provider_tpm_quota": -5}
        invalid_resp: Final = gateway.request("PUT", "/tpm-allocation/provider-quota", invalid_body)
        assert invalid_resp.status_code == 422, invalid_resp.text
