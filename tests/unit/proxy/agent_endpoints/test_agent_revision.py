import base64
import dataclasses
import hashlib
import hmac
import json
import os
import uuid
from datetime import datetime, timezone
from types import MappingProxyType

import pytest
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

import litellm
from litellm.constants import REDACTED_BY_LITELM_STRING
from litellm.proxy.agent_endpoints import agent_revision as rev
from litellm.proxy.agent_endpoints.agent_revision import (
    FIPS_REVISION_ENVELOPE_PREFIX,
    FORBIDDEN_PROPOSAL_FIELDS,
    MAX_PROPOSAL_CONFIG_BYTES,
    REVISION_ENVELOPE_PREFIX,
    HistoryKeyUnavailable,
    ManagedAgentSnapshot,
    Refused,
    RevisionRow,
    UnreadableRevision,
    build_review_diff,
    canonical_json_bytes,
    check_proposal_size,
    decrypt_snapshot,
    encrypt_snapshot,
    prepare_create,
    prepare_edit,
    prepare_restore,
    present_snapshot,
    validate_revision_row,
)

FIXED_TIME = datetime(2026, 1, 15, 12, 0, 0, tzinfo=timezone.utc)


def _runtime_key() -> str:
    return "unit-test-signing-key-" + uuid.uuid4().hex


def _runtime_sentinel(label: str) -> str:
    return "-".join(["unit", "sentinel", label, uuid.uuid4().hex])


def _snapshot_of_exact_byte_size(target_bytes: int) -> ManagedAgentSnapshot:
    base = ManagedAgentSnapshot(agent_name="size-agent", litellm_params={"pad": ""})
    overhead = len(canonical_json_bytes(base))
    pad_len = target_bytes - overhead
    assert pad_len >= 0, f"target_bytes={target_bytes} smaller than overhead={overhead}"
    snap = ManagedAgentSnapshot(agent_name="size-agent", litellm_params={"pad": "a" * pad_len})
    assert len(canonical_json_bytes(snap)) == target_bytes
    return snap


def _raw_gcm_envelope(payload: bytes, signing_key: str) -> str:
    nonce = os.urandom(12)
    aad = REVISION_ENVELOPE_PREFIX.encode("utf-8")
    ct = AESGCM(hashlib.sha256(signing_key.encode("utf-8")).digest()).encrypt(nonce, payload, aad)
    return REVISION_ENVELOPE_PREFIX + base64.urlsafe_b64encode(nonce + ct).decode("ascii")


def _valid_proposal_row(**overrides: object) -> RevisionRow:
    defaults: dict[str, object] = {
        "resource_type": "agent",
        "resource_id": "agent-1",
        "kind": "proposal_create",
        "status": "proposed",
        "created_by": "member-1",
        "team_id": "team-1",
        "team_generation": 1,
        "made_from": None,
        "version": None,
        "restored_from": None,
        "config": "v1:acr-gcm:stub",
        "decided_by": None,
        "decided_at": None,
        "note": None,
    }
    defaults.update(overrides)
    return RevisionRow(**defaults)  # type: ignore[arg-type]


def test_snapshot_is_deeply_immutable_and_isolated_from_caller_mutations() -> None:
    nested_list = ["item-1", {"inner": "original"}]
    params = {"nested": {"depth": [1, nested_list]}, "zero": 0, "empty": "", "flag": False}
    headers = {"x-custom": "initial"}
    extra = ["x-a", "x-b"]
    snap = ManagedAgentSnapshot(
        agent_name="immutable-agent",
        agent_card_params={"card": {"v": 1}},
        litellm_params=params,
        static_headers=headers,
        extra_headers=tuple(extra),
        kill_switch={"active": False},
        enabled=False,
        execution_mode="supervised",
        tpm_limit=0,
        rpm_limit=10,
        session_tpm_limit=0,
        session_rpm_limit=None,
    )
    params["nested"] = {"mutated": True}
    nested_list.append("mutated")
    headers["x-custom"] = "mutated"
    extra.append("x-c")

    assert snap.litellm_params is not None
    assert snap.litellm_params["zero"] == 0
    assert snap.litellm_params["empty"] == ""
    assert snap.litellm_params["flag"] is False
    assert snap.static_headers == {"x-custom": "initial"}
    assert snap.extra_headers == ("x-a", "x-b")
    assert snap.tpm_limit == 0
    assert snap.session_tpm_limit == 0

    with pytest.raises(dataclasses.FrozenInstanceError):
        snap.agent_name = "other"  # type: ignore[misc]
    with pytest.raises(TypeError):
        snap.litellm_params["zero"] = 99  # type: ignore[index]
    assert snap.static_headers is not None
    with pytest.raises(TypeError):
        snap.static_headers["x-custom"] = "changed"  # type: ignore[index]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"agent_name": ""},
        {"agent_name": "   "},
        {"agent_name": "ok", "execution_mode": "  "},
        {"agent_name": "ok", "enabled": 1},
        {"agent_name": "ok", "tpm_limit": True},
        {"agent_name": "ok", "rpm_limit": False},
        {"agent_name": "ok", "session_tpm_limit": True},
        {"agent_name": "ok", "session_rpm_limit": False},
        {"agent_name": "ok", "litellm_params": {"bad": float("nan")}},
        {"agent_name": "ok", "litellm_params": {"bad": float("inf")}},
        {"agent_name": "ok", "litellm_params": {"bad": float("-inf")}},
        {"agent_name": "ok", "extra_headers": "x-not-a-list"},
        {"agent_name": "ok", "static_headers": {"k": 123}},
    ],
)
def test_snapshot_rejects_invalid_types_and_non_finite_values(kwargs: dict[str, object]) -> None:
    with pytest.raises((TypeError, ValueError)):
        ManagedAgentSnapshot(**kwargs)  # type: ignore[arg-type]


def test_canonical_json_bytes_is_sorted_compact_utf8_and_order_independent() -> None:
    snap_a = ManagedAgentSnapshot(
        agent_name="café-日本語",
        litellm_params={"z": 1, "a": {"d": 4, "b": [0, "", None, True]}},
        static_headers={"x-z": "1", "x-a": "2"},
    )
    snap_b = ManagedAgentSnapshot(
        agent_name="café-日本語",
        litellm_params={"a": {"b": [0, "", None, True], "d": 4}, "z": 1},
        static_headers={"x-a": "2", "x-z": "1"},
    )
    raw_a = canonical_json_bytes(snap_a)
    raw_b = canonical_json_bytes(snap_b)
    assert raw_a == raw_b
    text = raw_a.decode("utf-8")
    assert "café-日本語" in text
    assert ": " not in text and ", " not in text
    parsed = json.loads(text)
    assert list(parsed.keys()) == sorted(parsed.keys())
    assert set(parsed.keys()) == {
        "agent_name",
        "agent_card_params",
        "litellm_params",
        "static_headers",
        "extra_headers",
        "kill_switch",
        "enabled",
        "execution_mode",
        "tpm_limit",
        "rpm_limit",
        "session_tpm_limit",
        "session_rpm_limit",
    }


@pytest.mark.parametrize(
    ("size", "expect_refused"),
    [
        (MAX_PROPOSAL_CONFIG_BYTES - 1, False),
        (MAX_PROPOSAL_CONFIG_BYTES, False),
        (MAX_PROPOSAL_CONFIG_BYTES + 1, True),
    ],
)
def test_proposal_size_guard_exact_boundaries(size: int, expect_refused: bool) -> None:
    snap = _snapshot_of_exact_byte_size(size)
    res_snap = check_proposal_size(snap)
    res_bytes = check_proposal_size(canonical_json_bytes(snap))
    if expect_refused:
        assert isinstance(res_snap, Refused)
        assert res_snap.http_status == 413
        assert res_snap.code == "config_too_large"
        assert res_snap.field == "change"
        assert res_bytes == res_snap
    else:
        assert res_snap is None
        assert res_bytes is None


def test_encrypt_decrypt_round_trip_with_runtime_sentinels_deep_nesting_and_oversized_legacy() -> None:
    key = _runtime_key()
    secret_val = _runtime_sentinel("auth-value")
    deep: dict[str, object] = {"leaf": secret_val, "zero": 0, "empty": ""}
    for level in range(6):
        deep = {f"level_{level}": [deep, None, False]}
    snap = ManagedAgentSnapshot(
        agent_name="deep-agent",
        agent_card_params={"url": "https://example.invalid/a2a", "meta": deep},
        litellm_params={"credential_ref": secret_val, "timeout": 0},
        static_headers={"x-sentinel": secret_val},
        extra_headers=("x-forwarded-for",),
        kill_switch={"enabled": False, "reason": ""},
        enabled=True,
        execution_mode="autonomous",
        tpm_limit=100,
        rpm_limit=0,
        session_tpm_limit=None,
        session_rpm_limit=5,
    )
    env1 = encrypt_snapshot(snap, signing_key=key)
    env2 = encrypt_snapshot(snap, signing_key=key)
    assert env1.startswith(REVISION_ENVELOPE_PREFIX)
    assert env1 != env2
    assert secret_val not in env1
    assert decrypt_snapshot(env1, signing_key=key) == snap
    assert decrypt_snapshot(env2, signing_key=key) == snap

    oversized_legacy = _snapshot_of_exact_byte_size(MAX_PROPOSAL_CONFIG_BYTES + 1024)
    assert check_proposal_size(oversized_legacy) is not None
    legacy_env = encrypt_snapshot(oversized_legacy, signing_key=key)
    assert decrypt_snapshot(legacy_env, signing_key=key) == oversized_legacy


def test_missing_or_blank_key_raises_history_key_unavailable_500(monkeypatch: pytest.MonkeyPatch) -> None:
    snap = ManagedAgentSnapshot(agent_name="key-check")
    monkeypatch.setattr(rev._enc, "get_salt_key", lambda: None)
    with pytest.raises(HistoryKeyUnavailable) as exc_enc:
        encrypt_snapshot(snap)
    assert exc_enc.value.http_status == 500
    assert exc_enc.value.code == "history_key_unavailable"

    with pytest.raises(HistoryKeyUnavailable) as exc_dec:
        decrypt_snapshot("v1:acr-gcm:anything")
    assert exc_dec.value.http_status == 500
    assert exc_dec.value.code == "history_key_unavailable"

    with pytest.raises(HistoryKeyUnavailable):
        encrypt_snapshot(snap, signing_key="   ")


def test_corrupt_or_tampered_envelopes_raise_unreadable_revision_409() -> None:
    key = _runtime_key()
    wrong_key = _runtime_key()
    snap = ManagedAgentSnapshot(agent_name="corrupt-check")
    valid_env = encrypt_snapshot(snap, signing_key=key)
    payload_b64 = valid_env[len(REVISION_ENVELOPE_PREFIX) :]
    raw_bytes = bytearray(base64.urlsafe_b64decode(payload_b64))
    raw_bytes[-1] ^= 0xFF
    flipped_env = REVISION_ENVELOPE_PREFIX + base64.urlsafe_b64encode(bytes(raw_bytes)).decode("ascii")

    bad_envelopes = [
        "",
        "v2:acr-gcm:" + payload_b64,
        REVISION_ENVELOPE_PREFIX + "!!!not-base64!!!",
        REVISION_ENVELOPE_PREFIX + base64.urlsafe_b64encode(b"short").decode("ascii"),
        flipped_env,
        _raw_gcm_envelope(b"\xff\xfe\xfd", key),
        _raw_gcm_envelope(b"not json", key),
        _raw_gcm_envelope(b'["array", "not", "object"]', key),
        _raw_gcm_envelope(b'{"agent_name":"a","spend":42}', key),
        _raw_gcm_envelope(b'{"agent_name":"a","litellm_params":{"x":NaN}}', key),
    ]
    for bad in bad_envelopes:
        with pytest.raises(UnreadableRevision) as exc:
            decrypt_snapshot(bad, signing_key=key)
        assert exc.value.http_status == 409
        assert exc.value.code == "unreadable_version"

    with pytest.raises(UnreadableRevision) as exc_wrong:
        decrypt_snapshot(valid_env, signing_key=wrong_key)
    assert exc_wrong.value.http_status == 409
    assert exc_wrong.value.code == "unreadable_version"


def test_fips_mode_encrypt_decrypt_cross_mode_and_key_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    key = _runtime_key()
    wrong_key = _runtime_key()
    snap = ManagedAgentSnapshot(agent_name="fips-agent", litellm_params={"k": "v"})

    monkeypatch.setattr(
        rev._enc,
        "_kbkdf_hmac_sha256",
        lambda k, label, ctx: hmac.digest(k, label + ctx, "sha256"),
    )
    monkeypatch.setattr(
        rev._enc,
        "_fips_seal_aes_gcm",
        lambda k, pt: (n := os.urandom(12)) + AESGCM(k).encrypt(n, pt, None),
    )

    monkeypatch.setattr(rev, "fips_mode_active", lambda: True)
    fips_env = encrypt_snapshot(snap, signing_key=key)
    assert fips_env.startswith(FIPS_REVISION_ENVELOPE_PREFIX)
    assert decrypt_snapshot(fips_env, signing_key=key) == snap

    with pytest.raises(UnreadableRevision) as wrong_exc:
        decrypt_snapshot(fips_env, signing_key=wrong_key)
    assert wrong_exc.value.http_status == 409

    with pytest.raises(HistoryKeyUnavailable) as weak_enc:
        encrypt_snapshot(snap, signing_key="short")
    assert weak_enc.value.http_status == 500

    with pytest.raises(HistoryKeyUnavailable) as weak_dec:
        decrypt_snapshot(fips_env, signing_key="short")
    assert weak_dec.value.http_status == 500

    monkeypatch.setattr(rev, "fips_mode_active", lambda: False)
    assert decrypt_snapshot(fips_env, signing_key=key) == snap
    std_env = encrypt_snapshot(snap, signing_key=key)
    assert std_env.startswith(REVISION_ENVELOPE_PREFIX)

    monkeypatch.setattr(rev, "fips_mode_active", lambda: True)
    assert decrypt_snapshot(std_env, signing_key=key) == snap

    binary_key = os.fsdecode(os.urandom(16) + b"\x80\xff" + os.urandom(16))
    bin_env = encrypt_snapshot(snap, signing_key=binary_key)
    assert decrypt_snapshot(bin_env, signing_key=binary_key) == snap

    monkeypatch.setattr(rev._enc, "_fips_seal_aes_gcm", lambda *args: None)
    with pytest.raises(HistoryKeyUnavailable):
        encrypt_snapshot(snap, signing_key=key)


def test_freeze_preserves_nested_array_order_and_dict_key_value_alignment() -> None:
    snap = ManagedAgentSnapshot(
        agent_name="order-check",
        litellm_params={
            "arr": [1, 2, 3, [4, 5, 6]],
            "nested": {"a": 10, "b": 20, "c": {"first": "x", "second": "y"}},
        },
    )
    assert snap.litellm_params is not None
    assert snap.litellm_params["arr"] == (1, 2, 3, (4, 5, 6))
    assert snap.litellm_params["nested"] == {"a": 10, "b": 20, "c": {"first": "x", "second": "y"}}
    key = _runtime_key()
    assert decrypt_snapshot(encrypt_snapshot(snap, signing_key=key), signing_key=key) == snap


def test_lone_surrogates_rejected_at_construction() -> None:
    bad = "\ud800"
    with pytest.raises(UnicodeEncodeError):
        ManagedAgentSnapshot(agent_name=bad)
    with pytest.raises(UnicodeEncodeError):
        ManagedAgentSnapshot(agent_name="ok", litellm_params={"k": bad})
    with pytest.raises(UnicodeEncodeError):
        ManagedAgentSnapshot(agent_name="ok", static_headers={"x": bad})
    with pytest.raises(UnicodeEncodeError):
        ManagedAgentSnapshot(agent_name="ok", extra_headers=(bad,))


def test_fractional_float_revision_numbers_rejected() -> None:
    rows = [
        _valid_proposal_row(
            kind="proposal_create", status="deployed", version=1, decided_by="admin", decided_at=FIXED_TIME
        ),
        _valid_proposal_row(kind="proposal_create", status="proposed", team_generation=1),
        _valid_proposal_row(kind="proposal_edit", status="proposed", made_from=0),
        RevisionRow(
            resource_type="agent",
            resource_id="agent-1",
            kind="rollback",
            status="deployed",
            created_by="admin",
            version=2,
            restored_from=1,
            config=f"{REVISION_ENVELOPE_PREFIX}payload",
        ),
    ]
    for row, field, bad_val in zip(
        rows, ("version", "team_generation", "made_from", "restored_from"), (1.5, 1.5, 0.5, 0.5)
    ):
        object.__setattr__(row, field, bad_val)
        refusal = validate_revision_row(row)
        assert refusal is not None
        assert refusal.http_status == 400
        assert refusal.code == "invalid_revision_row"


@pytest.mark.parametrize(
    "row",
    [
        _valid_proposal_row(kind="proposal_create", status="proposed"),
        _valid_proposal_row(
            kind="proposal_create",
            status="deployed",
            version=1,
            decided_by="admin-1",
            decided_at=FIXED_TIME,
        ),
        _valid_proposal_row(
            kind="proposal_create",
            status="rejected",
            decided_by="admin-1",
            decided_at=FIXED_TIME,
            note="missing justification",
        ),
        _valid_proposal_row(
            kind="proposal_create",
            status="withdrawn",
            decided_by="member-1",
            decided_at=FIXED_TIME,
        ),
        _valid_proposal_row(kind="proposal_edit", status="proposed", made_from=0),
        _valid_proposal_row(
            kind="proposal_edit",
            status="deployed",
            made_from=2,
            version=3,
            decided_by="admin-1",
            decided_at=FIXED_TIME,
        ),
        RevisionRow("agent", "a1", "legacy_baseline", "deployed", "system", version=0, config="v1:acr-gcm:stub"),
        RevisionRow("agent", "a1", "admin_create", "deployed", "admin-1", version=1, config="v1:acr-gcm:stub"),
        RevisionRow("agent", "a1", "admin_edit", "deployed", "admin-1", version=2, config="v1:acr-gcm:stub"),
        RevisionRow("agent", "a1", "admin_delete", "deployed", "admin-1", version=3, config=None),
        RevisionRow(
            "agent",
            "a1",
            "rollback",
            "deployed",
            "admin-1",
            version=4,
            restored_from=1,
            config="v1:acr-gcm:stub",
        ),
    ],
)
def test_validate_revision_row_accepts_all_valid_kinds_and_states(row: RevisionRow) -> None:
    assert validate_revision_row(row) is None


@pytest.mark.parametrize(
    ("row", "expected_field"),
    [
        (_valid_proposal_row(resource_id="  "), "resource_id"),
        (_valid_proposal_row(status="unknown"), "status"),
        (_valid_proposal_row(kind="unknown"), "kind"),
        (_valid_proposal_row(status="deployed", version=None, decided_by="admin-1", decided_at=FIXED_TIME), "version"),
        (_valid_proposal_row(status="proposed", version=1), "version"),
        (_valid_proposal_row(status="deployed", version=True, decided_by="admin-1", decided_at=FIXED_TIME), "version"),
        (_valid_proposal_row(config=None), "config"),
        (_valid_proposal_row(config=""), "config"),
        (_valid_proposal_row(config="   "), "config"),
        (RevisionRow("agent", "a1", "admin_delete", "deployed", "admin-1", version=2, config="v1:acr-gcm:x"), "config"),
        (_valid_proposal_row(status="proposed", decided_by="admin-1"), "decided_by"),
        (_valid_proposal_row(status="deployed", version=1, decided_by="member-1", decided_at=FIXED_TIME), "decided_by"),
        (
            _valid_proposal_row(status="deployed", version=1, decided_by=" member-1 ", decided_at=FIXED_TIME),
            "decided_by",
        ),
        (_valid_proposal_row(status="withdrawn", decided_by="admin-1", decided_at=FIXED_TIME), "decided_by"),
        (_valid_proposal_row(status="rejected", decided_by="admin-1", decided_at=FIXED_TIME, note="  "), "note"),
        (_valid_proposal_row(team_id=None), "team_id"),
        (_valid_proposal_row(team_generation=0), "team_id"),
        (_valid_proposal_row(restored_from=0), "team_id"),
        (_valid_proposal_row(kind="proposal_create", made_from=0), "made_from"),
        (
            _valid_proposal_row(
                kind="proposal_create", status="deployed", version=2, decided_by="admin-1", decided_at=FIXED_TIME
            ),
            "made_from",
        ),
        (_valid_proposal_row(kind="proposal_edit", made_from=None), "made_from"),
        (
            _valid_proposal_row(
                kind="proposal_edit",
                status="deployed",
                made_from=1,
                version=3,
                decided_by="admin-1",
                decided_at=FIXED_TIME,
            ),
            "made_from",
        ),
        (RevisionRow("agent", "a1", "admin_create", "proposed", "admin-1", config="v1:acr-gcm:x"), "status"),
        (
            RevisionRow("agent", "a1", "admin_edit", "deployed", "admin-1", version=2, team_id="t1", config="x"),
            "status",
        ),
        (
            RevisionRow("agent", "a1", "rollback", "deployed", "admin-1", version=2, restored_from=2, config="x"),
            "restored_from",
        ),
        (
            RevisionRow("agent", "a1", "admin_edit", "deployed", "admin-1", version=2, restored_from=1, config="x"),
            "restored_from",
        ),
        (RevisionRow("agent", "a1", "legacy_baseline", "deployed", "system", version=1, config="x"), "version"),
        (RevisionRow("agent", "a1", "admin_create", "deployed", "admin-1", version=2, config="x"), "version"),
        (RevisionRow("agent", "a1", "admin_edit", "deployed", "admin-1", version=0, config="x"), "version"),
        (RevisionRow("agent", "a1", "admin_delete", "deployed", "admin-1", version=0, config=None), "version"),
    ],
)
def test_validate_revision_row_rejects_every_check_and_provenance_violation(
    row: RevisionRow, expected_field: str
) -> None:
    res = validate_revision_row(row)
    assert isinstance(res, Refused)
    assert res.http_status == 400
    assert res.code == "invalid_revision_row"
    assert res.field == expected_field


def test_excessive_nesting_depth_is_rejected_without_recursion_error() -> None:
    nested: object = "leaf"
    for _ in range(70):
        nested = {"n": nested}
    with pytest.raises(ValueError, match="maximum depth"):
        ManagedAgentSnapshot(agent_name="deep-agent", litellm_params={"root": nested})


def test_decrypt_snapshot_maps_excessively_nested_json_to_unreadable_revision() -> None:
    key = _runtime_key()
    deep_json = b'{"agent_name":"deep","litellm_params":' + (b'{"a":' * 150) + b"1" + (b"}" * 150) + b"}"
    nonce = os.urandom(12)
    ciphertext = AESGCM(hashlib.sha256(key.encode("utf-8")).digest()).encrypt(
        nonce, deep_json, REVISION_ENVELOPE_PREFIX.encode("ascii")
    )
    env = REVISION_ENVELOPE_PREFIX + base64.urlsafe_b64encode(nonce + ciphertext).decode("ascii")
    with pytest.raises(UnreadableRevision) as exc:
        decrypt_snapshot(env, signing_key=key)
    assert exc.value.http_status == 409
    assert exc.value.code == "unreadable_version"


def _valid_card(url: str = "https://agent.example.com/a2a") -> dict[str, object]:
    return {
        "name": "Agent One",
        "description": "Helpful agent",
        "url": url,
        "version": "1.0.0",
        "protocolVersion": "0.3.0",
        "defaultInputModes": ["text"],
        "defaultOutputModes": ["text"],
        "capabilities": {"streaming": True},
        "skills": [{"id": "s1", "name": "Search", "description": "Find docs", "tags": ["docs"]}],
    }


def _live_snapshot(
    *,
    card: dict[str, object] | None = None,
    litellm_params: dict[str, object] | None = None,
    static_headers: dict[str, str] | None = None,
    extra_headers: tuple[str, ...] | None = None,
) -> ManagedAgentSnapshot:
    return ManagedAgentSnapshot(
        agent_name="agent-one",
        agent_card_params=card,
        litellm_params=litellm_params,
        static_headers=static_headers,
        extra_headers=extra_headers,
        kill_switch={"enabled": False},
        enabled=True,
        execution_mode="autonomous",
        tpm_limit=1000,
        rpm_limit=50,
        session_tpm_limit=500,
        session_rpm_limit=25,
    )


def test_prepare_create_normalizes_and_deep_copies_inputs() -> None:
    card = _valid_card()
    params: dict[str, object] = {
        "model": "gpt-4o",
        "api_base": "https://api.example.com/v1",
        "api_key": "fake-api-key-val",
        "cost_per_query": 0,
        "input_cost_per_token": 0.00025,
        "max_tokens": 0,
        "max_retries": 0,
        "drop_params": True,
        "guardrails": [],
        "databricks_oauth": {
            "client_id": "cid",
            "client_secret": "fake-oauth-val",
            "workspace_url": "https://ws.example.com",
        },
        "extra_headers": {"X-Custom": "fake-hdr-val"},
        "extra_body": {"nested": [1, {"k": "v"}]},
    }
    headers = {"X-Static": "fake-static-val"}
    forwarded = ["X-Tenant-Id"]
    intent: dict[str, object] = {
        "agent_name": "agent-one",
        "agent_card_params": card,
        "litellm_params": params,
        "static_headers": headers,
        "extra_headers": forwarded,
    }
    res = prepare_create(intent)
    assert isinstance(res, ManagedAgentSnapshot)
    card["description"] = "mutated"
    params["model"] = "mutated"
    headers["X-Static"] = "mutated"
    forwarded.append("X-Injected")
    assert res.agent_name == "agent-one"
    assert res.agent_card_params is not None and res.agent_card_params["description"] == "Helpful agent"
    assert res.litellm_params is not None
    assert res.litellm_params["model"] == "gpt-4o"
    assert res.litellm_params["cost_per_query"] == 0
    assert res.litellm_params["input_cost_per_token"] == pytest.approx(0.00025)
    assert res.litellm_params["max_tokens"] == 0
    assert res.litellm_params["guardrails"] == ()
    assert res.static_headers == {"X-Static": "fake-static-val"}
    assert res.extra_headers == ("X-Tenant-Id",)


@pytest.mark.parametrize("field_name", sorted(FORBIDDEN_PROPOSAL_FIELDS))
def test_prepare_create_and_edit_reject_all_18_forbidden_fields(field_name: str) -> None:
    create_res = prepare_create({"agent_name": "a1", field_name: "bad"})
    assert isinstance(create_res, Refused)
    assert create_res.http_status == 400
    assert create_res.code == "forbidden_field"
    assert create_res.field == field_name

    edit_res = prepare_edit(_live_snapshot(card=_valid_card()), {field_name: "bad"})
    assert isinstance(edit_res, Refused)
    assert edit_res.http_status == 400
    assert edit_res.code == "forbidden_field"
    assert edit_res.field == field_name


def test_prepare_edit_rejects_agent_name_as_forbidden_field() -> None:
    res = prepare_edit(_live_snapshot(card=_valid_card()), {"agent_name": "renamed"})
    assert isinstance(res, Refused)
    assert res.http_status == 400
    assert res.code == "forbidden_field"
    assert res.field == "agent_name"


@pytest.mark.parametrize("legacy_field", ["identity", "make_public", "is_public"])
def test_prepare_rejects_forbidden_litellm_params_fields(legacy_field: str) -> None:
    res = prepare_create({"agent_name": "a1", "litellm_params": {legacy_field: "x"}})
    assert isinstance(res, Refused)
    assert res.http_status == 400
    assert res.code == "forbidden_field"
    assert res.field == f"litellm_params.{legacy_field}"


@pytest.mark.parametrize(
    ("intent", "expected_field"),
    [
        ({"agent_name": "a1", "bogus": 1}, "bogus"),
        ({"agent_name": "a1", "litellm_params": {"bogus_param": 1}}, "litellm_params.bogus_param"),
        (
            {"agent_name": "a1", "litellm_params": {"databricks_oauth": {"bogus": "1"}}},
            "litellm_params.databricks_oauth.bogus",
        ),
        (
            {"agent_name": "a1", "agent_card_params": {**_valid_card(), "bogus_card": 1}},
            "agent_card_params.bogus_card",
        ),
        (
            {
                "agent_name": "a1",
                "agent_card_params": {
                    **_valid_card(),
                    "skills": [{"id": "s1", "name": "n", "description": "d", "tags": [], "bogus": 1}],
                },
            },
            "agent_card_params.skills",
        ),
        (
            {
                "agent_name": "a1",
                "agent_card_params": {**_valid_card(), "capabilities": {"streaming": True, "bogus": 1}},
            },
            "agent_card_params.capabilities",
        ),
    ],
)
def test_prepare_rejects_unknown_fields_at_every_level(intent: dict[str, object], expected_field: str) -> None:
    res = prepare_create(intent)
    assert isinstance(res, Refused)
    assert res.http_status == 400
    assert res.code == "unknown_field"
    assert res.field == expected_field


@pytest.mark.parametrize("prefix", ["os.environ/SECRET", "oidc/provider", "aws_kms/key-1"])
def test_prepare_rejects_environment_references(prefix: str) -> None:
    for intent in (
        {"agent_name": prefix},
        {"agent_name": "a1", "litellm_params": {"api_key": prefix}},
        {"agent_name": "a1", "static_headers": {"X-Auth": prefix}},
        {"agent_name": "a1", "extra_headers": [prefix]},
        {"agent_name": "a1", "litellm_params": {"extra_body": {"deep": [prefix]}}},
    ):
        res = prepare_create(intent)
        assert isinstance(res, Refused)
        assert res.http_status == 400
        assert res.code == "invalid_field"


def test_prepare_rejects_empty_change_missing_name_and_cardless_edit() -> None:
    assert isinstance(r1 := prepare_create({}), Refused) and r1.code == "empty_change"
    assert isinstance(r2 := prepare_edit(_live_snapshot(), {}), Refused) and r2.code == "empty_change"
    assert isinstance(r3 := prepare_create({"litellm_params": {"model": "m"}}), Refused) and r3.code == "invalid_field"
    assert isinstance(r4 := prepare_create({"agent_name": "   "}), Refused) and r4.code == "invalid_field"
    assert (
        isinstance(
            r5 := prepare_edit(_live_snapshot(card=None), {"agent_card_params": {"description": "new"}}), Refused
        )
        and r5.code == "invalid_field"
    )
    assert (
        isinstance(r6 := prepare_edit(_live_snapshot(card=_valid_card()), {"agent_card_params": {}}), Refused)
        and r6.code == "empty_change"
    )
    assert (
        isinstance(
            r7 := prepare_edit(_live_snapshot(card=_valid_card()), {"agent_card_params": {"name": "New Name"}}),
            Refused,
        )
        and r7.code == "forbidden_field"
    )


def test_prepare_edit_preserves_unset_hidden_headers_and_clears_explicit_null() -> None:
    live = _live_snapshot(
        card=_valid_card(),
        litellm_params={
            "model": "gpt-4o",
            "api_key": "fake-secret-live",
            "timeout": 30,
            "extra_body": {"a": 1, "b": 2},
        },
        static_headers={"X-Hidden": "fake-hidden-val", "X-Keep": "v1"},
        extra_headers=("X-Fwd-1",),
    )
    res = prepare_edit(
        live,
        {
            "agent_card_params": {"description": "Updated desc", "skills": []},
            "litellm_params": {"timeout": 0, "cost_per_query": 0.0, "extra_body": {"a": None, "c": ""}},
            "static_headers": {"X-Keep": None, "X-Added": "v2"},
        },
    )
    assert isinstance(res, ManagedAgentSnapshot)
    assert res.agent_name == "agent-one"
    assert res.enabled is True and res.tpm_limit == 1000 and res.kill_switch == {"enabled": False}
    assert res.agent_card_params is not None
    assert res.agent_card_params["description"] == "Updated desc"
    assert res.agent_card_params["skills"] == ()
    assert res.litellm_params is not None
    assert res.litellm_params["api_key"] == "fake-secret-live"
    assert res.litellm_params["timeout"] == 0
    assert res.litellm_params["cost_per_query"] == 0.0
    assert res.litellm_params["extra_body"] == {"b": 2, "c": ""}
    assert res.static_headers == {"X-Hidden": "fake-hidden-val", "X-Added": "v2"}
    assert res.extra_headers == ("X-Fwd-1",)


def test_prepare_redaction_marker_resolution_and_rejection() -> None:
    live = _live_snapshot(
        card=_valid_card(),
        litellm_params={"model": "gpt-4o", "api_key": "fake-live-key", "extra_headers": {"X-Auth": "fake-hdr-live"}},
        static_headers={"X-Static": "fake-static-live"},
    )
    ok = prepare_edit(
        live,
        {
            "litellm_params": {
                "api_key": REDACTED_BY_LITELM_STRING,
                "extra_headers": {"X-Auth": REDACTED_BY_LITELM_STRING},
            },
            "static_headers": {"X-Static": REDACTED_BY_LITELM_STRING},
        },
    )
    assert isinstance(ok, ManagedAgentSnapshot)
    assert ok.litellm_params is not None and ok.litellm_params["api_key"] == "fake-live-key"
    assert ok.litellm_params["extra_headers"] == {"X-Auth": "fake-hdr-live"}
    assert ok.static_headers == {"X-Static": "fake-static-live"}

    for bad_res in (
        prepare_create({"agent_name": "a1", "litellm_params": {"api_key": REDACTED_BY_LITELM_STRING}}),
        prepare_edit(live, {"litellm_params": {"model": REDACTED_BY_LITELM_STRING}}),
        prepare_edit(live, {"static_headers": {"X-Missing": REDACTED_BY_LITELM_STRING}}),
        prepare_edit(
            _live_snapshot(static_headers={"X-S": REDACTED_BY_LITELM_STRING}),
            {"static_headers": {"X-S": REDACTED_BY_LITELM_STRING}},
        ),
    ):
        assert isinstance(bad_res, Refused)
        assert bad_res.http_status == 400
        assert bad_res.code == "unresolved_redaction_marker"


@pytest.mark.parametrize(
    "target_bytes", [MAX_PROPOSAL_CONFIG_BYTES - 1, MAX_PROPOSAL_CONFIG_BYTES, MAX_PROPOSAL_CONFIG_BYTES + 1]
)
def test_prepare_create_and_edit_enforce_exact_262144_byte_cap(target_bytes: int) -> None:
    empty_len = len(canonical_json_bytes(ManagedAgentSnapshot(agent_name="cap", litellm_params={"model": ""})))
    payload = "a" * (target_bytes - empty_len)
    c_res = prepare_create({"agent_name": "cap", "litellm_params": {"model": payload}})
    e_res = prepare_edit(ManagedAgentSnapshot(agent_name="cap"), {"litellm_params": {"model": payload}})
    if target_bytes <= MAX_PROPOSAL_CONFIG_BYTES:
        assert isinstance(c_res, ManagedAgentSnapshot) and len(canonical_json_bytes(c_res)) == target_bytes
        assert isinstance(e_res, ManagedAgentSnapshot) and len(canonical_json_bytes(e_res)) == target_bytes
    else:
        assert isinstance(c_res, Refused) and c_res.http_status == 413 and c_res.code == "config_too_large"
        assert isinstance(e_res, Refused) and e_res.http_status == 413 and e_res.code == "config_too_large"


@pytest.mark.parametrize(
    "bad_url",
    [
        "ftp://example.com/a",
        "https://" + "u" + ":" + "p" + "@example.com/a",
        "http://localhost:8080/a",
        "http://127.0.0.1/a",
        "http://10.0.0.1/a",
        "http://169.254.169.254/latest",
        "http://168.63.129.16/metadata",
        "http://[::ffff:127.0.0.1]/a",
        "http://224.0.0.1/a",
    ],
)
def test_prepare_enforces_destination_policy_on_new_and_changed_urls(bad_url: str) -> None:
    res = prepare_create({"agent_name": "a1", "litellm_params": {"api_base": bad_url}})
    assert isinstance(res, Refused)
    assert res.http_status == 400
    assert res.code == "invalid_destination"


def test_prepare_edit_destination_policy_and_inherited_secret_origin_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    private_live = _live_snapshot(
        card=_valid_card(url="http://10.0.0.5/a2a"),
        litellm_params={"api_base": "http://10.0.0.5/v1", "api_key": "fake-live-key"},
        static_headers={"X-Secret": "fake-static-key"},
        extra_headers=("X-Forwarded-Auth",),
    )
    unchanged_ok = prepare_edit(private_live, {"agent_card_params": {"description": "Keep private dest"}})
    assert isinstance(unchanged_ok, ManagedAgentSnapshot)

    live_pub = _live_snapshot(
        card=_valid_card(url="https://a.example.com/v1"),
        litellm_params={"api_base": "https://a.example.com/v1", "api_key": "fake-live-key"},
        static_headers={"X-Secret": "fake-static-key"},
        extra_headers=("X-Forwarded-Auth",),
    )
    same_origin_ok = prepare_edit(live_pub, {"litellm_params": {"api_base": "https://a.example.com/v2"}})
    assert isinstance(same_origin_ok, ManagedAgentSnapshot)

    cross_origin_refused = prepare_edit(live_pub, {"litellm_params": {"api_base": "https://b.example.com/v1"}})
    assert isinstance(cross_origin_refused, Refused)
    assert cross_origin_refused.http_status == 400
    assert cross_origin_refused.code == "destination_incompatible"

    rotated_ok = prepare_edit(
        live_pub,
        {
            "litellm_params": {"api_base": "https://b.example.com/v1", "api_key": "fake-new-key"},
            "static_headers": {"X-Secret": "fake-new-static"},
            "extra_headers": None,
        },
    )
    assert isinstance(rotated_ok, ManagedAgentSnapshot)

    custom_refused = prepare_create(
        {"agent_name": "a1", "litellm_params": {"api_base": "https://blocked.example.com"}},
        destination_validator=lambda u: "blocked by policy" if "blocked" in u else None,
    )
    assert isinstance(custom_refused, Refused) and custom_refused.code == "invalid_destination"

    monkeypatch.setattr(litellm, "user_url_allowed_hosts", ["localhost"], raising=False)
    allowed_ok = prepare_create({"agent_name": "a1", "litellm_params": {"api_base": "http://localhost:9000"}})
    assert isinstance(allowed_ok, ManagedAgentSnapshot)


def test_prepare_preserves_a2a_supported_interfaces_and_rejects_nested_unknown_card_fields() -> None:
    card = _valid_card()
    card["supportedInterfaces"] = [{"url": "https://a.example.com/a2a", "protocolBinding": "JSONRPC"}]
    created = prepare_create({"agent_name": "a2a-v1", "agent_card_params": card})
    assert isinstance(created, ManagedAgentSnapshot)
    assert created.agent_card_params is not None
    assert created.agent_card_params["supportedInterfaces"] == (
        {"protocolBinding": "JSONRPC", "url": "https://a.example.com/a2a"},
    )

    edited = prepare_edit(created, {"agent_card_params": {"description": "Updated v1"}})
    assert isinstance(edited, ManagedAgentSnapshot)
    assert edited.agent_card_params is not None
    assert edited.agent_card_params["supportedInterfaces"] == (
        {"protocolBinding": "JSONRPC", "url": "https://a.example.com/a2a"},
    )

    bad_skill = prepare_create(
        {
            "agent_name": "a2a-bad",
            "agent_card_params": {
                **_valid_card(),
                "skills": [{"id": "s1", "name": "S", "description": "D", "tags": ["t"], "unknown_k": 1}],
            },
        }
    )
    assert isinstance(bad_skill, Refused) and bad_skill.code == "unknown_field"

    bad_cap = prepare_create(
        {
            "agent_name": "a2a-bad2",
            "agent_card_params": {**_valid_card(), "capabilities": {"streaming": True, "extra_cap": True}},
        }
    )
    assert isinstance(bad_cap, Refused) and bad_cap.code == "unknown_field"


def test_prepare_auth_mode_redaction_and_huge_int_handling() -> None:
    live = _live_snapshot(
        card=_valid_card(url="https://a.example.com/v1"),
        litellm_params={"api_base": "https://a.example.com/v1", "auth_mode": "oauth"},
    )
    redacted_auth = prepare_edit(live, {"litellm_params": {"auth_mode": REDACTED_BY_LITELM_STRING}})
    assert isinstance(redacted_auth, ManagedAgentSnapshot)
    assert redacted_auth.litellm_params is not None and redacted_auth.litellm_params["auth_mode"] == "oauth"

    moved_ok = prepare_edit(live, {"litellm_params": {"api_base": "https://b.example.com/v1"}})
    assert isinstance(moved_ok, ManagedAgentSnapshot)

    huge_ok = prepare_create({"agent_name": "big-num", "litellm_params": {"timeout": 10**400}})
    assert isinstance(huge_ok, ManagedAgentSnapshot)
    assert huge_ok.litellm_params is not None and huge_ok.litellm_params["timeout"] == 10**400


@pytest.mark.parametrize(
    "bad_url",
    ["http://2130706433/v1", "http://0x7f000001/v1", "http://168.63.129.16/v1", "http://192.0.0.1/v1"],
)
def test_prepare_rejects_numeric_loopback_metadata_and_reserved_destinations(bad_url: str) -> None:
    res = prepare_create({"agent_name": "a1", "litellm_params": {"api_base": bad_url}})
    assert isinstance(res, Refused) and res.code == "invalid_destination"


def test_prepare_validates_model_urls_interface_urls_blank_oauth_and_nested_redaction() -> None:
    url_model = prepare_create(
        {"agent_name": "m1", "litellm_params": {"custom_llm_provider": "oobabooga", "model": "http://127.0.0.1:8080"}}
    )
    assert isinstance(url_model, Refused) and url_model.code == "invalid_destination"

    bad_iface = prepare_create(
        {
            "agent_name": "i1",
            "agent_card_params": {
                **_valid_card(),
                "supportedInterfaces": [{"url": "http://127.0.0.1:9000/a2a", "protocolBinding": "JSONRPC"}],
            },
        }
    )
    assert isinstance(bad_iface, Refused) and bad_iface.code == "invalid_destination"

    malformed_iface = prepare_create(
        {"agent_name": "i2", "agent_card_params": {**_valid_card(), "supportedInterfaces": "not-a-list"}}
    )
    assert isinstance(malformed_iface, Refused) and malformed_iface.code == "invalid_field"

    bad_provider = prepare_create(
        {
            "agent_name": "p1",
            "agent_card_params": {
                **_valid_card(),
                "provider": {"organization": "O", "url": "https://o.example.com", "x": 1},
            },
        }
    )
    assert isinstance(bad_provider, Refused) and bad_provider.code == "unknown_field"

    live_meta = _live_snapshot(
        card={
            **_valid_card(),
            "skills": [{"id": "s1", "name": "S", "description": "D", "tags": ["t"], "meta": {"k": 1}}],
        }
    )
    edited_meta = prepare_edit(live_meta, {"agent_card_params": {"description": "Keep skill meta"}})
    assert isinstance(edited_meta, ManagedAgentSnapshot)
    assert edited_meta.agent_card_params is not None
    assert edited_meta.agent_card_params["skills"] == (
        {"description": "D", "id": "s1", "meta": {"k": 1}, "name": "S", "tags": ("t",)},
    )

    live_oauth = _live_snapshot(
        litellm_params={
            "api_base": "https://a.example.com/v1",
            "databricks_oauth": {
                "client_id": "cid",
                "client_secret": "fake-cs",
                "workspace_url": "https://a.example.com",
            },
        }
    )
    blank_ws = prepare_edit(live_oauth, {"litellm_params": {"databricks_oauth": {"workspace_url": ""}}})
    assert isinstance(blank_ws, Refused) and blank_ws.code == "invalid_destination"

    live_body = _live_snapshot(litellm_params={"extra_body": {"label": "plain", "secret_cfg": {"nested": "fake-val"}}})
    bad_nonsens = prepare_edit(live_body, {"litellm_params": {"extra_body": {"label": REDACTED_BY_LITELM_STRING}}})
    assert isinstance(bad_nonsens, Refused) and bad_nonsens.code == "unresolved_redaction_marker"

    ok_nested_obj = prepare_edit(
        live_body, {"litellm_params": {"extra_body": {"secret_cfg": REDACTED_BY_LITELM_STRING}}}
    )
    assert isinstance(ok_nested_obj, ManagedAgentSnapshot)
    assert ok_nested_obj.litellm_params is not None
    assert ok_nested_obj.litellm_params["extra_body"] == {"label": "plain", "secret_cfg": {"nested": "fake-val"}}


def test_prepare_blocks_inherited_nested_secrets_array_secrets_oauth_fallback_and_unknown_origin() -> None:
    nested_live = _live_snapshot(
        litellm_params={
            "api_base": "https://a.example.com/v1",
            "extra_body": {"items": [{"api_key": "fake-nested-val"}]},
        }
    )
    nested_refused = prepare_edit(nested_live, {"litellm_params": {"api_base": "https://b.example.com/v1"}})
    assert isinstance(nested_refused, Refused) and nested_refused.code == "destination_incompatible"

    oauth_live = _live_snapshot(
        litellm_params={
            "api_base": "https://b.example.com/v1",
            "databricks_oauth": {
                "client_id": "cid",
                "client_secret": "fake-cs",
                "workspace_url": "https://a.example.com",
            },
        }
    )
    fallback_refused = prepare_edit(oauth_live, {"litellm_params": {"databricks_oauth": {"workspace_url": None}}})
    assert isinstance(fallback_refused, Refused) and fallback_refused.code == "destination_incompatible"

    no_origin_live = _live_snapshot(litellm_params={"api_key": "fake-live-key"})
    new_dest_refused = prepare_edit(no_origin_live, {"litellm_params": {"api_base": "https://b.example.com/v1"}})
    assert isinstance(new_dest_refused, Refused) and new_dest_refused.code == "destination_incompatible"


def test_prepare_iterative_scan_enforces_depth_64_without_recursion() -> None:
    nested: dict[str, object] = {"leaf": "ok"}
    for _ in range(66):
        nested = {"n": nested}
    too_deep = prepare_create({"agent_name": "deep", "litellm_params": {"extra_body": nested}})
    assert isinstance(too_deep, Refused) and too_deep.code == "invalid_field"


def test_prepare_handles_provider_prefixed_model_urls_and_overlong_ints() -> None:
    ok_prefixed = prepare_create(
        {
            "agent_name": "p1",
            "litellm_params": {
                "custom_llm_provider": "oobabooga",
                "model": "oobabooga/https://public.example.com/v1",
            },
        }
    )
    assert isinstance(ok_prefixed, ManagedAgentSnapshot)

    bad_prefixed = prepare_create(
        {
            "agent_name": "p2",
            "litellm_params": {
                "custom_llm_provider": "oobabooga",
                "model": "oobabooga/http://127.0.0.1:8080",
            },
        }
    )
    assert isinstance(bad_prefixed, Refused) and bad_prefixed.code == "invalid_destination"

    overlong_int = prepare_create({"agent_name": "big", "litellm_params": {"timeout": 10**5000}})
    assert isinstance(overlong_int, Refused) and overlong_int.code == "invalid_field"

    live_card = _live_snapshot(card=_valid_card(url="https://a.example.com/v1"), extra_headers=("X-User-Token",))
    null_url = prepare_edit(live_card, {"agent_card_params": {"url": None}})
    assert isinstance(null_url, Refused) and null_url.code == "invalid_field"

    resubmit_eh = prepare_edit(
        live_card,
        {"agent_card_params": {"url": "https://b.example.com/v1"}, "extra_headers": ["x-user-token"]},
    )
    assert isinstance(resubmit_eh, Refused) and resubmit_eh.code == "destination_incompatible"

    override_live = _live_snapshot(
        card=_valid_card(url="https://b.example.com/v1"),
        litellm_params={"api_base": "https://a.example.com/v1", "api_key": "fake-key"},
    )
    removed_override = prepare_edit(override_live, {"litellm_params": {"api_base": None}})
    assert isinstance(removed_override, Refused) and removed_override.code == "destination_incompatible"


def _secret_rich_snapshot() -> tuple[ManagedAgentSnapshot, list[str]]:
    secrets = [
        _runtime_sentinel("api-key"),
        _runtime_sentinel("oauth-secret"),
        _runtime_sentinel("nested-token"),
        _runtime_sentinel("static-hdr"),
        _runtime_sentinel("lp-hdr"),
        _runtime_sentinel("card-hdr"),
        _runtime_sentinel("ks-bearer"),
        _runtime_sentinel("ks-hdr"),
        _runtime_sentinel("url-pass"),
        _runtime_sentinel("query-token"),
    ]
    snap = ManagedAgentSnapshot(
        agent_name="sec-agent",
        agent_card_params={
            **_valid_card(url=f"https://user:{secrets[8]}@api.example.com/v1/a2a?token={secrets[9]}&mode=fast"),
            "headers": {"Authorization": secrets[5]},
            "extra_headers": {"X-Card-Key": secrets[5]},
            "supportedInterfaces": [{"url": "https://api.example.com/v1/stream", "protocolBinding": "HTTP+JSON"}],
        },
        litellm_params={
            "model": "gpt-4o",
            "api_base": "https://api.example.com/v1/chat",
            "api_key": secrets[0],
            "auth_mode": "oauth",
            "identity": {"principal": "sp-123"},
            "make_public": False,
            "databricks_oauth": {"workspace_url": "https://api.example.com/ws", "client_secret": secrets[1]},
            "extra_headers": {"X-LP-Secret": secrets[4]},
            "extra_body": {"nested": [{"token": secrets[2], "label": "visible"}]},
        },
        static_headers={"X-Static-Auth": secrets[3]},
        extra_headers=("X-Forwarded-User",),
        kill_switch={
            "enabled": True,
            "url": "https://kill.example.com/check",
            "auth": {"type": "bearer", "token": secrets[6]},
            "headers": {"X-KS-Key": secrets[7]},
        },
        enabled=True,
        execution_mode="managed",
        tpm_limit=1000,
        rpm_limit=10,
        session_tpm_limit=500,
        session_rpm_limit=5,
    )
    return snap, secrets


def _assert_zero_secret_leakage(payload: object, secrets: list[str]) -> None:
    def _unfreeze(v: object) -> object:
        if isinstance(v, (dict, rev.MappingProxyType)):
            return {str(k): _unfreeze(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [_unfreeze(x) for x in v]
        return v

    raw = json.dumps(_unfreeze(payload), sort_keys=True)
    for s in secrets:
        assert s not in raw, f"secret sentinel leaked in output: {s}"


def test_present_snapshot_redacts_all_protected_leaves_for_owner_and_reviewer() -> None:
    snap, secrets = _secret_rich_snapshot()
    owner_view = present_snapshot(snap, "owner")
    reviewer_view = present_snapshot(snap, "reviewer")

    _assert_zero_secret_leakage(owner_view, secrets)
    _assert_zero_secret_leakage(reviewer_view, secrets)

    assert owner_view["agent_name"] == "sec-agent"
    assert owner_view["static_headers"] == {"X-Static-Auth": REDACTED_BY_LITELM_STRING}
    assert reviewer_view["static_headers"] == {"X-Static-Auth": REDACTED_BY_LITELM_STRING}
    assert owner_view["extra_headers"] == ("X-Forwarded-User",)
    assert owner_view["kill_switch"] is None

    ks_rev = reviewer_view["kill_switch"]
    assert isinstance(ks_rev, rev.MappingProxyType)
    assert ks_rev["url"] == "https://kill.example.com/check"
    assert ks_rev["headers"] == {"X-KS-Key": REDACTED_BY_LITELM_STRING}
    assert ks_rev["auth"] == {"type": REDACTED_BY_LITELM_STRING, "token": REDACTED_BY_LITELM_STRING}

    lp_owner = owner_view["litellm_params"]
    lp_rev = reviewer_view["litellm_params"]
    assert isinstance(lp_owner, rev.MappingProxyType) and isinstance(lp_rev, rev.MappingProxyType)
    assert "identity" not in lp_owner
    assert lp_rev["identity"] == {"principal": "sp-123"}
    assert lp_owner["auth_mode"] == "oauth"
    assert lp_owner["api_key"] == REDACTED_BY_LITELM_STRING
    assert lp_owner["extra_headers"] == {"X-LP-Secret": REDACTED_BY_LITELM_STRING}
    assert lp_owner["databricks_oauth"] == {
        "workspace_url": "https://api.example.com/ws",
        "client_secret": REDACTED_BY_LITELM_STRING,
    }
    assert lp_owner["extra_body"] == {"nested": ({"token": REDACTED_BY_LITELM_STRING, "label": "visible"},)}

    card_view = reviewer_view["agent_card_params"]
    assert isinstance(card_view, rev.MappingProxyType)
    assert card_view["url"] == f"https://api.example.com/v1/a2a?token={REDACTED_BY_LITELM_STRING}&mode=fast"
    assert card_view["headers"] == {"Authorization": REDACTED_BY_LITELM_STRING}
    assert card_view["extra_headers"] == {"X-Card-Key": REDACTED_BY_LITELM_STRING}


def test_build_review_diff_create_and_edit_show_paths_headers_and_zero_secrets() -> None:
    base, base_secrets = _secret_rich_snapshot()
    new_api_key = _runtime_sentinel("new-api-key")
    new_static = _runtime_sentinel("new-static")
    added_static = _runtime_sentinel("added-static")
    new_lp_hdr = _runtime_sentinel("new-lp-hdr")
    proposed = ManagedAgentSnapshot(
        agent_name="sec-agent",
        agent_card_params={
            **_valid_card(url="https://api.example.com/v2/a2a?mode=strict"),
            "description": "Updated description",
            "headers": {"Authorization": base_secrets[5]},
            "extra_headers": {"X-Card-Key": base_secrets[5]},
            "supportedInterfaces": [{"url": "https://api.example.com/v2/stream", "protocolBinding": "HTTP+JSON"}],
        },
        litellm_params={
            "model": "gpt-4.1",
            "api_base": "https://api.example.com/v2/chat",
            "api_key": new_api_key,
            "auth_mode": "oauth",
            "identity": {"principal": "sp-123"},
            "make_public": True,
            "databricks_oauth": {"workspace_url": "https://api.example.com/ws", "client_secret": base_secrets[1]},
            "extra_headers": {"X-LP-Secret": new_lp_hdr, "X-LP-New": new_lp_hdr},
            "extra_body": {"nested": [{"token": base_secrets[2], "label": "visible"}]},
        },
        static_headers={"X-Static-Auth": new_static, "X-Static-New": added_static},
        extra_headers=("X-Forwarded-User", "X-Tenant-Id"),
        kill_switch=base.kill_switch,
        enabled=True,
        execution_mode="managed",
        tpm_limit=2000,
        rpm_limit=10,
        session_tpm_limit=500,
        session_rpm_limit=5,
    )
    all_secrets = [*base_secrets, new_api_key, new_static, added_static, new_lp_hdr]

    create_diff = build_review_diff(None, base)
    _assert_zero_secret_leakage(create_diff, all_secrets)
    create_pub = create_diff["public_fields"]
    create_dests = create_diff["destinations"]
    create_prot = create_diff["protected_changes"]
    assert isinstance(create_pub, rev.MappingProxyType)
    assert isinstance(create_dests, rev.MappingProxyType)
    assert isinstance(create_prot, tuple)
    assert create_pub["old"] is None
    assert create_pub["proposed"] == present_snapshot(base, "reviewer")
    assert create_dests["agent_card_params.url"] == {
        "old": None,
        "proposed": "https://api.example.com/v1/a2a",
        "changed": True,
    }
    assert all(isinstance(item, rev.MappingProxyType) and item["change"] == "added" for item in create_prot)

    edit_diff = build_review_diff(base, proposed)
    _assert_zero_secret_leakage(edit_diff, all_secrets)
    changed_pub = edit_diff["changed_public_fields"]
    assert isinstance(changed_pub, rev.MappingProxyType)
    assert changed_pub["litellm_params.model"] == {"old": "gpt-4o", "proposed": "gpt-4.1"}
    assert changed_pub["agent_card_params.description"] == {"old": "Helpful agent", "proposed": "Updated description"}
    assert changed_pub["tpm_limit"] == {"old": 1000, "proposed": 2000}
    assert "litellm_params.api_key" not in changed_pub

    dests = edit_diff["destinations"]
    assert isinstance(dests, rev.MappingProxyType)
    assert dests["agent_card_params.url"] == {
        "old": "https://api.example.com/v1/a2a",
        "proposed": "https://api.example.com/v2/a2a",
        "changed": True,
    }
    assert dests["litellm_params.api_base"] == {
        "old": "https://api.example.com/v1/chat",
        "proposed": "https://api.example.com/v2/chat",
        "changed": True,
    }
    assert dests["agent_card_params.supportedInterfaces[0].url"] == {
        "old": "https://api.example.com/v1/stream",
        "proposed": "https://api.example.com/v2/stream",
        "changed": True,
    }

    hdrs = edit_diff["header_names"]
    assert isinstance(hdrs, rev.MappingProxyType)
    assert hdrs["static_headers"] == {
        "old": ("X-Static-Auth",),
        "proposed": ("X-Static-Auth", "X-Static-New"),
        "added": ("X-Static-New",),
        "removed": (),
        "changed": ("X-Static-Auth",),
    }
    assert hdrs["extra_headers"] == {
        "old": ("X-Forwarded-User",),
        "proposed": ("X-Forwarded-User", "X-Tenant-Id"),
        "added": ("X-Tenant-Id",),
        "removed": (),
    }
    assert hdrs["litellm_extra_headers"] == {
        "old": ("X-LP-Secret",),
        "proposed": ("X-LP-New", "X-LP-Secret"),
        "added": ("X-LP-New",),
        "removed": (),
        "changed": ("X-LP-Secret",),
    }

    prot_changes = edit_diff["protected_changes"]
    assert prot_changes == (
        {"path": "agent_card_params.url", "change": "removed"},
        {"path": "litellm_params.api_key", "change": "modified"},
        {"path": "litellm_params.extra_headers.X-LP-New", "change": "added"},
        {"path": "litellm_params.extra_headers.X-LP-Secret", "change": "modified"},
        {"path": "static_headers.X-Static-Auth", "change": "modified"},
        {"path": "static_headers.X-Static-New", "change": "added"},
    )


def test_prepare_restore_restores_historical_non_secret_fields_and_preserves_live_decision_c() -> None:
    live_key = _runtime_sentinel("live-api-key")
    live_oauth = _runtime_sentinel("live-oauth-sec")
    live_static = _runtime_sentinel("live-static")
    live_lp_hdr = _runtime_sentinel("live-lp-hdr")
    live_card_hdr = _runtime_sentinel("live-card-hdr")
    old_key = _runtime_sentinel("old-api-key")
    old_oauth = _runtime_sentinel("old-oauth-sec")
    old_static = _runtime_sentinel("old-static")
    old_card_hdr = _runtime_sentinel("old-card-hdr")

    live = ManagedAgentSnapshot(
        agent_name="live-agent",
        agent_card_params={
            **_valid_card(url="https://api.example.com/v3/a2a"),
            "description": "v3 desc",
            "headers": {"Authorization": live_card_hdr},
        },
        litellm_params={
            "model": "gpt-4.1",
            "api_base": "https://api.example.com/v3/chat",
            "api_key": live_key,
            "identity": {"principal": "live-sp"},
            "make_public": True,
            "is_public": True,
            "extra_headers": {"X-Live-LP": live_lp_hdr},
            "databricks_oauth": {"workspace_url": "https://api.example.com/ws", "client_secret": live_oauth},
            "only_in_live_group": {"nested_token": live_key, "extra_label": "drop-me"},
        },
        static_headers={"X-Live-Static": live_static},
        extra_headers=("X-Live-Fwd",),
        kill_switch={"enabled": True, "url": "https://kill.example.com/live"},
        enabled=False,
        execution_mode="strict",
        tpm_limit=999,
        rpm_limit=99,
        session_tpm_limit=99,
        session_rpm_limit=9,
    )
    source = ManagedAgentSnapshot(
        agent_name="old-agent-name",
        agent_card_params={
            **_valid_card(url="https://api.example.com/v1/a2a"),
            "description": "v1 desc",
            "headers": {"Authorization": old_card_hdr},
        },
        litellm_params={
            "model": "gpt-4o",
            "api_base": "https://api.example.com/v1/chat",
            "api_key": old_key,
            "identity": {"principal": "old-sp"},
            "make_public": False,
            "is_public": False,
            "extra_headers": {"X-Old-LP": old_static},
            "databricks_oauth": {"workspace_url": "https://api.example.com/ws", "client_secret": old_oauth},
            "extra_body": {"items": [{"label": "v1", "api_key": old_key}]},
        },
        static_headers={"X-Old-Static": old_static},
        extra_headers=("X-Old-Fwd",),
        kill_switch={"enabled": False, "url": "https://kill.example.com/old"},
        enabled=True,
        execution_mode="standard",
        tpm_limit=100,
        rpm_limit=10,
        session_tpm_limit=10,
        session_rpm_limit=1,
    )

    restored = prepare_restore(live, source)
    assert isinstance(restored, ManagedAgentSnapshot)

    assert restored.agent_name == "live-agent"
    assert restored.static_headers == {"X-Live-Static": live_static}
    assert restored.extra_headers == ("X-Live-Fwd",)
    assert restored.kill_switch == live.kill_switch
    assert restored.enabled is False
    assert restored.execution_mode == "strict"
    assert (restored.tpm_limit, restored.rpm_limit, restored.session_tpm_limit, restored.session_rpm_limit) == (
        999,
        99,
        99,
        9,
    )

    assert restored.agent_card_params is not None
    assert restored.agent_card_params["description"] == "v1 desc"
    assert restored.agent_card_params["url"] == "https://api.example.com/v1/a2a"
    assert restored.agent_card_params["headers"] == {"Authorization": live_card_hdr}

    assert restored.litellm_params is not None
    assert restored.litellm_params["model"] == "gpt-4o"
    assert restored.litellm_params["api_base"] == "https://api.example.com/v1/chat"
    assert restored.litellm_params["api_key"] == live_key
    assert restored.litellm_params["identity"] == {"principal": "live-sp"}
    assert restored.litellm_params["make_public"] is True
    assert restored.litellm_params["is_public"] is True
    assert restored.litellm_params["extra_headers"] == {"X-Live-LP": live_lp_hdr}
    assert restored.litellm_params["databricks_oauth"] == {
        "workspace_url": "https://api.example.com/ws",
        "client_secret": live_oauth,
    }
    assert restored.litellm_params["only_in_live_group"] == {"nested_token": live_key}
    assert restored.litellm_params["extra_body"] == {"items": ({"label": "v1"},)}
    restored_json = canonical_json_bytes(restored).decode("utf-8")
    for leaked in (old_key, old_oauth, old_static, old_card_hdr):
        assert leaked not in restored_json


@pytest.mark.parametrize(
    ("live", "source"),
    [
        (
            _live_snapshot(litellm_params={"api_base": "https://new.example.com/v1", "api_key": "fake-live-key"}),
            _live_snapshot(litellm_params={"api_base": "https://old.example.com/v1"}),
        ),
        (
            _live_snapshot(
                litellm_params={"api_base": "https://new.example.com/v1"}, static_headers={"X-Auth": "fake-val"}
            ),
            _live_snapshot(litellm_params={"api_base": "https://old.example.com/v1"}),
        ),
        (
            _live_snapshot(litellm_params={"api_base": "https://new.example.com/v1"}, extra_headers=("X-Fwd",)),
            _live_snapshot(litellm_params={"api_base": "https://old.example.com/v1"}),
        ),
        (
            _live_snapshot(
                card={**_valid_card(url="https://new.example.com/v1"), "headers": {"Authorization": "fake-val"}}
            ),
            _live_snapshot(card=_valid_card(url="https://old.example.com/v1"), litellm_params={"model": "gpt-4o"}),
        ),
    ],
)
def test_prepare_restore_refuses_incompatible_destination_with_409_review_required(
    live: ManagedAgentSnapshot, source: ManagedAgentSnapshot
) -> None:
    res = prepare_restore(live, source)
    assert isinstance(res, Refused)
    assert res.http_status == 409
    assert res.code == "review_required"


def test_prepare_restore_allows_cross_origin_without_secrets_and_refuses_ssrf_or_validator() -> None:
    live_no_sec = _live_snapshot(
        card=_valid_card(url="https://new.example.com/v1"), litellm_params={"model": "gpt-4.1"}
    )
    src_public = _live_snapshot(card=_valid_card(url="https://old.example.com/v1"), litellm_params={"model": "gpt-4o"})
    ok = prepare_restore(live_no_sec, src_public)
    assert isinstance(ok, ManagedAgentSnapshot)
    assert ok.agent_card_params is not None and ok.agent_card_params["url"] == "https://old.example.com/v1"

    src_loopback = _live_snapshot(card=_valid_card(url="http://127.0.0.1:8080/a2a"), litellm_params={"model": "gpt-4o"})
    ssrf = prepare_restore(live_no_sec, src_loopback)
    assert isinstance(ssrf, Refused) and ssrf.http_status == 409 and ssrf.code == "review_required"

    src_invalid = _live_snapshot(card=_valid_card(url="ftp://old.example.com/a2a"), litellm_params={"model": "gpt-4o"})
    bad_url = prepare_restore(live_no_sec, src_invalid)
    assert isinstance(bad_url, Refused) and bad_url.http_status == 409 and bad_url.code == "review_required"

    custom_refused = prepare_restore(live_no_sec, src_public, destination_validator=lambda _u: "blocked by policy")
    assert isinstance(custom_refused, Refused)
    assert custom_refused.http_status == 409 and custom_refused.code == "review_required"
    assert custom_refused.message == "blocked by policy"

    override_live = _live_snapshot(
        card=_valid_card(url="https://b.example.com/v1"),
        litellm_params={"api_base": "https://a.example.com/v1", "api_key": "fake-live-key"},
    )
    override_src = _live_snapshot(card=_valid_card(url="https://b.example.com/v1"), litellm_params={"model": "gpt-4o"})
    removed_dest = prepare_restore(override_live, override_src)
    assert (
        isinstance(removed_dest, Refused) and removed_dest.http_status == 409 and removed_dest.code == "review_required"
    )


def test_present_and_diff_redact_provider_prefixed_urls_fragments_non_http_and_lp_headers() -> None:
    tok = _runtime_sentinel("prov-tok")
    frag = _runtime_sentinel("frag-tok")
    ws_key = _runtime_sentinel("ws-key")
    lp_hdr = _runtime_sentinel("lp-hdr")
    sig_tok = _runtime_sentinel("signed-sig")
    amz_sig = _runtime_sentinel("amz-sig")
    camel_key = _runtime_sentinel("camel-api-key")
    camel_sec = _runtime_sentinel("camel-client-sec")
    camel_tok = _runtime_sentinel("camel-access-tok")
    ks_sig = _runtime_sentinel("ks-amz-sig")
    raw_apikey = _runtime_sentinel("raw-apikey")
    snap = dataclasses.replace(
        _live_snapshot(
            card=_valid_card(
                url=f"https://api.example.com/a2a?sig={sig_tok}&X-Amz-Signature={amz_sig}&apikey={raw_apikey}&mode=fast#{frag}"
            ),
            litellm_params={
                "model": f"openai/https://user:{tok}@api.example.com/v1/agent?api_key={tok}#{frag}",
                "api_base": f"wss://stream.example.com/ws?api_key={ws_key}",
                "headers": {"X-Secret-Header": lp_hdr},
                "apiKey": camel_key,
                "clientSecret": camel_sec,
                "accessToken": camel_tok,
            },
        ),
        kill_switch=MappingProxyType(
            {"enabled": True, "query_params": MappingProxyType({"X-Amz-Signature": ks_sig, "sig": ks_sig})}
        ),
    )
    secrets = [tok, frag, ws_key, lp_hdr, sig_tok, amz_sig, camel_key, camel_sec, camel_tok, ks_sig, raw_apikey]
    owner_view = present_snapshot(snap, "owner")
    reviewer_view = present_snapshot(snap, "reviewer")
    diff = build_review_diff(None, snap)
    _assert_zero_secret_leakage(owner_view, secrets)
    _assert_zero_secret_leakage(reviewer_view, secrets)
    _assert_zero_secret_leakage(diff, secrets)
    lp_view = reviewer_view["litellm_params"]
    assert isinstance(lp_view, rev.MappingProxyType)
    assert lp_view["headers"] == {"X-Secret-Header": REDACTED_BY_LITELM_STRING}
    assert lp_view["api_base"] == REDACTED_BY_LITELM_STRING
    dests = diff["destinations"]
    assert isinstance(dests, rev.MappingProxyType)
    assert dests["litellm_params.model"] == {
        "old": None,
        "proposed": "https://api.example.com/v1/agent",
        "changed": True,
    }

    s_semi = _runtime_sentinel("semi-key")
    s_redir = _runtime_sentinel("redir-pass")
    s_multi = _runtime_sentinel("multi-pass")
    s_hdr = _runtime_sentinel("case-hdr")
    s_plural = _runtime_sentinel("plural-tok")
    s_rot1 = _runtime_sentinel("rot-one")
    s_rot2 = _runtime_sentinel("rot-two")
    s_rel = _runtime_sentinel("rel-tok")
    s_later = _runtime_sentinel("later-pass")
    edge_base = _live_snapshot(
        card={
            **_valid_card(url=f"https://api.example.com/a2a?mode=fast;api_key={s_semi}"),
            "description": f"See https://docs.example.com and https://u:{s_later}@secret.example.com/v1",
        },
        litellm_params={
            "model": f"azure/openai/https://user:{s_multi}@api.example.com/v1/agent",
            "Headers": {"X-Custom": s_hdr},
            "extraHeaders": {"X-Extra": s_hdr},
            "refresh_tokens": [s_plural],
            "api_keys": {"primary": s_plural},
            "extra_body": {
                "cb": f"https://agent.example.com/cb?redirect=https://u:{s_redir}@internal.example.com",
                "rel": f"https://agent.example.com/cb?next=/login?token={s_rel}",
                "hook": f"https://u:{s_rot1}@hook.example.com/v1",
            },
        },
    )
    edge_next = _live_snapshot(
        card={
            **_valid_card(url=f"https://api.example.com/a2a?mode=fast;api_key={s_semi}"),
            "description": f"See https://docs.example.com and https://u:{s_later}@secret.example.com/v1",
        },
        litellm_params={
            "model": f"azure/openai/https://user:{s_multi}@api.example.com/v1/agent",
            "Headers": {"X-Custom": s_hdr},
            "extraHeaders": {"X-Extra": s_hdr},
            "refresh_tokens": [s_plural],
            "api_keys": {"primary": s_plural},
            "extra_body": {
                "cb": f"https://agent.example.com/cb?redirect=https://u:{s_redir}@internal.example.com",
                "rel": f"https://agent.example.com/cb?next=/login?token={s_rel}",
                "hook": f"https://u:{s_rot2}@hook.example.com/v1",
            },
        },
    )
    edge_secrets = [s_semi, s_redir, s_multi, s_hdr, s_plural, s_rot1, s_rot2, s_rel, s_later]
    _assert_zero_secret_leakage(present_snapshot(edge_base, "owner"), edge_secrets)
    _assert_zero_secret_leakage(present_snapshot(edge_base, "reviewer"), edge_secrets)
    rot_diff = build_review_diff(edge_base, edge_next)
    _assert_zero_secret_leakage(rot_diff, edge_secrets)
    assert {"path": "litellm_params.extra_body.hook", "change": "modified"} in rot_diff["protected_changes"]


def test_prepare_restore_preserves_nested_and_oauth_credentials_and_refuses_credentialed_urls_or_dropped_list_secrets() -> (
    None
):
    live_secret = _runtime_sentinel("live-nested-sec")
    old_secret = _runtime_sentinel("old-nested-sec")
    live_oauth_sec = _runtime_sentinel("live-oauth-sec")
    old_oauth_sec = _runtime_sentinel("old-oauth-sec")
    live_hdr = _runtime_sentinel("live-lp-hdr")
    old_hdr = _runtime_sentinel("old-lp-hdr")

    live = _live_snapshot(
        card=_valid_card(url="https://api.example.com/v2"),
        litellm_params={
            "model": "gpt-4.1",
            "api_base": "https://api.example.com/v2",
            "client_id": "live-client-id",
            "client_secret": live_oauth_sec,
            "headers": {"Authorization": live_hdr},
            "nested": {"api_key": live_secret, "label": "live-label"},
            "only_live_nested": {"token": live_secret, "note": "drop-me"},
        },
    )
    source = _live_snapshot(
        card=_valid_card(url="https://api.example.com/v1"),
        litellm_params={
            "model": "gpt-4o",
            "api_base": "https://api.example.com/v1",
            "client_id": "old-client-id",
            "client_secret": old_oauth_sec,
            "headers": {"Authorization": old_hdr},
            "nested": {"api_key": old_secret, "label": "old-label"},
        },
    )
    restored = prepare_restore(live, source)
    assert isinstance(restored, ManagedAgentSnapshot)
    assert restored.litellm_params is not None
    assert restored.litellm_params["model"] == "gpt-4o"
    assert restored.litellm_params["client_id"] == "live-client-id"
    assert restored.litellm_params["client_secret"] == live_oauth_sec
    assert restored.litellm_params["headers"] == {"Authorization": live_hdr}
    assert restored.litellm_params["nested"] == {"api_key": live_secret, "label": "old-label"}
    assert restored.litellm_params["only_live_nested"] == {"token": live_secret}

    old_q_tok = _runtime_sentinel("old-query-tok")
    src_query_cred = _live_snapshot(
        card=_valid_card(url="https://api.example.com/v1"),
        litellm_params={"model": "gpt-4o", "api_base": f"https://api.example.com/v1?api_key={old_q_tok}"},
    )
    refused_q = prepare_restore(live, src_query_cred)
    assert isinstance(refused_q, Refused) and refused_q.http_status == 409 and refused_q.code == "review_required"

    src_frag_cred = _live_snapshot(
        card=_valid_card(url=f"https://api.example.com/v1#{old_q_tok}"),
        litellm_params={"model": "gpt-4o", "api_base": "https://api.example.com/v1"},
    )
    refused_f = prepare_restore(live, src_frag_cred)
    assert isinstance(refused_f, Refused) and refused_f.http_status == 409 and refused_f.code == "review_required"

    live_list_sec = _live_snapshot(
        card=_valid_card(url="https://api.example.com/v2"),
        litellm_params={"model": "gpt-4.1", "endpoints": [{"api_key": live_secret}]},
    )
    src_no_list = _live_snapshot(
        card=_valid_card(url="https://api.example.com/v1"),
        litellm_params={"model": "gpt-4o", "endpoints": [{"label": "public"}]},
    )
    refused_list = prepare_restore(live_list_sec, src_no_list)
    assert (
        isinstance(refused_list, Refused) and refused_list.http_status == 409 and refused_list.code == "review_required"
    )

    src_list_url = _live_snapshot(
        card=_valid_card(url="https://api.example.com/v1"),
        litellm_params={
            "model": "gpt-4o",
            "api_base": "https://api.example.com/v1",
            "extra_body": {"callbacks": [f"https://api.example.com/cb?sig={old_q_tok}"]},
        },
    )
    refused_lu = prepare_restore(live, src_list_url)
    assert isinstance(refused_lu, Refused) and refused_lu.http_status == 409 and refused_lu.code == "review_required"

    live_oa = _live_snapshot(card=None, litellm_params={"model": "openai/gpt-4.1", "api_key": live_secret})
    src_ant = _live_snapshot(card=None, litellm_params={"model": "anthropic/claude-3-5-sonnet", "api_key": old_secret})
    refused_prov = prepare_restore(live_oa, src_ant)
    assert (
        isinstance(refused_prov, Refused) and refused_prov.http_status == 409 and refused_prov.code == "review_required"
    )

    live_prose_sig = _live_snapshot(
        card={
            **_valid_card(url="https://api.example.com/v2"),
            "description": "live card",
            "skills": [
                {"id": "s1", "name": "Code", "description": "Code", "tags": ["dev"], "examples": ["Write Python."]}
            ],
            "signatures": [{"protected": "live-hdr", "signature": "live-jws-sig"}],
        },
        litellm_params={
            "model": "gpt-4.1",
            "max_tokens": 4096,
            "auth_mode": "cp4d",
            "username": "cp4d-admin",
            "api_key": live_secret,
        },
    )
    src_prose_sig = _live_snapshot(
        card={
            **_valid_card(url="https://api.example.com/v1"),
            "description": "old card",
            "skills": [
                {
                    "id": "s1",
                    "name": "Code",
                    "description": "Code",
                    "tags": ["dev"],
                    "examples": ["Write a C# function."],
                }
            ],
            "signatures": [{"protected": "old-hdr", "signature": "old-jws-sig"}],
        },
        litellm_params={"model": "gpt-4o", "max_tokens": 1024, "auth_mode": "ibm_cloud", "api_key": old_secret},
    )
    restored_ps = prepare_restore(live_prose_sig, src_prose_sig)
    assert isinstance(restored_ps, ManagedAgentSnapshot)
    assert restored_ps.agent_card_params is not None
    assert restored_ps.agent_card_params["signatures"] == ({"protected": "old-hdr", "signature": "old-jws-sig"},)
    assert restored_ps.litellm_params is not None
    assert restored_ps.litellm_params["max_tokens"] == 1024
    assert restored_ps.litellm_params["auth_mode"] == "cp4d"
    assert restored_ps.litellm_params["username"] == "cp4d-admin"
    assert restored_ps.litellm_params["api_key"] == live_secret
