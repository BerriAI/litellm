import base64
import dataclasses
import hashlib
import hmac
import json
import os
import uuid
from datetime import datetime, timezone

import pytest
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from litellm.proxy.agent_endpoints import agent_revision as rev
from litellm.proxy.agent_endpoints.agent_revision import (
    FIPS_REVISION_ENVELOPE_PREFIX,
    MAX_PROPOSAL_CONFIG_BYTES,
    REVISION_ENVELOPE_PREFIX,
    HistoryKeyUnavailable,
    ManagedAgentSnapshot,
    Refused,
    RevisionRow,
    UnreadableRevision,
    canonical_json_bytes,
    check_proposal_size,
    decrypt_snapshot,
    encrypt_snapshot,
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
