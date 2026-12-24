import base64
import dataclasses
import hashlib
import hmac
import json
import os
import uuid
from functools import reduce
from typing import Final

import pytest
from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from hypothesis import given
from hypothesis import strategies as st

from litellm.proxy.agent_endpoints import agent_snapshot
from litellm.proxy.agent_endpoints.agent_snapshot import (
    MAX_NESTING_DEPTH,
    AgentSnapshot,
    canonical_json_bytes,
    is_sealed,
    opens,
    resealed,
    same_configuration,
    seal,
    unseal,
)
from litellm.proxy.agent_endpoints.change_refusal import HistoryKeyUnavailable, UnreadableRevision

STANDARD: Final = "v1:acr-gcm:"
FIPS: Final = "v1:acr-fips-gcm:"

JSON_VALUES: Final = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False, allow_infinity=False) | st.text(),
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(st.text(), inner, max_size=3),
    max_leaves=8,
)
SNAPSHOTS: Final = st.builds(
    AgentSnapshot,
    agent_name=st.text(),
    agent_card_params=st.none() | st.dictionaries(st.text(), JSON_VALUES, max_size=3),
    litellm_params=st.none() | st.dictionaries(st.text(), JSON_VALUES, max_size=3),
    static_headers=st.none() | st.dictionaries(st.text(), st.text(), max_size=3),
    extra_headers=st.none() | st.lists(st.text(), max_size=3),
    enabled=st.booleans(),
    tpm_limit=st.none() | st.integers(),
)


def _key() -> str:
    return "unit-signing-" + uuid.uuid4().hex


def _sealed_by_hand(payload: bytes, key: str) -> str:
    nonce: Final = os.urandom(12)
    sealed: Final = AESGCM(hashlib.sha256(key.encode()).digest()).encrypt(nonce, payload, STANDARD.encode())
    return STANDARD + base64.urlsafe_b64encode(nonce + sealed).decode()


@given(SNAPSHOTS)
def test_a_stored_configuration_reads_back_exactly_and_hides_its_values(snapshot: AgentSnapshot) -> None:
    key: Final = _key()
    first, second = seal(snapshot, signing_key=key), seal(snapshot, signing_key=key)
    assert first != second
    assert canonical_json_bytes(unseal(first, signing_key=key)) == canonical_json_bytes(snapshot)
    assert canonical_json_bytes(unseal(second, signing_key=key)) == canonical_json_bytes(snapshot)


@given(SNAPSHOTS)
def test_key_order_never_changes_the_canonical_form(snapshot: AgentSnapshot) -> None:
    reordered: Final = dict(reversed(json.loads(canonical_json_bytes(snapshot)).items()))
    assert canonical_json_bytes(AgentSnapshot.from_mapping(reordered)) == canonical_json_bytes(snapshot)


def test_the_canonical_form_is_compact_sorted_utf8() -> None:
    snapshot: Final = AgentSnapshot("café", litellm_params={"z": 1, "a": {"d": 1.0, "b": [0, "", None, True]}})
    assert canonical_json_bytes(snapshot).decode() == (
        '{"agent_card_params":null,"agent_name":"café","enabled":true,"execution_mode":"autonomous",'
        '"extra_headers":null,"kill_switch":null,"litellm_params":{"a":{"b":[0,"",null,true],"d":1.0},"z":1},'
        '"rpm_limit":null,"session_rpm_limit":null,"session_tpm_limit":null,"static_headers":null,"tpm_limit":null}'
    )


@pytest.mark.parametrize(
    ("left", "right", "same"),
    [
        ({"litellm_params": {"a": 1}}, {"litellm_params": {"a": 1}}, True),
        ({"litellm_params": {"a": 1}}, {"litellm_params": {"a": True}}, False),
        ({"litellm_params": {"a": 1}}, {"litellm_params": {"a": 1.0}}, False),
        ({"static_headers": {}, "extra_headers": []}, {"static_headers": None, "extra_headers": None}, True),
    ],
)
def test_configurations_compare_by_json_type_and_ignore_empty_headers(
    left: dict[str, object], right: dict[str, object], same: bool
) -> None:
    pair: Final = tuple(AgentSnapshot.from_mapping({"agent_name": "a", **given}) for given in (left, right))
    assert same_configuration(*pair) is same
    assert (pair[0] == pair[1]) is same
    assert (len(set(pair)) == 1) is same


def test_a_snapshot_rejects_a_numeric_enabled_flag_even_when_constructed_directly() -> None:
    with pytest.raises(TypeError, match="enabled"):
        AgentSnapshot("a", enabled=1)  # pyright: ignore[reportArgumentType]  # invalid input under test


def test_a_snapshot_cannot_be_changed_through_itself_or_its_source() -> None:
    items: Final = ["one", {"inner": "original"}]
    headers: Final = {"x-custom": "initial"}
    snapshot: Final = AgentSnapshot.from_mapping(
        {"agent_name": "a", "litellm_params": {"items": items}, "static_headers": headers}
    )
    items.append("late")
    headers["x-custom"] = "late"
    assert snapshot.litellm_params == {"items": ("one", {"inner": "original"})}
    assert snapshot.static_headers == {"x-custom": "initial"}
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(snapshot, "agent_name", "other")
    frozen: Final = snapshot.static_headers or {}
    with pytest.raises(TypeError):
        frozen["x-custom"] = "changed"  # pyright: ignore[reportIndexIssue]  # the write under test


@pytest.mark.parametrize(
    "columns",
    [
        {},
        {"agent_name": 3},
        {"agent_name": "a", "enabled": 1},
        {"agent_name": "a", "tpm_limit": True},
        {"agent_name": "a", "session_rpm_limit": False},
        {"agent_name": "a", "litellm_params": {"bad": float("nan")}},
        {"agent_name": "a", "litellm_params": {"bad": float("inf")}},
        {"agent_name": "a", "litellm_params": ["not a mapping"]},
        {"agent_name": "a", "extra_headers": "x-not-a-list"},
        {"agent_name": "a", "static_headers": {"k": 123}},
        {"agent_name": "\ud800"},
        {"agent_name": "a", "litellm_params": {"k": "\ud800"}},
    ],
)
def test_values_that_cannot_be_recorded_are_refused(columns: dict[str, object]) -> None:
    with pytest.raises((TypeError, ValueError)):
        AgentSnapshot.from_mapping(columns)


def test_printing_a_snapshot_shows_no_stored_values() -> None:
    snapshot: Final = AgentSnapshot.from_mapping(
        {"agent_name": "a", "static_headers": {"x-team": "header-value"}, "litellm_params": {"model": "model-value"}}
    )
    assert "-value" not in f"{snapshot} {snapshot!r}"


@pytest.mark.parametrize(("levels", "accepted"), [(MAX_NESTING_DEPTH, True), (MAX_NESTING_DEPTH + 1, False)])
def test_nesting_is_bounded_without_a_recursion_error(levels: int, accepted: bool) -> None:
    nested: Final = reduce(lambda inner, _: {"n": inner}, range(levels), "leaf")
    if not accepted:
        with pytest.raises(ValueError, match="maximum depth"):
            AgentSnapshot.from_mapping({"agent_name": "a", "litellm_params": {"root": nested}})
        return
    key: Final = _key()
    snapshot: Final = AgentSnapshot.from_mapping({"agent_name": "a", "litellm_params": {"root": nested}})
    assert unseal(seal(snapshot, signing_key=key), signing_key=key) == snapshot


def test_a_missing_or_blank_key_stops_both_directions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(agent_snapshot._enc, "get_salt_key", lambda: None)
    with pytest.raises(HistoryKeyUnavailable):
        seal(AgentSnapshot("a"))
    with pytest.raises(HistoryKeyUnavailable):
        unseal(STANDARD + "anything")
    with pytest.raises(HistoryKeyUnavailable):
        seal(AgentSnapshot("a"), signing_key="   ")


def test_a_key_the_cipher_cannot_use_is_reported_as_unavailable() -> None:
    with pytest.raises(HistoryKeyUnavailable):
        seal(AgentSnapshot(agent_name="a"), signing_key="\udc80")
    with pytest.raises(HistoryKeyUnavailable):
        unseal(seal(AgentSnapshot("a"), signing_key=_key()), signing_key="\udc80")


def test_anything_but_an_intact_envelope_under_the_right_key_is_unreadable() -> None:
    key: Final = _key()
    envelope: Final = seal(AgentSnapshot("a"), signing_key=key)
    payload: Final = envelope.removeprefix(STANDARD)
    flipped: Final = bytearray(base64.urlsafe_b64decode(payload))
    flipped[-1] ^= 0xFF
    deep: Final = b'{"agent_name":"a","litellm_params":' + b'{"a":' * 150 + b"1" + b"}" * 151
    for damaged in (
        "",
        "v2:acr-gcm:" + payload,
        STANDARD + "!!!not-base64!!!",
        STANDARD + base64.urlsafe_b64encode(b"short").decode(),
        STANDARD + base64.urlsafe_b64encode(bytes(flipped)).decode(),
        _sealed_by_hand(b"\xff\xfe\xfd", key),
        _sealed_by_hand(b'["not", "an", "object"]', key),
        _sealed_by_hand(b'{"agent_name":"a","spend":42}', key),
        _sealed_by_hand(b'{"agent_name":"a","litellm_params":{"x":NaN}}', key),
        _sealed_by_hand(deep, key),
    ):
        with pytest.raises(UnreadableRevision):
            unseal(damaged, signing_key=key)
    with pytest.raises(UnreadableRevision):
        unseal(envelope, signing_key=_key())


def test_a_rotation_skips_what_the_old_key_cannot_open_but_stops_when_the_new_key_cannot_encrypt() -> None:
    old: Final = _key()
    new: Final = _key()
    envelope: Final = seal(AgentSnapshot("a"), signing_key=old)
    assert unseal(resealed(envelope, from_key=old, to_key=new) or "", signing_key=new) == AgentSnapshot("a")
    assert resealed(envelope, from_key=_key(), to_key=new) is None
    with pytest.raises(HistoryKeyUnavailable):
        resealed(envelope, from_key=old, to_key=" ")


def test_each_mode_reads_only_the_form_it_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    key, snapshot = _key(), AgentSnapshot("a", litellm_params={"k": "v"})
    renewed: Final = _key()
    standard: Final = seal(snapshot, signing_key=key)
    # OpenSSL offers these two primitives only on a FIPS build, so the test supplies the same constructions.
    monkeypatch.setattr(
        agent_snapshot._enc, "_kbkdf_hmac_sha256", lambda k, label, ctx: hmac.digest(k, label + ctx, "sha256")
    )
    monkeypatch.setattr(
        agent_snapshot._enc,
        "_fips_seal_aes_gcm",
        lambda k, text: (nonce := os.urandom(12)) + AESGCM(k).encrypt(nonce, text, None),
    )
    monkeypatch.setattr(agent_snapshot, "fips_mode_active", lambda: True)
    sealed: Final = seal(snapshot, signing_key=key)
    assert (standard.startswith(STANDARD), sealed.startswith(FIPS)) == (True, True)
    assert unseal(sealed, signing_key=key) == snapshot
    assert unseal(resealed(sealed, from_key=key, to_key=renewed) or "", signing_key=renewed) == snapshot
    assert resealed(sealed, from_key=key, to_key=key) is None
    assert resealed(standard, from_key=key, to_key=renewed) is None
    raw_bytes: Final = "\udc80" * 40
    assert unseal(seal(snapshot, signing_key=raw_bytes), signing_key=raw_bytes) == snapshot
    for envelope, opening in ((standard, key), (sealed, renewed)):
        with pytest.raises(UnreadableRevision):
            unseal(envelope, signing_key=opening)
    with pytest.raises(HistoryKeyUnavailable):
        seal(snapshot, signing_key="short")
    monkeypatch.setattr(agent_snapshot, "fips_mode_active", lambda: False)
    assert unseal(standard, signing_key=key) == snapshot
    with pytest.raises(UnreadableRevision):
        unseal(sealed, signing_key=key)


def test_fips_history_does_not_fall_back_to_the_master_key(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(agent_snapshot, "fips_mode_active", lambda: True)
    monkeypatch.delenv("LITELLM_SALT_KEY", raising=False)
    monkeypatch.setattr(proxy_server, "master_key", _key())
    with pytest.raises(HistoryKeyUnavailable, match="Encryption key is unavailable"):
        seal(AgentSnapshot("agent"))


def test_a_cipher_that_fails_while_reading_is_unreadable(monkeypatch: pytest.MonkeyPatch) -> None:
    key: Final = _key()
    envelope: Final = seal(AgentSnapshot("a"), signing_key=key)

    def unsupported(_: bytes) -> AESGCM:
        raise UnsupportedAlgorithm("no AES-GCM")

    monkeypatch.setattr(agent_snapshot, "AESGCM", unsupported)
    with pytest.raises(UnreadableRevision):
        unseal(envelope, signing_key=key)


def test_only_a_stored_envelope_counts_as_sealed_and_only_its_key_opens_it() -> None:
    key: Final = _key()
    envelope: Final = seal(AgentSnapshot("a"), signing_key=key)
    assert (is_sealed(envelope), is_sealed("plain text")) == (True, False)
    assert (opens(envelope, key), opens(envelope, _key()), opens(envelope, " ")) == (True, False, False)
