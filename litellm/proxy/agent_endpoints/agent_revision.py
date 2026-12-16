from base64 import b64decode, urlsafe_b64encode
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from datetime import datetime
from hashlib import sha256
from ipaddress import IPv6Address, ip_address
from itertools import chain
from json import dumps
from math import isfinite
from os import urandom
from re import sub as _re_sub
from types import MappingProxyType
from typing import Final, Literal, TypeAlias
from urllib.parse import parse_qsl, urlencode, urlparse

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from pydantic import TypeAdapter, ValidationError

import litellm
from litellm.constants import REDACTED_BY_LITELM_STRING
from litellm.litellm_core_utils.sensitive_data_masker import SensitiveDataMasker
from litellm.litellm_core_utils.url_utils import is_local_host, is_url_destination_allowed_by_host
from litellm.proxy.a2a.agent_card import normalize_protocol_version
from litellm.proxy.common_utils import encrypt_decrypt_utils as _enc
from litellm.proxy.common_utils.fips import fips_mode_active
from litellm.types.agents import AgentCapabilities, AgentCard, AgentProvider, AgentSkill

MAX_PROPOSAL_CONFIG_BYTES: Final[int] = 262_144
REVISION_ENVELOPE_PREFIX: Final[str] = "v1:acr-gcm:"
FIPS_REVISION_ENVELOPE_PREFIX: Final[str] = "v1:acr-fips-gcm:"
_FIPS_LABEL: Final[bytes] = b"litellm-agent-revision:aes-256-gcm:"
_MAP: Final = TypeAdapter(dict[object, object])
_SEQ: Final = TypeAdapter(list[object])
_JSON_OBJ: Final = TypeAdapter(dict[str, object])
_J: TypeAlias = None | bool | int | float | str
FrozenJsonValue: TypeAlias = _J | tuple["FrozenJsonValue", ...] | Mapping[str, "FrozenJsonValue"]
REVISION_STATUSES: Final = frozenset({"proposed", "deployed", "rejected", "withdrawn"})
PROPOSAL_KINDS: Final = frozenset({"proposal_create", "proposal_edit"})
REVISION_KINDS: Final = PROPOSAL_KINDS | {"admin_create", "admin_edit", "admin_delete", "rollback", "legacy_baseline"}


@dataclass(frozen=True, slots=True)
class Refused:
    http_status: int
    code: str
    message: str
    field: str | None = None
    current_version: int | None = None


class HistoryKeyUnavailable(Exception):
    http_status: Final[int] = 500
    code: Final[str] = "history_key_unavailable"


class UnreadableRevision(Exception):
    http_status: Final[int] = 409
    code: Final[str] = "unreadable_version"


def _s(v: object) -> str:
    if not isinstance(v, str):
        raise TypeError("Expected a string.")
    return v.encode("utf-8").decode("utf-8")


def _i(v: object) -> int | None:
    if v is not None and type(v) is not int:
        raise TypeError("Expected an integer or None.")
    return v


def _freeze(root: object) -> FrozenJsonValue:
    work: Final = list[tuple[int, int, object]]([(0, 0, root)])
    done: Final = list[FrozenJsonValue]()
    while work:
        op, depth, item = work.pop()
        if op:
            ks = tuple(_s(k) for k in _SEQ.validate_python(item)) if op == 1 else ()
            vals = tuple(done.pop() for _ in range(len(ks) if op == 1 else int(str(item))))
            done.append(MappingProxyType(dict(zip(ks, vals, strict=True))) if op == 1 else vals)
        elif depth > 64:
            raise ValueError("Snapshot nesting exceeds maximum depth.")
        elif isinstance(item, Mapping):
            m = _MAP.validate_python(item)
            work.extend(((1, depth, tuple(_s(k) for k in m)), *((0, depth + 1, x) for x in m.values())))
        elif isinstance(item, (list, tuple)):
            work.extend(((2, depth, len(sq := _SEQ.validate_python(item))), *((0, depth + 1, x) for x in sq)))
        elif item is None or isinstance(item, (bool, int)):
            done.append(item)
        elif isinstance(item, str):
            done.append(_s(item))
        elif isinstance(item, float) and isfinite(item):
            done.append(item)
        else:
            raise ValueError(f"Unsupported snapshot value: {type(item).__name__}")
    return done[0]


@dataclass(frozen=True, slots=True)
class ManagedAgentSnapshot:
    agent_name: str
    agent_card_params: Mapping[str, FrozenJsonValue] | None = None
    litellm_params: Mapping[str, FrozenJsonValue] | None = None
    static_headers: Mapping[str, str] | None = None
    extra_headers: tuple[str, ...] | None = None
    kill_switch: Mapping[str, FrozenJsonValue] | None = None
    enabled: bool = True
    execution_mode: str = "autonomous"
    tpm_limit: int | None = None
    rpm_limit: int | None = None
    session_tpm_limit: int | None = None
    session_rpm_limit: int | None = None

    @staticmethod
    def _fm(v: object) -> Mapping[str, FrozenJsonValue] | None:
        if v is not None and not isinstance(v, Mapping):
            raise TypeError("Expected a mapping.")
        return None if v is None else MappingProxyType({_s(k): _freeze(x) for k, x in _MAP.validate_python(v).items()})

    @staticmethod
    def _fs(v: object) -> tuple[str, ...] | None:
        if v is not None and (isinstance(v, (str, bytes)) or not isinstance(v, Sequence)):
            raise TypeError("extra_headers must be a sequence of strings.")
        return None if v is None else tuple(_s(x) for x in _SEQ.validate_python(v))

    def __post_init__(self) -> None:
        if not (_s(self.agent_name).strip() and _s(self.execution_mode).strip() and type(self.enabled) is bool):
            raise ValueError("agent_name, execution_mode, and enabled must be valid.")
        _ = tuple(_i(x) for x in (self.tpm_limit, self.rpm_limit, self.session_tpm_limit, self.session_rpm_limit))
        h: Final = self.static_headers
        sh: Final = None if h is None else MappingProxyType({_s(k): _s(x) for k, x in _MAP.validate_python(h).items()})
        object.__setattr__(self, "agent_card_params", self._fm(self.agent_card_params))
        object.__setattr__(self, "litellm_params", self._fm(self.litellm_params))
        object.__setattr__(self, "static_headers", sh)
        object.__setattr__(self, "extra_headers", self._fs(self.extra_headers))
        object.__setattr__(self, "kill_switch", self._fm(self.kill_switch))

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> "ManagedAgentSnapshot":
        g, en, sh_raw = raw.get, raw.get("enabled", True), raw.get("static_headers")
        if type(en) is not bool or (sh_raw is not None and not isinstance(sh_raw, Mapping)):
            raise TypeError("enabled must be bool and static_headers a mapping.")
        c: Final = None if sh_raw is None else {_s(k): _s(x) for k, x in _MAP.validate_python(sh_raw).items()}
        a, b = cls._fm(g("agent_card_params")), cls._fm(g("litellm_params"))
        d, e = cls._fs(g("extra_headers")), cls._fm(g("kill_switch"))
        t, r, st, sr = _i(g("tpm_limit")), _i(g("rpm_limit")), _i(g("session_tpm_limit")), _i(g("session_rpm_limit"))
        return cls(_s(g("agent_name")), a, b, c, d, e, en, _s(g("execution_mode", "autonomous")), t, r, st, sr)


def canonical_json_bytes(s: ManagedAgentSnapshot) -> bytes:
    def _d(o: object) -> object:
        if isinstance(o, MappingProxyType):
            return _MAP.validate_python(o)
        raise TypeError(f"Unsupported type: {type(o).__name__}")

    b: Final[Mapping[str, object]] = {f.name: getattr(s, f.name) for f in fields(ManagedAgentSnapshot)}
    return dumps(b, default=_d, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False).encode()


def check_proposal_size(payload: ManagedAgentSnapshot | bytes) -> Refused | None:
    b: Final = payload if isinstance(payload, bytes) else canonical_json_bytes(payload)
    return None if len(b) <= MAX_PROPOSAL_CONFIG_BYTES else Refused(413, "config_too_large", "Too large.", "change")


def _key(signing_key: str | None) -> str:
    r: Final = _enc.get_salt_key() if signing_key is None else signing_key
    if not isinstance(r, str) or not r.strip():
        raise HistoryKeyUnavailable("Encryption key is unavailable.")
    return r


def encrypt_snapshot(snapshot: ManagedAgentSnapshot, *, signing_key: str | None = None) -> str:
    key, pt = _key(signing_key), canonical_json_bytes(snapshot)
    if not fips_mode_active():
        n, p = urandom(12), REVISION_ENVELOPE_PREFIX
        return p + urlsafe_b64encode(n + AESGCM(sha256(key.encode()).digest()).encrypt(n, pt, p.encode())).decode()
    try:
        sf: Final = _enc.fips_seal_with_derived_key(key, _FIPS_LABEL, FIPS_REVISION_ENVELOPE_PREFIX.encode(), pt)
        if sf is None:
            raise ValueError("FIPS provider unavailable.")
    except ValueError:
        raise HistoryKeyUnavailable("Key fails FIPS requirements or provider unavailable.") from None
    return FIPS_REVISION_ENVELOPE_PREFIX + urlsafe_b64encode(sf).decode("ascii")


def decrypt_snapshot(envelope: str, *, signing_key: str | None = None) -> ManagedAgentSnapshot:
    key, is_fips = _key(signing_key), envelope.startswith(FIPS_REVISION_ENVELOPE_PREFIX)
    p: Final = FIPS_REVISION_ENVELOPE_PREFIX if is_fips else REVISION_ENVELOPE_PREFIX

    def _fips(s: bytes) -> bytes:
        try:
            return _enc.fips_open_with_derived_key(key, _FIPS_LABEL, p.encode(), s)
        except ValueError:
            raise HistoryKeyUnavailable("Key fails FIPS requirements.") from None

    try:
        enc: Final = envelope.removeprefix(p)
        s: Final = b"" if enc == envelope else b64decode(enc + "=" * (-len(enc) % 4), altchars=b"-_", validate=True)
        if len(s) < 28:
            raise ValueError("Invalid or truncated revision envelope.")
        pt: Final = _fips(s) if is_fips else AESGCM(sha256(key.encode()).digest()).decrypt(s[:12], s[12:], p.encode())
        if set(obj := _JSON_OBJ.validate_json(pt)) - {f.name for f in fields(ManagedAgentSnapshot)}:
            raise ValueError("Snapshot payload has unexpected fields.")
        return ManagedAgentSnapshot.from_mapping(obj)
    except (InvalidTag, UnicodeDecodeError, ValidationError, ValueError, TypeError, RecursionError):
        raise UnreadableRevision("Snapshot cannot be decrypted or parsed.") from None


@dataclass(frozen=True, slots=True)
class RevisionRow:
    resource_type: str
    resource_id: str
    kind: str
    status: str
    created_by: str
    team_id: str | None = None
    team_generation: int | None = None
    made_from: int | None = None
    version: int | None = None
    restored_from: int | None = None
    config: str | None = None
    decided_by: str | None = None
    decided_at: datetime | None = None
    note: str | None = None


def validate_revision_row(row: RevisionRow) -> Refused | None:
    def _bad(msg: str, field: str) -> Refused:
        return Refused(400, "invalid_revision_row", msg, field=field)

    v, mf, rf, tg, dep = row.version, row.made_from, row.restored_from, row.team_generation, row.status == "deployed"
    if not (row.resource_type.strip() and row.resource_id.strip() and row.created_by.strip()):
        return _bad("identity fields are required.", "resource_id")
    if row.status not in REVISION_STATUSES or row.kind not in REVISION_KINDS:
        return _bad("invalid status or kind.", "status" if row.status not in REVISION_STATUSES else "kind")
    if any(x is not None and type(x) is not int for x in (v, mf, rf, tg)) or dep != (v is not None) or (v or 0) < 0:
        return _bad("deployed requires integer version >= 0; others null.", "version")
    if (row.config is not None) if row.kind == "admin_delete" else not (row.config and row.config.strip()):
        return _bad("admin_delete requires null config; others non-empty.", "config")
    if row.kind in PROPOSAL_KINDS:
        db, dec = (row.decided_by or "").strip(), bool((row.decided_by or "").strip()) and row.decided_at is not None
        if row.status == "proposed" and (row.decided_by is not None or row.decided_at is not None):
            return _bad("proposed rows require null decision fields.", "decided_by")
        if row.status != "proposed" and (not dec or (row.status == "withdrawn") != (db == row.created_by.strip())):
            return _bad("terminal proposal decision fields invalid.", "decided_by")
        if row.status == "rejected" and not (row.note and row.note.strip()):
            return _bad("rejected proposals require non-blank note.", "note")
        if not (row.team_id or "").strip() or (tg or 0) < 1 or rf is not None:
            return _bad("proposals require team_id, team_generation >= 1, null restored_from.", "team_id")
        if row.kind == "proposal_create":
            return _bad("invalid proposal_create.", "made_from") if mf is not None or (dep and v != 1) else None
        return _bad("invalid proposal_edit.", "made_from") if mf is None or mf < 0 or (dep and v != mf + 1) else None
    if not dep or any(x is not None for x in (row.decided_by, row.decided_at, row.team_id, tg, mf)):
        return _bad("non-proposal rows require deployed and null fields.", "status")
    if row.kind == "rollback":
        return None if rf is not None and 0 <= rf < (v or 0) else _bad("invalid rollback.", "restored_from")
    ok_v: Final = v == 0 if row.kind == "legacy_baseline" else (v == 1 if row.kind == "admin_create" else (v or 0) >= 1)
    return None if rf is None and ok_v else _bad(f"invalid {row.kind}.", "version" if rf is None else "restored_from")


_V: TypeAlias = Callable[[str], str | None] | None
_M: TypeAlias = Mapping[str, FrozenJsonValue]
_S: TypeAlias = ManagedAgentSnapshot
_UNSET, _STR_LIST, _CARD_TA, _MASKER = object(), TypeAdapter(list[str]), TypeAdapter(AgentCard), SensitiveDataMasker()
_MV, _SV, _SK = _MAP.validate_python, _SEQ.validate_python, _MASKER.is_sensitive_key
FORBIDDEN_PROPOSAL_FIELDS: Final = frozenset(
    "kill_switch enabled execution_mode identity_managed identity access_group_ids agent_access_groups "
    "object_permission object_permission_id rpm_limit tpm_limit session_rpm_limit session_tpm_limit "
    "version spend agent_id created_by updated_by".split()
)
_CARD_ALL: Final = frozenset(AgentCard.__annotations__) | {"supportedInterfaces"}
_LP_STR: Final = frozenset(
    "model custom_llm_provider api_base api_key api_version base_url client_id client_secret workspace_url scope "
    "aws_region_name aws_access_key_id aws_secret_access_key aws_session_token aws_role_name vertex_project "
    "vertex_location vertex_credentials cp4d_host instance_id wxo_agent_id username auth_mode thread_id "
    "agent_card_path a2a_protocol_version".split()
)
_LP_NUM: Final = frozenset(
    "cost_per_query cost_per_second input_cost_per_second output_cost_per_second input_cost_per_token "
    "output_cost_per_token input_cost_per_character output_cost_per_character input_cost_per_query "
    "cache_read_input_token_cost cache_creation_input_token_cost timeout temperature top_p".split()
)
_EF: Final = frozenset("agent_card_params litellm_params static_headers extra_headers".split())
_DEST_LP: Final = ("api_base", "base_url", "workspace_url", "cp4d_host")
_LP_OAUTH: Final = frozenset("client_id client_secret workspace_url scope".split())
_LP_BOOL: Final = frozenset("drop_params stream require_trace_id_on_calls_to_agent".split())
_LX: Final = frozenset("guardrails databricks_oauth extra_headers extra_body custom_inputs".split())
_LP_ALL: Final = _LP_STR | _LP_NUM | _LP_BOOL | _LX | {"max_tokens", "max_retries"}


class _Rej(Exception):
    def __init__(self, code: str, field: str, msg: str = "Field is not allowed.") -> None:
        self.refused: Final = Refused(400, code, msg, field=field)


def _str(v: object, f: str, base: object = None, *, empty: bool = True, ed: bool = False, sens: bool = True) -> str:
    try:
        out: Final = _s(v)
    except (TypeError, UnicodeError) as exc:
        raise _Rej("invalid_field", f, "Expected a valid UTF-8 string.") from exc
    if (not empty and not out.strip()) or out.strip().startswith(("os.environ/", "oidc/", "aws_kms/")):
        raise _Rej("invalid_field", f, "Invalid string or environment reference.")
    if out != REDACTED_BY_LITELM_STRING:
        return out
    b_s: Final = base if isinstance(base, str) and base != out else None
    if ed and sens and b_s is not None:
        return b_s
    raise _Rej("unresolved_redaction_marker", f, "Unresolved redaction marker.")


def _strs(v: object, f: str) -> tuple[str, ...]:
    if isinstance(v, (str, bytes)) or not isinstance(v, Sequence):
        raise _Rej("invalid_field", f, "Expected a list of strings.")
    return tuple(_str(x, f"{f}[{i}]", empty=False) for i, x in enumerate(_SV(v)))


def _scan(root: object, field: str, base: object, ed: bool) -> FrozenJsonValue:
    work, done = (
        list[tuple[int, int, str, object, object, bool]]([(0, 0, field, root, base, False)]),
        list[FrozenJsonValue](),
    )
    while work:
        op, d, f, v, b, sn = work.pop()
        if op:
            ks = _STR_LIST.validate_python(b) if op == 1 else []
            vs = tuple(done.pop() for _ in range(len(ks) if op == 1 else int(str(v))))
            bm = {str(k): _freeze(x) for k, x in _MV(v).items()} if op == 1 else {}
            done.append(MappingProxyType({**bm, **dict(zip(ks, vs, strict=True))}) if op == 1 else vs)
        elif d > 64 or (isinstance(v, float) and not isfinite(v)):
            raise _Rej("invalid_field", f, "Invalid depth or non-finite float.")
        elif v == REDACTED_BY_LITELM_STRING and all((ed, sn, b not in (None, v))):
            done.append(_freeze(b))
        elif isinstance(v, (str, bool, int, float, type(None))):
            done.append(_str(v, f, b, ed=ed, sens=sn) if isinstance(v, str) else v)
        elif isinstance(v, Mapping):
            bm, rm = (_MV(b) if isinstance(b, Mapping) else {}), _MV(v)
            ps = [(_str(k, f, empty=False), x) for k, x in sorted(rm.items(), key=lambda kv: str(kv[0]))]
            kp = {str(k): x for k, x in bm.items() if rm.get(str(k), _UNSET) is not None} if ed else {}
            work.append((1, d, f, kp, [k for k, x in ps if x is not None], sn))
            work.extend((0, d + 1, f"{f}.{k}", x, bm.get(k), sn or _SK(k)) for k, x in ps if x is not None)
        elif isinstance(v, (list, tuple)):
            bs, sq = (_SV(b) if isinstance(b, (list, tuple)) else []), _SV(v)
            work.append((2, d, f, len(sq), None, sn))
            work.extend((0, d + 1, f"{f}[{i}]", x, bs[i] if i < len(bs) else None, sn) for i, x in enumerate(sq))
        else:
            raise _Rej("invalid_field", f, f"Unsupported value type: {type(v).__name__}.")
    return done[0]


def _merge(raw: object, live: object, f: str, ed: bool, al: frozenset[str] | None, sn: bool) -> Mapping[str, str]:
    if not isinstance(raw, Mapping):
        raise _Rej("invalid_field", f, f"{f} must be an object.")
    lm: Final = _MV(live) if (ed and isinstance(live, Mapping)) else {}
    bm, rm = {str(k): x for k, x in lm.items() if isinstance(x, str)}, _MV(raw)
    ps: Final = [(_str(rk, f, empty=False), v) for rk, v in sorted(rm.items(), key=lambda kv: str(kv[0]))]
    if al is not None and (bad := [k for k, _ in ps if k not in al]):
        raise _Rej("unknown_field", f"{f}.{bad[0]}", f"Unknown field '{bad[0]}'.")
    upd: Final = {k: _str(v, f"{f}.{k}", bm.get(k), ed=ed, sens=sn or _SK(k)) for k, v in ps if v is not None}
    return MappingProxyType({**{k: v for k, v in bm.items() if rm.get(k, _UNSET) is not None}, **upd})


def _prep_card(raw: object, live: _M | None, ed: bool) -> _M | None:
    if raw is _UNSET or (raw is None and not ed):
        return live if raw is _UNSET else None
    if not isinstance(raw, Mapping) or (ed and not (live and raw)):
        raise _Rej("empty_change" if ed and isinstance(raw, Mapping) and live else "invalid_field", "agent_card_params")
    m, allow = _MAP.validate_python(raw), ({"description", "url", "skills"} if ed else _CARD_ALL)
    nk: Final = {
        "skills": frozenset(AgentSkill.__annotations__),
        "capabilities": frozenset(AgentCapabilities.__annotations__),
        "provider": frozenset(AgentProvider.__annotations__),
        "additionalInterfaces": frozenset({"transport", "url"}),
    }
    for rk, rv in sorted(m.items(), key=lambda kv: str(kv[0])):
        if not isinstance(rk, str) or rk not in allow:
            raise _Rej("forbidden_field" if ed and rk in _CARD_ALL else "unknown_field", f"agent_card_params.{rk}")
        if rk == "supportsAuthenticatedExtendedCard" and rv is not None and type(rv) is not bool:
            raise _Rej("invalid_field", f"agent_card_params.{rk}", "Expected a boolean.")
        elif rk == "supportedInterfaces" and rv is not None:
            bad_si = not isinstance(rv, list) or not all(
                isinstance(i, Mapping) and isinstance(_MV(i).get("url"), str) for i in _SV(rv)
            )
            if bad_si:
                raise _Rej("invalid_field", "agent_card_params.supportedInterfaces", "Invalid supportedInterfaces.")
        if rk in nk and rv is not None:
            for item in _SV(rv if rk in ("skills", "additionalInterfaces") and isinstance(rv, list) else [rv]):
                if isinstance(item, Mapping) and (b := set(_MV(item)) - nk[rk]):
                    raise _Rej("unknown_field", f"agent_card_params.{rk}", f"Unknown field '{next(iter(b))}'.")
    bc: Final = {k: v for k, v in (live or {}).items() if ed and m.get(k, _UNSET) is not None}
    mg: Final = {**bc, **{str(k): v for k, v in m.items() if v is not None}}
    req_k: Final = (
        "name",
        "description",
        "version",
        "capabilities",
        "defaultInputModes",
        "defaultOutputModes",
        "skills",
    )
    if any(k not in mg for k in req_k) or ("url" not in mg and "supportedInterfaces" not in mg):
        raise _Rej("invalid_field", "agent_card_params", "Missing required agent_card_params field.")
    try:
        vc: Final = _CARD_TA.validate_python(mg)
    except ValidationError as exc:
        raise _Rej("invalid_field", "agent_card_params", "Invalid agent_card_params.") from exc
    if isinstance(pv := vc.get("protocolVersion"), str) and normalize_protocol_version(pv) is None:
        raise _Rej("invalid_field", "agent_card_params.protocolVersion", "Unsupported protocolVersion.")
    vm: Final = _MV(vc)
    ed_v: Final = {str(k): vm[k] for k in m if k in vm}
    out: Final[Mapping[str, object]] = {
        **bc,
        **ed_v,
        **({"supportedInterfaces": mg["supportedInterfaces"]} if "supportedInterfaces" in mg else {}),
    }
    return res if isinstance(res := _scan(out, "agent_card_params", None, False), Mapping) else MappingProxyType({})


def _prep_lp(raw: object, live: _M | None, ed: bool) -> _M | None:
    def _val(rk: str, v: object, lv: object, f: str) -> FrozenJsonValue:
        if rk in _LP_BOOL and type(v) is bool:
            return v
        if rk in _LP_STR:
            return _str(v, f, lv, ed=ed, sens=_SK(rk))
        if rk in _LP_NUM and isinstance(v, (int, float)) and type(v) is not bool:
            if (isinstance(v, int) or isfinite(v)) and v >= 0:
                return v
        elif rk in ("max_tokens", "max_retries") and type(v) is int and v >= 0:
            return v
        elif rk == "guardrails":
            return _strs(v, f)
        elif rk in ("databricks_oauth", "extra_headers"):
            return _merge(v, lv, f, ed, _LP_OAUTH if rk == "databricks_oauth" else None, rk == "extra_headers")
        elif rk in ("extra_body", "custom_inputs") and isinstance(v, Mapping):
            return _scan(_MV(v), f, lv, ed)
        raise _Rej("invalid_field", f, f"Invalid {rk}.")

    if raw in (_UNSET, None):
        return live if raw is _UNSET else None
    if not isinstance(raw, Mapping):
        raise _Rej("invalid_field", "litellm_params", "litellm_params must be an object.")
    m, lv, fb = _MV(raw), live or {}, ("identity", "make_public", "is_public")
    for rk in sorted(m, key=str):
        if not isinstance(rk, str) or rk not in _LP_ALL:
            raise _Rej("forbidden_field" if rk in fb else "unknown_field", f"litellm_params.{rk}")
    bc: Final = {k: v for k, v in lv.items() if ed and m.get(k, _UNSET) is not None}
    ps: Final = [(str(k), v) for k, v in sorted(m.items(), key=lambda kv: str(kv[0])) if v is not None]
    return MappingProxyType({**bc, **{k: _val(k, v, lv.get(k), f"litellm_params.{k}") for k, v in ps}})


def _carries(cur: object, prev: object, raw: object, hdr: bool = False) -> bool:
    st, sk = list[tuple[object, object, object, bool]]([(cur, prev, raw, hdr)]), _MASKER.is_sensitive_key
    while st:
        c, p, r, h = st.pop()
        if isinstance(c, Mapping) and isinstance(p, Mapping):
            cm, pm, rm = _MV(c), _MV(p), _MV(r) if isinstance(r, Mapping) else {}
            for k in cm.keys() & pm.keys():
                hs = h or k == "extra_headers" or (k != "auth_mode" and sk(str(k)))
                st.append((cm[k], pm[k], rm.get(k, _UNSET), hs))
        elif isinstance(c, (tuple, list)) and isinstance(p, (tuple, list)):
            cs, ps, rs = _SV(c), _SV(p), _SV(r) if isinstance(r, (tuple, list)) else []
            st.extend((cs[i], ps[i], rs[i] if i < len(rs) else _UNSET, h) for i in range(min(len(cs), len(ps))))
        elif r in (_UNSET, REDACTED_BY_LITELM_STRING) and h:
            return True
    return False


def _bad_host(h: str) -> bool:
    try:
        ip: Final = ip_address(h)
        eff: Final = (ip.ipv4_mapped or ip) if isinstance(ip, IPv6Address) else ip
        return not eff.is_global or eff.is_multicast or str(eff) == "168.63.129.16" or str(eff).startswith("192.0.0.")
    except ValueError:
        return is_local_host(h) or all(p.isdigit() or p.startswith(("0x", "0X")) for p in h.split("."))


def _check_dests(s: _S, lv: _S | None, m: Mapping[object, object], val: _V) -> _S | Refused:

    def _d(x: _S) -> Mapping[str, str]:
        lp, cp = x.litellm_params or {}, x.agent_card_params or {}
        ab, oa, md = lp.get("api_base"), lp.get("databricks_oauth"), lp.get("model")
        ws: Final = lp.get("workspace_url", ab if (lp.get("client_id") or lp.get("client_secret")) else None)
        ou: Final = oa.get("workspace_url", ab) if isinstance(oa, Mapping) else None
        ps: Final = [(f"litellm_params.{k}", ws if k == "workspace_url" else lp.get(k)) for k in _DEST_LP]
        ex: Final = [
            ("agent_card_params.url", cp.get("url")),
            ("litellm_params.databricks_oauth.workspace_url", ou),
            *(
                ("litellm_params.model", md.split("/", 1)[1] if "/" in md.partition("://")[0] else md)
                for _ in (0,)
                if isinstance(md, str) and "://" in md
            ),
        ]
        for ik in ("supportedInterfaces", "additionalInterfaces"):
            if isinstance(iv := cp.get(ik), (list, tuple)):
                ex.extend(
                    (f"agent_card_params.{ik}[{i}].url", it["url"])
                    for i, it in enumerate(iv)
                    if isinstance(it, Mapping) and "url" in it
                )
        return {k: v for k, v in (*ps, *ex) if isinstance(v, str)}

    def _orig(u: str) -> tuple[str, str, int] | None:
        try:
            p, port = urlparse(u), urlparse(u).port
        except ValueError:
            return None
        if p.scheme in ("http", "https") and p.hostname and (p.username, p.password) == (None, None):
            return (p.scheme.lower(), p.hostname.lower().rstrip("."), port or (443 if p.scheme == "https" else 80))
        return None

    old_d: Final[Mapping[str, str]] = _d(lv) if lv is not None else {}
    old_o, rh = {_orig(u) for u in old_d.values()}, getattr(litellm, "user_url_allowed_hosts", None)
    hosts: Final = _STR_LIST.validate_python(rh) if isinstance(rh, (list, tuple)) else []
    lsh, llp = (lv.static_headers, lv.litellm_params) if lv is not None else (None, None)
    inh: Final = lv is not None and (
        bool(
            s.extra_headers
            and lv.extra_headers
            and ({h.lower() for h in s.extra_headers} & {h.lower() for h in lv.extra_headers})
        )
        or bool(s.static_headers and lsh and _carries(s.static_headers, lsh, m.get("static_headers", _UNSET), True))
        or bool(s.litellm_params and llp and _carries(s.litellm_params, llp, m.get("litellm_params", _UNSET)))
    )
    new_d: Final = _d(s)
    for f, url, old_url in ((k, u, old_d.get(k)) for k, u in new_d.items() if u != old_d.get(k)):
        if (orig := _orig(url)) is None:
            raise _Rej("invalid_destination", f, "Invalid http(s) URL.")
        if (
            getattr(litellm, "user_url_validation", True)
            and not is_url_destination_allowed_by_host(url, hosts)
            and _bad_host(orig[1])
        ):
            raise _Rej("invalid_destination", f, "Destination address is not allowed.")
        if val is not None and (err := val(url)) is not None:
            raise _Rej("invalid_destination", f, err)
        if inh and ((orig != _orig(old_url)) if old_url is not None else (not old_o or orig not in old_o)):
            raise _Rej("destination_incompatible", f, "Incompatible destination for inherited secrets.")
    new_o: Final = {_orig(u) for u in new_d.values()}
    if inh and any(rk not in new_d and (not new_o or new_o != {_orig(ru)}) for rk, ru in old_d.items()):
        raise _Rej("destination_incompatible", "litellm_params", "Incompatible destination for inherited secrets.")
    try:
        return check_proposal_size(s) or s
    except ValueError:
        return Refused(400, "invalid_field", "Proposal contains a non-serializable value.")


def _prepare(raw: object, live: _S | None, val: _V) -> _S | Refused:
    try:
        ed: Final = live is not None
        if not isinstance(raw, Mapping) or not (m := _MAP.validate_python(raw)):
            raise _Rej("empty_change" if isinstance(raw, Mapping) else "invalid_change", "change", "Invalid change.")
        forb: Final = FORBIDDEN_PROPOSAL_FIELDS | {"agent_name"} if ed else FORBIDDEN_PROPOSAL_FIELDS
        for k in sorted(m, key=str):
            if not isinstance(k, str) or k not in (_EF if ed else _EF | {"agent_name"}):
                raise _Rej("forbidden_field" if k in forb else "unknown_field", k if isinstance(k, str) else "change")
        base: Final = live if live is not None else _S(_str(m.get("agent_name"), "agent_name", empty=False))
        card: Final = _prep_card(m.get("agent_card_params", _UNSET), base.agent_card_params, ed)
        lp: Final = _prep_lp(m.get("litellm_params", _UNSET), base.litellm_params, ed)
        sr, er, lsh = m.get("static_headers", _UNSET), m.get("extra_headers", _UNSET), base.static_headers
        sh: Final = lsh if sr is _UNSET else (None if sr is None else _merge(sr, lsh, "static_headers", ed, None, True))
        eh: Final = base.extra_headers if er is _UNSET else (None if er is None else _strs(er, "extra_headers"))
        snap: Final = replace(base, agent_card_params=card, litellm_params=lp, static_headers=sh, extra_headers=eh)
        return _check_dests(snap, live, m, val)
    except _Rej as exc:
        return exc.refused


def prepare_create(intent: Mapping[str, object], *, destination_validator: _V = None) -> _S | Refused:
    return _prepare(intent, None, destination_validator)


def prepare_edit(live_snapshot: _S, intent: Mapping[str, object], *, destination_validator: _V = None) -> _S | Refused:
    return _prepare(intent, live_snapshot, destination_validator)


Audience: TypeAlias = Literal["owner", "reviewer"]
_F: TypeAlias = FrozenJsonValue
_MP: Final = MappingProxyType
_R: Final = REDACTED_BY_LITELM_STRING
_HK: Final = frozenset({"extra_headers", "headers"})
_PRESERVED_LP: Final = _HK | {"identity", "make_public", "is_public", "client_id", "auth_mode", "username"}


def _nk(key: str) -> str:
    return "".join(f"_{c}" if i and c.isupper() and key[i - 1].islower() else c for i, c in enumerate(key)).lower()


def _sk(key: str, q: bool = False) -> bool:
    s: Final = _nk(key)
    pl: Final = s in ("tokens", "refresh_tokens", "access_tokens", "api_keys", "passwords", "secrets", "cookies")
    m: Final = _SK(s) or pl or s in ("sig", "sas", "apikey", "x-amz-signature")
    return s != "auth_mode" and (m or (q and "signature" in s) or "credential" in s)


def _clean_url(url: str, strip_query: bool = False) -> str:
    if "://" not in url:
        return url

    def _one(u: str, sq: bool = False) -> str:
        pfx, raw = u[: (i := u.partition("://")[0].rfind("/") + 1)], u[i:]
        try:
            p, port = urlparse(raw), urlparse(raw).port
        except ValueError:
            return _R
        rq: Final = parse_qsl(p.query.replace(";", "&"), keep_blank_values=True) if p.query else []
        qp: Final = [(k, _R if (_sk(k, True) or "?" in v or ("://" in v and set("@#") & set(v))) else v) for k, v in rq]
        has_sec: Final = p.username is not None or p.password is not None or qp != rq or bool(p.fragment)
        if p.scheme not in ("http", "https") or not p.hostname:
            return _R if (has_sec or sq) else u
        host, ps = (f"[{p.hostname}]" if ":" in p.hostname else p.hostname), (f":{port}" if port is not None else "")
        if sq:
            return f"{pfx}{p.scheme.lower()}://{host.lower().rstrip('.')}{ps}{p.path}"
        qs: Final = urlencode(qp) if qp != rq else p.query
        out: Final = f"{pfx}{p.scheme}://{host}{ps}{p.path}{f'?{qs}' if qs else ''}{f'#{_R}' if p.fragment else ''}"
        return out if has_sec else u

    return _one(url, True) if strip_query else _re_sub(r"\S+://\S+", lambda m: _one(m.group(0)), url)


def _snap_dests(x: _S) -> Mapping[str, str]:
    lp, cp = x.litellm_params or {}, x.agent_card_params or {}
    ab, oa, md = lp.get("api_base"), lp.get("databricks_oauth"), lp.get("model")
    w: Final = lp.get("workspace_url", ab if (lp.get("client_id") or lp.get("client_secret")) else None)
    ou: Final = oa.get("workspace_url", ab) if isinstance(oa, Mapping) else None
    mu: Final = md[md.partition("://")[0].rfind("/") + 1 :] if isinstance(md, str) and "://" in md else None
    a, p = "agent_card_params.", "litellm_params."

    def _iu(ik: str) -> tuple[tuple[str, _F], ...]:
        r: Final = enumerate(iv) if isinstance((iv := cp.get(k := f"{ik}Interfaces")), tuple) else ()
        return tuple((f"{a}{k}[{i}].url", m.get("url")) for i, m in r if isinstance(m, Mapping))

    ex: Final = ((f"{a}url", cp.get("url")), (f"{p}databricks_oauth.workspace_url", ou), (f"{p}model", mu))
    qs: Final = (*((f"{p}{k}", w if k == "workspace_url" else lp.get(k)) for k in _DEST_LP), *ex)
    return _MP({k: v for k, v in (*qs, *_iu("supported"), *_iu("additional")) if isinstance(v, str)})


def present_snapshot(snapshot: ManagedAgentSnapshot, audience: Audience) -> Mapping[str, _F]:
    def _redact(root: _F, *, drop: frozenset[str] = frozenset()) -> _F:
        wk, dn = list[tuple[int, bool, _F, tuple[str, ...]]]([(0, False, root, ())]), list[_F]()
        while wk:
            op, al, v, ks = wk.pop()
            if op == 1:
                dn.append(_MP(dict(zip(ks, tuple(dn.pop() for _ in ks), strict=True))))
            elif op:
                dn.append(tuple(dn.pop() for _ in range(int(str(v)))) if op == 2 else v)
            elif isinstance(v, Mapping):
                its = tuple((k, x) for k, x in v.items() if k not in drop)
                wk.append((1, False, None, tuple(k for k, _ in its)))
                for k, x in its:
                    h: _F = _MP({hk: _R for hk in sorted(x)}) if isinstance(x, Mapping) else (None if x is None else _R)
                    nx = (3, False, h, ()) if _nk(k) in _HK else (0, False, x, ())
                    wk.append((0, True, x, ()) if (al or _sk(k)) else nx)
            elif isinstance(v, tuple):
                wk.extend(((2, False, len(v), ()), *((0, al, x, ()) for x in v)))
            else:
                dn.append((None if v is None else _R) if al else (_clean_url(v) if isinstance(v, str) else v))
        return dn[0]

    dr: Final[frozenset[str]] = frozenset() if audience == "reviewer" else frozenset({"identity"})
    ovr: Final[Mapping[str, _F]] = {
        "agent_card_params": None if (ac := snapshot.agent_card_params) is None else _redact(ac),
        "litellm_params": None if (lp := snapshot.litellm_params) is None else _redact(lp, drop=dr),
        "static_headers": None if (sh := snapshot.static_headers) is None else _MP({k: _R for k in sorted(sh)}),
        "kill_switch": None if dr or (ks := snapshot.kill_switch) is None else _redact(ks),
    }
    return _MP({f.name: ovr[f.name] if f.name in ovr else getattr(snapshot, f.name) for f in fields(_S)})


def _hit(v: _F, s: bool = False) -> bool:
    return v is not None and (s or (isinstance(v, str) and _clean_url(v) != v))


def _walk(root: _F, pfx: str, *, prot: bool) -> tuple[tuple[str, _F], ...]:
    wk, out = list[tuple[_F, str, bool]]([(root, pfx, False)]), list[tuple[str, _F]]()
    while wk:
        v, path, sec = wk.pop()
        if isinstance(v, Mapping):
            if not prot and not v:
                out.append((path, v))
            for k, x in reversed(tuple(v.items())):
                p, s = f"{path}.{k}", sec or _nk(k) in _HK or _sk(k)
                if prot:
                    if isinstance(x, (Mapping, tuple)) and (x or not s):
                        wk.append((x, p, s))
                    elif _hit(x, s):
                        out.append((p, x))
                elif not s:
                    wk.append((x, p, False)) if isinstance(x, Mapping) else out.append((p, x))
        elif prot and isinstance(v, tuple):
            wk.extend((v[i], f"{path}[{i}]", sec) for i in range(len(v) - 1, -1, -1))
        elif not prot or _hit(v, sec):
            out.append((path, v))
    return tuple(out)


def build_review_diff(base_snapshot: _S | None, proposed_snapshot: _S) -> Mapping[str, _F]:
    def _eq(a: object, b: object) -> bool:
        return type(a) is type(b) and a == b

    def _prot(s: _S | None) -> Mapping[str, _F]:
        if s is None:
            return {}
        ps: Final = (("agent_card_params", s.agent_card_params), ("litellm_params", s.litellm_params))
        it: Final = chain.from_iterable(_walk(v, a, prot=True) for a, v in (*ps, ("kill_switch", s.kill_switch)) if v)
        return dict((*it, *((f"static_headers.{k}", v) for k, v in (s.static_headers or {}).items())))

    def _hdr(om: Mapping[str, _F] | None, nm: Mapping[str, _F] | None, *, vals: bool = True) -> _M:
        a, b, ok, nk = om or {}, nm or {}, set(om or {}), set(nm or {})
        d0: Final[Mapping[str, _F]] = {"old": tuple(sorted(ok)), "proposed": tuple(sorted(nk))}
        d: Final[Mapping[str, _F]] = {**d0, "added": tuple(sorted(nk - ok)), "removed": tuple(sorted(ok - nk))}
        return _MP({**d, "changed": tuple(sorted(k for k in (ok & nk) if not _eq(a[k], b[k])))} if vals else d)

    def _pl(p: Mapping[str, _F] | None) -> Mapping[str, _F]:
        ms: Final = ("agent_card_params", "litellm_params", "kill_switch")
        it: Final = ((k, v) for k, v in (p or {}).items() if k != "static_headers")
        g: Final = (_walk(v, k, prot=False) if k in ms and isinstance(v, Mapping) else ((k, v),) for k, v in it)
        return dict(chain.from_iterable(g))

    bs, ps = base_snapshot, proposed_snapshot
    op, np = (None if bs is None else present_snapshot(bs, "reviewer")), present_snapshot(ps, "reviewer")
    opl, npl = _pl(op), _pl(np)
    ck: Final = [k for k in sorted(set(opl) | set(npl)) if (k in opl) != (k in npl) or not _eq(opl.get(k), npl.get(k))]
    cpub: Final = _MP({k: _MP({"old": opl.get(k), "proposed": npl.get(k)}) for k in ck})
    od, nd = (dict[str, str]() if bs is None else _snap_dests(bs)), _snap_dests(ps)

    def _de(k: str) -> _M:
        a, b = od.get(k), nd.get(k)
        return _MP({"old": a and _clean_url(a, True), "proposed": b and _clean_url(b, True), "changed": a != b})

    dests: Final = _MP({k: _de(k) for k in sorted(od.keys() | nd.keys())})
    oeh, neh = ({h: "" for h in (bs.extra_headers or ())} if bs else None), {h: "" for h in (ps.extra_headers or ())}
    sh_d, eh_d = _hdr(bs.static_headers if bs else None, ps.static_headers), _hdr(oeh, neh, vals=False)
    olp: Final = v if bs and isinstance((v := (bs.litellm_params or {}).get("extra_headers")), Mapping) else None
    lp_d: Final = _hdr(olp, w if isinstance((w := (ps.litellm_params or {}).get("extra_headers")), Mapping) else None)
    hdrs: Final = _MP({"static_headers": sh_d, "extra_headers": eh_d, "litellm_extra_headers": lp_d})
    o, n = _prot(bs), _prot(ps)
    p: Final = [k for k in sorted(o.keys() | n.keys()) if k not in o or k not in n or not _eq(o[k], n[k])]
    pr: Final = tuple(
        _MP({"path": k, "change": "added" if k not in o else "removed" if k not in n else "modified"}) for k in p
    )
    top: Final[Mapping[str, _F]] = {"public_fields": _MP({"old": op, "proposed": np}), "changed_public_fields": cpub}
    return _MP({**top, "destinations": dests, "header_names": hdrs, "protected_changes": pr})


def _rmap(live_m: _M | None, src_m: _M | None, *, keep: frozenset[str]) -> _M | None:
    wk, dn = list[tuple[int, _F, _F, tuple[str, ...]]]([(0, live_m, src_m, ())]), list[tuple[bool, _F]]()
    while wk:
        op, a, b, ks = wk.pop()
        if op == 1:
            res = {k: val for k, (ok, val) in zip(ks, tuple(dn.pop() for _ in ks), strict=True) if ok}
            dn.append((True, _MP(res)) if (res or b is not None) else (False, None))
        elif op:
            dn.append((True, tuple(dn.pop()[1] for _ in range(int(str(a))))) if op == 2 else (bool(ks), a))
        elif isinstance(b, Mapping) or (b is None and isinstance(a, Mapping)):
            lm: Mapping[str, _F] = a if isinstance(a, Mapping) else {}
            sm: Mapping[str, _F] = b if isinstance(b, Mapping) else {}
            ak = tuple(sorted(lm.keys() | sm.keys()))
            wk.append((1, None, b, ak))
            for k in ak:
                if _nk(k) in keep or _sk(k):
                    wk.append((3, lm[k], None, ("1",)) if k in lm else (3, None, None, ()))
                else:
                    nx = (0, lm.get(k) if isinstance(lm.get(k), Mapping) else None, sm.get(k), ())
                    wk.append(nx if (k in sm or isinstance(lm[k], Mapping)) else (3, None, None, ()))
        elif isinstance(b, tuple):
            wk.extend(((2, len(b), None, ()), *((0, None, x, ()) for x in b)))
        else:
            dn.append((b is not None or a is None, b))
    return dn[0][1] if isinstance(dn[0][1], Mapping) else None


def prepare_restore(live_snapshot: _S, source_snapshot: _S, *, destination_validator: _V = None) -> _S | Refused:
    def _prov(m: _M | None) -> str | None:
        cp, md = (m or {}).get("custom_llm_provider"), (m or {}).get("model")
        return cp if isinstance(cp, str) else (md.split("/", 1)[0] if isinstance(md, str) and "/" in md else None)

    def _origin(u: str) -> tuple[str, str, int] | None:
        try:
            p, port = urlparse(u), urlparse(u).port
        except ValueError:
            return None
        if p.scheme in ("http", "https") and p.hostname and (p.username, p.password) == (None, None):
            return (p.scheme.lower(), p.hostname.lower().rstrip("."), port or (443 if p.scheme == "https" else 80))
        return None

    def _lvs(s: _S) -> Mapping[str, _F]:
        ps: Final = (("agent_card_params", s.agent_card_params), ("litellm_params", s.litellm_params))
        return dict(chain.from_iterable(_walk(v, a, prot=True) for a, v in ps if v is not None))

    def _ref(m: str, f: str = "litellm_params") -> Refused:
        return Refused(409, "review_required", m, field=f)

    card: Final = _rmap(live_snapshot.agent_card_params, source_snapshot.agent_card_params, keep=_HK)
    lp: Final = _rmap(live_snapshot.litellm_params, source_snapshot.litellm_params, keep=_PRESERVED_LP)
    restored: Final = replace(live_snapshot, agent_card_params=card, litellm_params=lp)
    live_p, new_p = _lvs(live_snapshot), _lvs(restored)
    bad_p: Final = any(k not in new_p or new_p[k] != v for k, v in live_p.items())
    if bad_p or any(_hit(v) and live_p.get(k) != v for k, v in new_p.items()):
        return _ref("Live protected fields or credentialed URLs require review.")
    live_d, new_d = _snap_dests(live_snapshot), _snap_dests(restored)
    val_on, rh = getattr(litellm, "user_url_validation", True), getattr(litellm, "user_url_allowed_hosts", None)
    lo, hs = {_origin(u) for u in live_d.values()}, bool(restored.static_headers or restored.extra_headers or new_p)
    hosts: Final = _STR_LIST.validate_python(rh) if isinstance(rh, (list, tuple)) else []
    msg: Final = "Incompatible destination for live credentials or headers."
    for f, url, old_url in ((k, u, live_d.get(k)) for k, u in new_d.items() if u != live_d.get(k)):
        if (orig := _origin(url)) is None:
            return _ref("Restored destination URL is invalid.", f)
        if val_on and not is_url_destination_allowed_by_host(url, hosts) and _bad_host(orig[1]):
            return _ref("Restored destination address is not allowed.", f)
        if destination_validator is not None and (err := destination_validator(url)) is not None:
            return _ref(err, f)
        if hs and ((orig != _origin(old_url)) if old_url is not None else (not lo or orig not in lo)):
            return _ref(msg, f)
    no, pd = {_origin(u) for u in new_d.values()}, _prov(live_snapshot.litellm_params) != _prov(restored.litellm_params)
    if hs and (pd or any(rk not in new_d and (not no or no != {_origin(ru)}) for rk, ru in live_d.items())):
        return _ref(msg)
    return check_proposal_size(restored) or restored
