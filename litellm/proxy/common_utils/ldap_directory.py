import importlib
import ssl
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from threading import Event
from types import MappingProxyType
from typing import Final, Protocol, TypeAlias, TypeVar, runtime_checkable
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, StrictStr, TypeAdapter

from litellm._logging import verbose_proxy_logger
from litellm.secret_managers.main import get_secret_str
from litellm.types.proxy.ldap_sync import LDAPSyncSettings

_ITEMS: Final = TypeAdapter(Iterable[object])
_STRINGS: Final = TypeAdapter(tuple[StrictStr, ...])
_ReadT = TypeVar("_ReadT")
_GROUP_CLASSES: Final = frozenset({"group", "groupofnames", "groupofuniquenames", "posixgroup"})
_PERSON_CLASSES: Final = frozenset({"person", "organizationalperson", "inetorgperson", "user", "posixaccount"})


@dataclass(frozen=True, slots=True)
class DirectoryGroup:
    team_id: str
    name: str
    identities: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DirectoryError:
    reason: str
    group_dn: str | None = None


@dataclass(frozen=True, slots=True)
class SharedIdentities:
    """``shared`` are also carried by an account that is not disabled. ``unanswered`` could not be looked up."""

    shared: frozenset[str]
    unanswered: frozenset[str]


DirectoryResult: TypeAlias = tuple[DirectoryGroup | DirectoryError, ...] | DirectoryError


class _Entry(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: str
    dn: str = ""
    attributes: Mapping[str, object] = {}


_ENTRIES: Final = TypeAdapter(tuple[_Entry, ...])


class _PagedSearch(Protocol):
    def paged_search(
        self,
        *,
        search_base: str,
        search_filter: str,
        search_scope: str,
        attributes: Sequence[str],
        paged_size: int,
        time_limit: int,
        generator: bool,
    ) -> object: ...


class _Extensions(Protocol):
    @property
    def standard(self) -> _PagedSearch: ...


class LDAPConnection(Protocol):
    @property
    def result(self) -> Mapping[str, object]: ...

    @property
    def response(self) -> object: ...

    @property
    def extend(self) -> _Extensions: ...

    def open(self) -> object: ...
    def start_tls(self) -> bool: ...
    def bind(self) -> bool: ...
    def unbind(self) -> bool: ...
    def search(
        self,
        *,
        search_base: str,
        search_filter: str,
        search_scope: str,
        attributes: Sequence[str],
        time_limit: int,
    ) -> bool: ...


@runtime_checkable
class _LDAPLibrary(Protocol):
    def Tls(self, *, validate: ssl.VerifyMode, ca_certs_file: str | None) -> object: ...
    def Server(self, host: str, *, port: int, use_ssl: bool, tls: object, connect_timeout: int) -> object: ...
    def Connection(
        self,
        server: object,
        *,
        user: str | None,
        password: str | None,
        authentication: str,
        auto_referrals: bool,
        auto_range: bool,
        raise_exceptions: bool,
        receive_timeout: int,
        check_names: bool,
        return_empty_attributes: bool,
    ) -> LDAPConnection: ...


def _secret(value: str | None) -> str | None:
    if value is None or not value.startswith("os.environ/"):
        return value
    resolved: Final = get_secret_str(value)
    if resolved is None:
        raise ValueError("An LDAP bind credential environment variable is missing")
    return resolved


def open_ldap_connection(settings: LDAPSyncSettings) -> LDAPConnection:
    library: Final = importlib.import_module("ldap3")
    if not isinstance(library, _LDAPLibrary):
        raise TypeError("ldap3 does not expose the required LDAP constructors")
    parsed: Final = urlsplit(settings.server_url)
    tls: Final = library.Tls(validate=ssl.CERT_REQUIRED, ca_certs_file=settings.ca_cert_path)
    server: Final = library.Server(
        parsed.hostname or "",
        port=parsed.port or (636 if parsed.scheme == "ldaps" else 389),
        use_ssl=parsed.scheme == "ldaps",
        tls=tls,
        connect_timeout=settings.timeout_seconds,
    )
    return library.Connection(
        server,
        user=_secret(settings.bind_dn),
        password=_secret(settings.bind_password.get_secret_value()) if settings.bind_password is not None else None,
        authentication="SIMPLE" if settings.bind_dn else "ANONYMOUS",
        auto_referrals=False,
        auto_range=False,
        raise_exceptions=True,
        receive_timeout=settings.timeout_seconds,
        check_names=False,
        return_empty_attributes=True,
    )


def _values(entry: _Entry, attribute: str) -> tuple[str, ...]:
    value: Final = next((value for key, value in entry.attributes.items() if key.lower() == attribute.lower()), ())
    return (value,) if isinstance(value, str) else _STRINGS.validate_python(value)


def _one(entry: _Entry, attribute: str) -> str | None:
    values: Final = _values(entry, attribute)
    return values[0] if len(values) == 1 and values[0].strip() else None


def _entries(raw: object) -> tuple[_Entry, ...] | DirectoryError:
    entries: Final = _ENTRIES.validate_python(raw)
    if any(entry.type != "searchResEntry" for entry in entries):
        return DirectoryError("LDAP search returned a referral or incomplete entry")
    return entries


def _escape_filter(value: str) -> str:
    return "".join(
        {"\\": r"\5c", "*": r"\2a", "(": r"\28", ")": r"\29", "\x00": r"\00"}.get(char, char) for char in value
    )


def _check_cancelled(stop: Event) -> None:
    if stop.is_set():
        raise InterruptedError("LDAP sync cancelled")


def _checked_items(raw: object, stop: Event) -> Iterable[object]:
    items: Final = iter(_ITEMS.validate_python(raw))
    while True:
        _check_cancelled(stop)
        try:
            yield next(items)
        except StopIteration:
            return


def _resolve_member(
    connection: LDAPConnection, settings: LDAPSyncSettings, value: str, stop: Event
) -> str | DirectoryError:
    from ldap3.core.exceptions import LDAPNoSuchObjectResult

    _check_cancelled(stop)
    usernames: Final = settings.member_attribute.lower() == "memberuid"
    try:
        _ = connection.search(
            search_base=settings.user_search_base if usernames else value,
            search_filter=f"({settings.member_lookup_attribute}={_escape_filter(value)})"
            if usernames
            else "(objectClass=*)",
            search_scope="SUBTREE" if usernames else "BASE",
            attributes=(settings.user_match_attribute, "objectClass"),
            time_limit=settings.timeout_seconds,
        )
    except LDAPNoSuchObjectResult:
        if usernames:
            raise
        return DirectoryError("LDAP member entry does not exist")
    if connection.result.get("result") != 0:
        return DirectoryError("LDAP member lookup did not complete successfully")
    entries: Final = _entries(connection.response)
    if isinstance(entries, DirectoryError):
        return entries
    if len(entries) != 1:
        return DirectoryError("LDAP member lookup was missing or ambiguous")
    entry: Final = entries[0]
    object_classes: Final = frozenset(value.lower() for value in _values(entry, "objectClass"))
    if object_classes & _GROUP_CLASSES or not object_classes & _PERSON_CLASSES:
        return DirectoryError("LDAP member is not a user entry")
    identity: Final = _one(entry, settings.user_match_attribute)
    return identity if identity is not None else DirectoryError("LDAP member identity is missing or multivalued")


def _group_header(settings: LDAPSyncSettings, entry: _Entry) -> tuple[str, str] | DirectoryError:
    team_id: Final = _one(entry, settings.group_id_attribute)
    name: Final = _one(entry, settings.group_name_attribute)
    if team_id is None or name is None:
        return DirectoryError("LDAP group ID or name is missing or multivalued", entry.dn)
    if any(";range=" in key.lower() for key in entry.attributes):
        return DirectoryError("LDAP ranged membership responses are not supported", entry.dn)
    return team_id, name


def _member_values(settings: LDAPSyncSettings, entries: Iterable[_Entry]) -> Iterator[str]:
    for entry in entries:
        if not isinstance(_group_header(settings, entry), DirectoryError):
            yield from _values(entry, settings.member_attribute)


def _read_group(
    settings: LDAPSyncSettings, entry: _Entry, members: Mapping[str, str | DirectoryError]
) -> DirectoryGroup | DirectoryError:
    header: Final = _group_header(settings, entry)
    if isinstance(header, DirectoryError):
        return header
    team_id, name = header
    identities: Final = tuple(members[value] for value in _values(entry, settings.member_attribute))
    error: Final = next((identity for identity in identities if isinstance(identity, DirectoryError)), None)
    if error is not None:
        return DirectoryError(error.reason, entry.dn)
    return DirectoryGroup(team_id, name, tuple(identity for identity in identities if isinstance(identity, str)))


def _read_groups(client: LDAPConnection, settings: LDAPSyncSettings, cancellation: Event) -> DirectoryResult:
    raw: Final = client.extend.standard.paged_search(
        search_base=settings.group_search_base,
        search_filter=settings.group_filter,
        search_scope="SUBTREE",
        attributes=(settings.group_id_attribute, settings.group_name_attribute, settings.member_attribute),
        paged_size=500,
        time_limit=settings.timeout_seconds,
        generator=True,
    )
    items: Final = tuple(_checked_items(raw, cancellation))
    _check_cancelled(cancellation)
    if client.result.get("result") != 0:
        return DirectoryError("LDAP group search did not complete successfully")
    entries: Final = _entries(items)
    if isinstance(entries, DirectoryError):
        return entries
    group_ids: Final = tuple(
        group_id for entry in entries if (group_id := _one(entry, settings.group_id_attribute)) is not None
    )
    if len(group_ids) != len(frozenset(group_ids)):
        return DirectoryError("LDAP group IDs are not unique within the selected groups")
    members: Final = MappingProxyType(
        {
            value: _resolve_member(client, settings, value, cancellation)
            for value in dict.fromkeys(_member_values(settings, entries))
        }
    )
    groups: Final = tuple(_read_group(settings, entry, members) for entry in entries)
    _check_cancelled(cancellation)
    return groups


def _read_disabled_identities(
    client: LDAPConnection, settings: LDAPSyncSettings, cancellation: Event
) -> frozenset[str] | DirectoryError:
    if settings.disabled_user_filter is None:
        return frozenset()
    raw: Final = client.extend.standard.paged_search(
        search_base=settings.user_search_base,
        search_filter=settings.disabled_user_filter,
        search_scope="SUBTREE",
        attributes=(settings.user_match_attribute, "objectClass"),
        paged_size=500,
        time_limit=settings.timeout_seconds,
        generator=True,
    )
    items: Final = tuple(_checked_items(raw, cancellation))
    _check_cancelled(cancellation)
    if client.result.get("result") != 0:
        return DirectoryError("LDAP disabled user search did not complete successfully")
    entries: Final = _entries(items)
    if isinstance(entries, DirectoryError):
        return entries
    people: Final = tuple(
        entry
        for entry in entries
        if frozenset(value.lower() for value in _values(entry, "objectClass")) & _PERSON_CLASSES
    )
    identities: Final = tuple((entry, _one(entry, settings.user_match_attribute)) for entry in people)
    for entry, identity in identities:
        if identity is None:
            verbose_proxy_logger.warning(
                "LDAP sync cannot match disabled user_dn=%s: %s is missing or multivalued",
                entry.dn,
                settings.user_match_attribute,
            )
    return frozenset(identity for _, identity in identities if identity is not None)


def normalized_identity(identity: str, settings: LDAPSyncSettings) -> str:
    """Emails match LiteLLM users without regard to case. ``user_id`` and ``sso_user_id`` match exactly."""
    return identity.casefold() if settings.litellm_match_field == "user_email" else identity


def _is_user_carrying(entry: _Entry, identity: str, settings: LDAPSyncSettings) -> bool:
    """The directory already matched ``identity`` its own way, which is how emails match. Other fields match exactly."""
    if not frozenset(value.lower() for value in _values(entry, "objectClass")) & _PERSON_CLASSES:
        return False
    return settings.litellm_match_field == "user_email" or identity in _values(entry, settings.user_match_attribute)


def _user_dns(
    client: LDAPConnection, settings: LDAPSyncSettings, cancellation: Event, search_filter: str, identity: str
) -> frozenset[str] | DirectoryError:
    raw: Final = client.extend.standard.paged_search(
        search_base=settings.user_search_base,
        search_filter=search_filter,
        search_scope="SUBTREE",
        attributes=(settings.user_match_attribute, "objectClass"),
        paged_size=500,
        time_limit=settings.timeout_seconds,
        generator=True,
    )
    items: Final = tuple(_checked_items(raw, cancellation))
    _check_cancelled(cancellation)
    if client.result.get("result") != 0:
        return DirectoryError("LDAP shared identity search did not complete successfully")
    entries: Final = _entries(items)
    if isinstance(entries, DirectoryError):
        return entries
    return frozenset(entry.dn for entry in entries if _is_user_carrying(entry, identity, settings))


def _is_shared(
    client: LDAPConnection, settings: LDAPSyncSettings, cancellation: Event, identity: str
) -> bool | DirectoryError:
    """Whether a user entry ``disabled_user_filter`` does not select carries ``identity``.

    Both searches select entries, so an account the filter cannot be evaluated on still counts as not disabled."""
    carried: Final = f"({settings.user_match_attribute}={_escape_filter(identity)})"
    everyone: Final = _user_dns(client, settings, cancellation, carried, identity)
    if isinstance(everyone, DirectoryError):
        return everyone
    disabled: Final = _user_dns(
        client, settings, cancellation, f"(&{carried}{settings.disabled_user_filter})", identity
    )
    if isinstance(disabled, DirectoryError):
        return disabled
    return bool(everyone - disabled)


def _read_shared_identities(
    identities: Sequence[str], client: LDAPConnection, settings: LDAPSyncSettings, cancellation: Event
) -> SharedIdentities:
    if settings.disabled_user_filter is None:
        return SharedIdentities(shared=frozenset(), unanswered=frozenset())
    outcomes: Final = tuple((identity, _is_shared(client, settings, cancellation, identity)) for identity in identities)
    # One identity the directory cannot answer for must not keep the others from being deactivated.
    return SharedIdentities(
        shared=frozenset(identity for identity, outcome in outcomes if outcome is True),
        unanswered=frozenset(identity for identity, outcome in outcomes if isinstance(outcome, DirectoryError)),
    )


def _read(
    reader: Callable[[LDAPConnection, LDAPSyncSettings, Event], _ReadT | DirectoryError],
    settings: LDAPSyncSettings,
    connection: LDAPConnection | None,
    stop: Event | None,
) -> _ReadT | DirectoryError:
    cancellation: Final = stop if stop is not None else Event()
    try:
        _check_cancelled(cancellation)
        client: Final = connection if connection is not None else open_ldap_connection(settings)
        try:
            _ = client.open()
            _check_cancelled(cancellation)
            if settings.start_tls and urlsplit(settings.server_url).scheme == "ldap" and not client.start_tls():
                return DirectoryError("LDAP TLS negotiation failed")
            _check_cancelled(cancellation)
            if not client.bind():
                return DirectoryError("LDAP bind failed")
            _check_cancelled(cancellation)
            return reader(client, settings, cancellation)
        finally:
            _ = client.unbind()
    except Exception as exc:  # noqa: BLE001  # SDK errors must abort safely without exposing bind credentials
        return DirectoryError(f"LDAP read failed ({type(exc).__name__})")


def read_directory(
    settings: LDAPSyncSettings, connection: LDAPConnection | None = None, stop: Event | None = None
) -> DirectoryResult:
    return _read(_read_groups, settings, connection, stop)


def read_disabled_identities(
    settings: LDAPSyncSettings, connection: LDAPConnection | None = None, stop: Event | None = None
) -> frozenset[str] | DirectoryError:
    """The ``user_match_attribute`` of every user entry ``disabled_user_filter`` selects under ``user_search_base``."""
    return _read(_read_disabled_identities, settings, connection, stop)


def read_shared_identities(
    settings: LDAPSyncSettings,
    connection: LDAPConnection | None = None,
    stop: Event | None = None,
    *,
    identities: Sequence[str],
) -> SharedIdentities | DirectoryError:
    """Which of ``identities`` a user entry ``disabled_user_filter`` does not select also carries.

    A rehired person's old disabled entry can keep the email of their new account, which must stay active."""
    return _read(partial(_read_shared_identities, identities), settings, connection, stop)
