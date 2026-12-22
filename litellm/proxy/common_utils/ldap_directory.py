import importlib
import re
import ssl
import unicodedata
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import accumulate, chain, groupby, repeat
from threading import Event
from types import MappingProxyType
from typing import Final, Protocol, TypeAlias, TypeVar, runtime_checkable
from urllib.parse import unquote, urlsplit

from pydantic import BaseModel, ConfigDict, StrictStr, TypeAdapter

from litellm._logging import verbose_proxy_logger
from litellm.secret_managers.main import get_secret_str
from litellm.types.proxy.ldap_sync import LDAPSyncSettings

_ITEMS: Final = TypeAdapter(Iterable[object])
_STRINGS: Final = TypeAdapter(tuple[StrictStr, ...])
_GROUP_CLASSES: Final = frozenset({"group", "groupofnames", "groupofuniquenames", "posixgroup"})
_PERSON_CLASSES: Final = frozenset({"person", "organizationalperson", "inetorgperson", "user", "posixaccount"})
_NON_ACCOUNT_CLASSES: Final = frozenset({"computer", "contact"})
_PAGE_SIZE: Final = 500
_VALUES_PER_FILTER: Final = 100
_DN_AVA: Final = re.compile(
    r" *(?P<type>[A-Za-z][A-Za-z0-9-]*|[0-9]+(?:\.[0-9]+)*) *="
    r"(?P<value>(?:\\[0-9A-Fa-f]{2}|\\[ \"#+,;<=>\\]|[^\\\",+;<>\x00])*)(?P<separator>[,+]|\Z)"
)
_DN_VALUE_PART: Final = re.compile(r"\\[0-9A-Fa-f]{2}|\\.|.", re.DOTALL)
_RANGE: Final = re.compile(r"range=([0-9]+)-([0-9]+|\*)", re.IGNORECASE)
_T = TypeVar("_T")

DnKey: TypeAlias = tuple[tuple[tuple[str, str], ...], ...]


@dataclass(frozen=True, slots=True)
class DirectoryUser:
    identity: str
    dn: str
    user_id: str | None = None
    user_email: str | None = None
    provisionable: bool = True


@dataclass(frozen=True, slots=True)
class DirectoryGroup:
    team_id: str
    name: str
    users: tuple[DirectoryUser, ...]
    group_dn: str
    ignored_members: tuple[str, ...] = ()

    @property
    def identities(self) -> tuple[str, ...]:
        return tuple(user.identity for user in self.users)


@dataclass(frozen=True, slots=True)
class DirectoryError:
    reason: str
    group_dn: str | None = None


@dataclass(frozen=True, slots=True)
class _Dn:
    key: DnKey
    term: str


@dataclass(frozen=True, slots=True)
class _Subgroup:
    key: DnKey


@dataclass(frozen=True, slots=True)
class _Chunk:
    values: tuple[str, ...]
    next_low: int | None


@dataclass(frozen=True, slots=True)
class _Ignored:
    value: str


_Member: TypeAlias = DirectoryUser | _Subgroup | DirectoryError | None
_Members: TypeAlias = tuple[str, ...] | DirectoryError
_Outcomes: TypeAlias = tuple[DirectoryUser | DirectoryError | _Ignored, ...]
_INCOMPLETE_RANGE: Final = DirectoryError("LDAP ranged membership read was incomplete")
_REFERRED: Final = DirectoryError("LDAP member entry is in a referred partition")
_AMBIGUOUS: Final = DirectoryError("LDAP member lookup was ambiguous")
_MEMBER_SEARCH_FAILED: Final = "LDAP member search did not complete successfully"
_FAILED_SEARCH: Final = DirectoryError(_MEMBER_SEARCH_FAILED)
_MEMBER_READ_FAILED: Final = DirectoryError("LDAP member read did not complete successfully")
_CONNECTION_LOST: Final = DirectoryError("LDAP lookup lost its connection")


class _Entry(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: str
    dn: str = ""
    attributes: Mapping[str, object] = {}
    uri: tuple[str, ...] = ()


_ENTRIES: Final = TypeAdapter(tuple[_Entry, ...])


@dataclass(frozen=True, slots=True)
class SelectedGroup:
    dn: str
    entry: _Entry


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
    # ldap3 2.9.1 raises KeyError on a ranged attribute read when it pads missing attributes with empty lists.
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
        return_empty_attributes=False,
    )


def _strings(value: object) -> tuple[str, ...]:
    if value is None:
        return ()
    return (value,) if isinstance(value, str) else _STRINGS.validate_python(value)


def _values(entry: _Entry, attribute: str) -> tuple[str, ...]:
    return _strings(next((value for key, value in entry.attributes.items() if key.lower() == attribute.lower()), ()))


def _every_value(entry: _Entry) -> tuple[str, ...]:
    return tuple(chain.from_iterable(_strings(value) for value in entry.attributes.values()))


def _fold(value: str) -> str:
    lowered: Final = "".join(char.lower() for char in unicodedata.normalize("NFKC", value))
    return " ".join(part for part in lowered.split(" ") if part)


def _one(entry: _Entry, attribute: str) -> str | None:
    values: Final = _values(entry, attribute)
    return values[0] if len(values) == 1 and values[0].strip() else None


def _without_referrals(items: tuple[_Entry, ...] | DirectoryError) -> tuple[_Entry, ...] | DirectoryError:
    if isinstance(items, DirectoryError) or all(item.type == "searchResEntry" for item in items):
        return items
    return DirectoryError("LDAP search returned a referral or incomplete entry")


def _skipping_references(items: tuple[_Entry, ...] | DirectoryError) -> tuple[_Entry, ...] | DirectoryError:
    if isinstance(items, DirectoryError):
        return items
    return _without_referrals(tuple(item for item in items if item.type != "searchResRef"))


def _entries(raw: object) -> tuple[_Entry, ...] | DirectoryError:
    return _without_referrals(_ENTRIES.validate_python(raw))


def _escape_filter(value: str) -> str:
    return "".join(
        {"\\": r"\5c", "*": r"\2a", "(": r"\28", ")": r"\29", "\x00": r"\00"}.get(char, char) for char in value
    )


def _any_of(terms: Iterable[str]) -> str:
    return f"(|{''.join(terms)})"


_PERSON_FILTER: Final = _any_of(f"(objectClass={name})" for name in sorted(_PERSON_CLASSES))
_GROUP_FILTER: Final = _any_of(f"(objectClass={name})" for name in sorted(_GROUP_CLASSES))


def _batches(items: Sequence[_T]) -> Iterator[Sequence[_T]]:
    return (items[start : start + _VALUES_PER_FILTER] for start in range(0, len(items), _VALUES_PER_FILTER))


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


def _dn_value(raw: str) -> str | None:
    parts: Final = tuple(part.group(0) for part in _DN_VALUE_PART.finditer(raw))
    first: Final = next((index for index, part in enumerate(parts) if part != " "), len(parts))
    last: Final = max((index + 1 for index, part in enumerate(parts) if part != " "), default=first)
    kept: Final = parts[first:last]
    if kept[:1] == ("#",):
        return None
    try:
        return b"".join(bytes.fromhex(part[1:]) if len(part) == 3 else part[-1].encode() for part in kept).decode()
    except UnicodeDecodeError:
        return None


def _parse_dn(dn: str) -> _Dn | None:
    avas: Final = tuple(_DN_AVA.finditer(dn))
    if "".join(ava.group(0) for ava in avas) != dn or (avas and avas[-1]["separator"]):
        return None
    values: Final = tuple(unescaped for ava in avas if (unescaped := _dn_value(ava["value"])) is not None)
    if len(values) != len(avas):
        return None
    normalized: Final = tuple((ava["type"].lower(), _fold(value)) for ava, value in zip(avas, values))
    ends: Final = tuple(index + 1 for index, ava in enumerate(avas) if ava["separator"] != "+")
    return _Dn(
        tuple(tuple(sorted(normalized[start:end])) for start, end in zip((0, *ends), ends)),
        f"({avas[0]['type']}={_escape_filter(values[0])})" if avas else "",
    )


def _under(key: DnKey, base: DnKey) -> bool:
    return len(key) >= len(base) and key[len(key) - len(base) :] == base


def _search_pages(
    client: LDAPConnection,
    settings: LDAPSyncSettings,
    base: str,
    search_filter: str,
    attributes: Sequence[str],
    stop: Event,
    failure: str,
) -> tuple[_Entry, ...] | DirectoryError:
    raw: Final = client.extend.standard.paged_search(
        search_base=base,
        search_filter=search_filter,
        search_scope="SUBTREE",
        attributes=attributes,
        paged_size=_PAGE_SIZE,
        time_limit=settings.timeout_seconds,
        generator=True,
    )
    items: Final = tuple(_checked_items(raw, stop))
    _check_cancelled(stop)
    if client.result.get("result") != 0:
        return DirectoryError(failure)
    return _ENTRIES.validate_python(items)


def _search_members(
    client: LDAPConnection,
    settings: LDAPSyncSettings,
    base: str,
    search_filter: str,
    attributes: Sequence[str],
    stop: Event,
) -> tuple[_Entry, ...] | DirectoryError:
    from ldap3.core.exceptions import LDAPCommunicationError, LDAPOperationResult

    try:
        return _search_pages(client, settings, base, search_filter, attributes, stop, _MEMBER_SEARCH_FAILED)
    except LDAPOperationResult:
        return _FAILED_SEARCH
    except LDAPCommunicationError:
        return _CONNECTION_LOST


def _referred_dn(uri: str, base: DnKey | None) -> DnKey | None:
    referred: Final = _parse_dn(unquote(urlsplit(uri).path).removeprefix("/"))
    if base is None or referred is None or not _under(referred.key, base):
        return None
    return referred.key


def _in_referral(key: DnKey, referred: Sequence[DnKey | None]) -> bool:
    return any(base is None or _under(key, base) for base in referred)


def _lookup_batch(
    client: LDAPConnection,
    settings: LDAPSyncSettings,
    base: str,
    object_filter: str,
    batch: Sequence[_Dn],
    attributes: Sequence[str],
    stop: Event,
) -> tuple[tuple[DnKey, _Entry | DirectoryError], ...]:
    items: Final = _search_members(
        client, settings, base, f"(&{object_filter}{_any_of(dn.term for dn in batch)})", attributes, stop
    )
    if isinstance(items, DirectoryError):
        return tuple((dn.key, items) for dn in batch)
    wanted: Final = frozenset(dn.key for dn in batch)
    found: Final = tuple(
        (parsed.key, item)
        for item in items
        if item.type == "searchResEntry" and (parsed := _parse_dn(item.dn)) is not None and parsed.key in wanted
    )
    returned: Final = frozenset(key for key, _ in found)
    search_base: Final = _parse_dn(base)
    base_key: Final = search_base.key if search_base is not None else None
    referred: Final = tuple(_referred_dn(uri, base_key) for uri in chain.from_iterable(item.uri for item in items))
    return (*found, *((dn.key, _REFERRED) for dn in batch if dn.key not in returned and _in_referral(dn.key, referred)))


def _settled(results: Sequence[_Entry | DirectoryError]) -> _Entry | DirectoryError:
    failure: Final = next(
        (result for result in results if isinstance(result, DirectoryError) and result != _REFERRED), None
    )
    if failure is not None:
        return failure
    entries: Final = tuple(result for result in results if isinstance(result, _Entry))
    if len(frozenset(entry.dn for entry in entries)) > 1:
        return _AMBIGUOUS
    return entries[0] if entries else _REFERRED


def _lookup(
    client: LDAPConnection,
    settings: LDAPSyncSettings,
    base: str,
    object_filter: str,
    dns: Sequence[_Dn],
    attributes: Sequence[str],
    stop: Event,
) -> Mapping[DnKey, _Entry | DirectoryError]:
    results: Final = sorted(
        chain.from_iterable(
            _lookup_batch(client, settings, base, object_filter, batch, attributes, stop) for batch in _batches(dns)
        ),
        key=lambda result: result[0],
    )
    return MappingProxyType(
        {
            key: _settled(tuple(result for _, result in group))
            for key, group in groupby(results, key=lambda result: result[0])
        }
    )


def _read_entry(
    client: LDAPConnection, settings: LDAPSyncSettings, dn: str, search_filter: str, stop: Event
) -> _Entry | DirectoryError | None:
    from ldap3.core.exceptions import LDAPCommunicationError, LDAPNoSuchObjectResult, LDAPOperationResult

    _check_cancelled(stop)
    try:
        _ = client.search(
            search_base=dn,
            search_filter=search_filter,
            search_scope="BASE",
            attributes=_user_attributes(settings),
            time_limit=settings.timeout_seconds,
        )
    except LDAPNoSuchObjectResult:
        return None
    except LDAPOperationResult:
        return _MEMBER_READ_FAILED
    except LDAPCommunicationError:
        return _CONNECTION_LOST
    if client.result.get("result") != 0:
        return _MEMBER_READ_FAILED
    entries: Final = _entries(client.response)
    if isinstance(entries, DirectoryError):
        return entries
    return entries[0] if entries else None


def _read_member(
    client: LDAPConnection, settings: LDAPSyncSettings, dn: str, stop: Event
) -> _Entry | DirectoryError | None:
    read: Final = _read_entry(client, settings, dn, "(objectClass=*)", stop)
    if not isinstance(read, _Entry) or _is_person(read):
        return read
    return _read_entry(client, settings, dn, _PERSON_FILTER, stop)


def _settled_reads(reads: Sequence[_Entry | DirectoryError | None]) -> _Entry | DirectoryError | None:
    failure: Final = next((read for read in reads if isinstance(read, DirectoryError)), None)
    if failure is not None:
        return failure
    entries: Final = tuple(read for read in reads if isinstance(read, _Entry))
    if len(frozenset(entry.dn for entry in entries)) > 1:
        return _AMBIGUOUS
    return entries[0] if entries else None


def _read_members(
    client: LDAPConnection, settings: LDAPSyncSettings, missed: Sequence[tuple[DnKey, str]], stop: Event
) -> Mapping[DnKey, _Entry | DirectoryError | None]:
    def reads() -> Iterator[tuple[DnKey, _Entry | DirectoryError | None]]:
        for key, dn in missed:
            yield key, (read := _read_member(client, settings, dn, stop))
            if isinstance(read, DirectoryError):
                return

    return MappingProxyType(
        {
            key: _settled_reads(tuple(read for _, read in group))
            for key, group in groupby(reads(), key=lambda read: read[0])
        }
    )


def _member_options(settings: LDAPSyncSettings, entry: _Entry) -> tuple[tuple[str, object], ...]:
    prefix: Final = f"{settings.member_attribute.lower()};"
    return tuple(
        (key[len(prefix) :], value) for key, value in entry.attributes.items() if key.lower().startswith(prefix)
    )


def _chunk(settings: LDAPSyncSettings, entry: _Entry, low: int) -> _Chunk | DirectoryError:
    options: Final = _member_options(settings, entry)
    found: Final = _RANGE.fullmatch(options[0][0]) if len(options) == 1 else None
    if found is None or int(found[1]) != low or _values(entry, settings.member_attribute):
        return _INCOMPLETE_RANGE
    if found[2] == "*":
        return _Chunk(_strings(options[0][1]), None)
    high: Final = int(found[2])
    return _Chunk(_strings(options[0][1]), high + 1) if high >= low else _INCOMPLETE_RANGE


def _read_chunk(
    client: LDAPConnection, settings: LDAPSyncSettings, dn: str, low: int, stop: Event
) -> _Chunk | DirectoryError:
    from ldap3.core.exceptions import LDAPCommunicationError, LDAPOperationResult

    _check_cancelled(stop)
    try:
        _ = client.search(
            search_base=dn,
            search_filter="(objectClass=*)",
            search_scope="BASE",
            attributes=(f"{settings.member_attribute};range={low}-*",),
            time_limit=settings.timeout_seconds,
        )
    except LDAPOperationResult:
        return _INCOMPLETE_RANGE
    except LDAPCommunicationError:
        return _CONNECTION_LOST
    entries: Final = _entries(client.response) if client.result.get("result") == 0 else _INCOMPLETE_RANGE
    if isinstance(entries, DirectoryError) or len(entries) != 1:
        return _INCOMPLETE_RANGE
    return _chunk(settings, entries[0], low)


def _until_complete(chunks: Iterable[_Chunk | DirectoryError]) -> Iterator[_Chunk | DirectoryError]:
    for chunk in chunks:
        yield chunk
        if isinstance(chunk, DirectoryError) or chunk.next_low is None:
            return


def _group_members(client: LDAPConnection, settings: LDAPSyncSettings, entry: _Entry, stop: Event) -> _Members:
    if not _member_options(settings, entry):
        return _values(entry, settings.member_attribute)

    def following(previous: _Chunk | DirectoryError, _: None) -> _Chunk | DirectoryError:
        if isinstance(previous, DirectoryError) or previous.next_low is None:
            return previous
        return _read_chunk(client, settings, entry.dn, previous.next_low, stop)

    chunks: Final = tuple(_until_complete(accumulate(repeat(None), following, initial=_chunk(settings, entry, 0))))
    failure: Final = next((chunk for chunk in chunks if isinstance(chunk, DirectoryError)), None)
    if failure is not None:
        return failure
    return tuple(chain.from_iterable(chunk.values for chunk in chunks if isinstance(chunk, _Chunk)))


def _user_attributes(settings: LDAPSyncSettings) -> tuple[str, ...]:
    attributes: Final = (settings.user_match_attribute, settings.user_id_attribute, settings.user_email_attribute)
    return (*(attribute for attribute in attributes if attribute is not None), "objectClass")


def _is_person(entry: _Entry) -> bool:
    return any(value.casefold() in _PERSON_CLASSES for value in _values(entry, "objectClass"))


def _is_computer_or_contact(entry: _Entry) -> bool:
    return any(value.casefold() in _NON_ACCOUNT_CLASSES for value in _values(entry, "objectClass"))


def _optional_one(entry: _Entry, attribute: str | None) -> str | None:
    return _one(entry, attribute) if attribute is not None else None


def _user(settings: LDAPSyncSettings, entry: _Entry) -> DirectoryUser | DirectoryError | None:
    identity: Final = _one(entry, settings.user_match_attribute)
    account: Final = not _is_computer_or_contact(entry)
    if identity is None:
        return DirectoryError("LDAP member identity is missing or multivalued") if account else None
    return DirectoryUser(
        identity,
        entry.dn,
        _optional_one(entry, settings.user_id_attribute),
        _optional_one(entry, settings.user_email_attribute),
        account and bool(_values(entry, "objectClass")),
    )


def _listed(lists: Iterable[_Members]) -> Iterator[str]:
    for members in lists:
        if not isinstance(members, DirectoryError):
            yield from members


def _outcomes(members: _Members, resolved: Mapping[str, _Member]) -> _Outcomes:
    if isinstance(members, DirectoryError):
        return (members,)
    return tuple(
        _Ignored(value) if member is None else member
        for value in members
        if not isinstance(member := resolved[value], _Subgroup)
    )


def _uid_member(settings: LDAPSyncSettings, matches: Sequence[_Entry]) -> _Member:
    accounts: Final = tuple(entry for entry in matches if not _is_computer_or_contact(entry))
    candidates: Final = accounts or tuple(
        entry for entry in matches if _one(entry, settings.user_match_attribute) is not None
    )
    if len(candidates) > 1:
        return _AMBIGUOUS
    return _user(settings, candidates[0]) if candidates else None


def _uid_search(
    client: LDAPConnection,
    settings: LDAPSyncSettings,
    names: Sequence[str],
    object_filter: str,
    attributes: Sequence[str],
    stop: Event,
) -> tuple[_Entry, ...] | DirectoryError:
    lookup: Final = settings.member_lookup_attribute
    return _without_referrals(
        _search_members(
            client,
            settings,
            settings.user_search_base,
            f"(&{object_filter}{_any_of(f'({lookup}={_escape_filter(name)})' for name in names)})",
            attributes,
            stop,
        )
    )


def _lookup_values(
    client: LDAPConnection,
    settings: LDAPSyncSettings,
    names: Sequence[str],
    entries: tuple[_Entry, ...],
    stop: Event,
) -> Mapping[str, tuple[str, ...]] | DirectoryError:
    lookup: Final = settings.member_lookup_attribute
    if all(_values(entry, lookup) for entry in entries):
        return MappingProxyType({entry.dn: _values(entry, lookup) for entry in entries})
    alone: Final = _uid_search(client, settings, names, "(objectClass=*)", (lookup,), stop)
    if isinstance(alone, DirectoryError):
        return alone
    return MappingProxyType({entry.dn: _every_value(entry) for entry in alone})


def _uid_entries(
    client: LDAPConnection, settings: LDAPSyncSettings, names: Sequence[str], stop: Event
) -> tuple[_Entry, ...] | DirectoryError:
    attributes: Final = (*_user_attributes(settings), settings.member_lookup_attribute)
    found: Final = _uid_search(client, settings, names, "(objectClass=*)", attributes, stop)
    if isinstance(found, DirectoryError) or all(_is_person(entry) for entry in found):
        return found
    vetted: Final = _uid_search(client, settings, names, _PERSON_FILTER, ("objectClass",), stop)
    if isinstance(vetted, DirectoryError):
        return vetted
    people: Final = frozenset(entry.dn for entry in vetted)
    return tuple(entry for entry in found if _is_person(entry) or entry.dn in people)


def _uid_alone(client: LDAPConnection, settings: LDAPSyncSettings, name: str, stop: Event) -> _Member:
    entries: Final = _uid_entries(client, settings, (name,), stop)
    return entries if isinstance(entries, DirectoryError) else _uid_member(settings, entries)


def _uid_each(
    client: LDAPConnection, settings: LDAPSyncSettings, names: Sequence[str], stop: Event
) -> Mapping[str, _Member]:
    def resolved() -> Iterator[tuple[str, _Member]]:
        for name in names:
            yield name, (member := _uid_alone(client, settings, name, stop))
            if isinstance(member, DirectoryError):
                return

    found: Final = MappingProxyType(dict(resolved()))
    failure: Final = next((member for member in found.values() if isinstance(member, DirectoryError)), None)
    return found if failure is None else MappingProxyType(dict.fromkeys(names, failure))


def _uid_batch(
    client: LDAPConnection, settings: LDAPSyncSettings, names: Sequence[str], stop: Event, searching: bool
) -> Mapping[str, _Member]:
    if len(names) == 1 or not searching:
        return _uid_each(client, settings, names, stop)
    entries: Final = _uid_entries(client, settings, names, stop)
    if entries == _FAILED_SEARCH:
        return _uid_each(client, settings, names, stop)
    if isinstance(entries, DirectoryError):
        return MappingProxyType(dict.fromkeys(names, entries))
    values: Final = _lookup_values(client, settings, names, entries, stop)
    if values == _FAILED_SEARCH:
        return _uid_each(client, settings, names, stop)
    if isinstance(values, DirectoryError):
        return MappingProxyType(dict.fromkeys(names, values))
    keyed: Final = tuple((frozenset(_fold(value) for value in values.get(entry.dn, ())), entry) for entry in entries)
    matched: Final = MappingProxyType(
        {name: tuple(entry for keys, entry in keyed if _fold(name.strip()) in keys) for name in names}
    )
    claimed: Final = frozenset(entry.dn for entry in chain.from_iterable(matched.values()))
    spellings: Final = tuple(_fold(spelling) for spelling in frozenset(name.strip() for name in names))
    unsettled: Final = any(not values.get(entry.dn) or entry.dn not in claimed for entry in entries)
    if unsettled:
        return _uid_each(client, settings, names, stop)
    return MappingProxyType(
        {
            name: _uid_alone(client, settings, name, stop)
            if spellings.count(_fold(name.strip())) > 1
            else _uid_member(settings, matched[name])
            for name in names
        }
    )


def _uid_outcomes(
    client: LDAPConnection, settings: LDAPSyncSettings, lists: Mapping[str, _Members], stop: Event, searching: bool
) -> Mapping[str, _Outcomes]:
    names: Final = tuple(dict.fromkeys(_listed(lists.values())))
    found: Final = MappingProxyType(
        dict(
            chain.from_iterable(
                _uid_batch(client, settings, batch, stop, searching).items() for batch in _batches(names)
            )
        )
    )
    return MappingProxyType({dn: _outcomes(members, found) for dn, members in lists.items()})


def _dn_member(
    settings: LDAPSyncSettings,
    dn: _Dn | None,
    groups: Mapping[DnKey, _Members],
    users: Mapping[DnKey, _Entry | DirectoryError | None],
    found_groups: Mapping[DnKey, _Entry | DirectoryError],
) -> _Member:
    if dn is None:
        return DirectoryError("LDAP member DN cannot be parsed")
    if dn.key in groups:
        return _Subgroup(dn.key)
    user: Final = users.get(dn.key)
    if isinstance(user, _Entry):
        return _user(settings, user)
    return next((failure for failure in (user, found_groups.get(dn.key)) if isinstance(failure, DirectoryError)), None)


def _needs_entry_read(
    key: DnKey,
    searched: Mapping[DnKey, _Entry | DirectoryError],
    found_group: _Entry | DirectoryError | None,
    searching: bool,
) -> bool:
    if searched.get(key, _FAILED_SEARCH) != _FAILED_SEARCH:
        return False
    return key in searched or not searching or not isinstance(found_group, _Entry)


@dataclass(frozen=True, slots=True)
class _Walk:
    groups: Mapping[DnKey, _Members]
    resolved: Mapping[str, _Member]
    pending: tuple[str, ...]


def _walk_state(groups: Mapping[DnKey, _Members], resolved: Mapping[str, _Member]) -> _Walk:
    pending: Final = tuple(dict.fromkeys(value for value in _listed(groups.values()) if value not in resolved))
    return _Walk(groups, resolved, pending)


def _next_level(
    client: LDAPConnection,
    settings: LDAPSyncSettings,
    bases: tuple[DnKey, DnKey],
    walk: _Walk,
    stop: Event,
    searching: bool,
) -> _Walk:
    groups: Final = walk.groups
    user_base, group_base = bases
    parsed: Final = MappingProxyType({value: _parse_dn(value) for value in walk.pending})
    unknown: Final = tuple(dict.fromkeys(dn for dn in parsed.values() if dn is not None and dn.key not in groups))
    candidates: Final = tuple(dn for dn in unknown if _under(dn.key, user_base))
    searched: Final[Mapping[DnKey, _Entry | DirectoryError]] = (
        _lookup(
            client, settings, settings.user_search_base, _PERSON_FILTER, candidates, _user_attributes(settings), stop
        )
        if searching
        else MappingProxyType({})
    )
    found_groups: Final = _lookup(
        client,
        settings,
        settings.group_search_base,
        _GROUP_FILTER,
        tuple(dn for dn in unknown if _under(dn.key, group_base)),
        (settings.member_attribute, "objectClass"),
        stop,
    )
    unresolved: Final = frozenset(
        dn.key for dn in candidates if _needs_entry_read(dn.key, searched, found_groups.get(dn.key), searching)
    )
    missed: Final = tuple(
        sorted((dn.key, value) for value, dn in parsed.items() if dn is not None and dn.key in unresolved)
    )
    users: Final = MappingProxyType({**searched, **_read_members(client, settings, missed, stop)})
    known: Final = MappingProxyType(
        {
            **groups,
            **{
                key: _group_members(client, settings, entry, stop)
                for key, entry in found_groups.items()
                if isinstance(entry, _Entry) and users.get(key) in (None, _REFERRED)
            },
        }
    )
    level: Final = {value: _dn_member(settings, dn, known, users, found_groups) for value, dn in parsed.items()}
    return _walk_state(known, MappingProxyType({**walk.resolved, **level}))


def _walk(
    client: LDAPConnection,
    settings: LDAPSyncSettings,
    bases: tuple[DnKey, DnKey],
    groups: Mapping[DnKey, _Members],
    stop: Event,
    searching: bool,
) -> _Walk:
    def deeper(walk: _Walk, _: None) -> _Walk:
        return _next_level(client, settings, bases, walk, stop, searching)

    levels: Final = accumulate(repeat(None), deeper, initial=_walk_state(groups, MappingProxyType({})))
    return next(walk for walk in levels if not walk.pending)


def _subgroups(members: _Members, resolved: Mapping[str, _Member]) -> frozenset[DnKey]:
    if isinstance(members, DirectoryError):
        return frozenset()
    return frozenset(member.key for value in members if isinstance(member := resolved[value], _Subgroup))


@dataclass(frozen=True, slots=True)
class _Frontier:
    unseen: frozenset[DnKey]
    seen: frozenset[DnKey]


def _reachable(key: DnKey, groups: Mapping[DnKey, _Members], resolved: Mapping[str, _Member]) -> frozenset[DnKey]:
    def wider(frontier: _Frontier, _: None) -> _Frontier:
        reached: Final = frontier.seen | frontier.unseen
        children: Final = frozenset(
            chain.from_iterable(_subgroups(groups[group], resolved) for group in frontier.unseen)
        )
        return _Frontier(children - reached, reached)

    frontiers: Final = accumulate(repeat(None), wider, initial=_Frontier(frozenset({key}), frozenset()))
    return next(frontier.seen for frontier in frontiers if not frontier.unseen)


def _closure(key: DnKey, groups: Mapping[DnKey, _Members], resolved: Mapping[str, _Member]) -> _Outcomes:
    scope: Final = _reachable(key, groups, resolved)
    return tuple(chain.from_iterable(_outcomes(groups[reached], resolved) for reached in scope))


def _dn_outcomes(
    client: LDAPConnection, settings: LDAPSyncSettings, lists: Mapping[str, _Members], stop: Event, searching: bool
) -> Mapping[str, _Outcomes] | DirectoryError:
    user_base: Final = _parse_dn(settings.user_search_base)
    group_base: Final = _parse_dn(settings.group_search_base)
    if user_base is None or group_base is None:
        return DirectoryError("LDAP search base is not a valid DN")
    selected: Final = MappingProxyType({dn: _parse_dn(dn) for dn in lists})
    walked: Final = _walk(
        client,
        settings,
        (user_base.key, group_base.key),
        MappingProxyType({parsed.key: lists[dn] for dn, parsed in selected.items() if parsed is not None}),
        stop,
        searching,
    )
    return MappingProxyType(
        {
            dn: _closure(parsed.key, walked.groups, walked.resolved)
            if parsed is not None
            else (DirectoryError("LDAP group DN cannot be parsed"),)
            for dn, parsed in selected.items()
        }
    )


def _group_header(settings: LDAPSyncSettings, entry: _Entry) -> tuple[str, str] | DirectoryError:
    team_id: Final = _one(entry, settings.group_id_attribute)
    name: Final = _one(entry, settings.group_name_attribute)
    if team_id is None or name is None:
        return DirectoryError("LDAP group ID or name is missing or multivalued", entry.dn)
    return team_id, name


def _read_group(
    settings: LDAPSyncSettings, entry: _Entry, outcomes: Mapping[str, _Outcomes]
) -> DirectoryGroup | DirectoryError:
    header: Final = _group_header(settings, entry)
    if isinstance(header, DirectoryError):
        return header
    team_id, name = header
    members: Final = outcomes[entry.dn]
    errors: Final = tuple(member for member in members if isinstance(member, DirectoryError))
    lost: Final = next((error for error in errors if error.reason == _CONNECTION_LOST.reason), None)
    error: Final = lost if lost is not None else next(iter(errors), None)
    if error is not None:
        return DirectoryError(error.reason, entry.dn)
    users: Final = frozenset(member for member in members if isinstance(member, DirectoryUser))
    ignored: Final = frozenset(member.value for member in members if isinstance(member, _Ignored))
    return DirectoryGroup(
        team_id, name, tuple(sorted(users, key=lambda user: (user.identity, user.dn))), entry.dn, tuple(sorted(ignored))
    )


def _read_order(settings: LDAPSyncSettings, entry: _Entry) -> tuple[bool, int]:
    return bool(_member_options(settings, entry)), len(_values(entry, settings.member_attribute))


def _select(
    client: LDAPConnection, settings: LDAPSyncSettings, stop: Event
) -> tuple[SelectedGroup | DirectoryError, ...] | DirectoryError:
    selected: Final = _skipping_references(
        _search_pages(
            client,
            settings,
            settings.group_search_base,
            settings.group_filter,
            (settings.group_id_attribute, settings.group_name_attribute, settings.member_attribute),
            stop,
            "LDAP group search did not complete successfully",
        )
    )
    if isinstance(selected, DirectoryError):
        return selected
    group_ids: Final = tuple(
        group_id for entry in selected if (group_id := _one(entry, settings.group_id_attribute)) is not None
    )
    if len(group_ids) != len(frozenset(group_ids)):
        return DirectoryError("LDAP group IDs are not unique within the selected groups")
    unnamed: Final = tuple(
        header for entry in selected if isinstance(header := _group_header(settings, entry), DirectoryError)
    )
    named: Final = (entry for entry in selected if not isinstance(_group_header(settings, entry), DirectoryError))
    readable: Final = tuple(sorted(named, key=lambda entry: _read_order(settings, entry)))
    return (*unnamed, *(SelectedGroup(entry.dn, entry) for entry in readable))


def _read_selected(
    client: LDAPConnection, settings: LDAPSyncSettings, group: SelectedGroup, stop: Event, searching: bool
) -> DirectoryGroup | DirectoryError:
    lists: Final = MappingProxyType({group.dn: _group_members(client, settings, group.entry, stop)})
    outcomes: Final = (
        _uid_outcomes(client, settings, lists, stop, searching)
        if settings.member_attribute.lower() == "memberuid"
        else _dn_outcomes(client, settings, lists, stop, searching)
    )
    if isinstance(outcomes, DirectoryError):
        return outcomes
    read: Final = _read_group(settings, group.entry, outcomes)
    _check_cancelled(stop)
    return read


def _unbind(client: LDAPConnection) -> None:
    from ldap3.core.exceptions import LDAPException

    try:
        _ = client.unbind()
    except LDAPException as exc:
        verbose_proxy_logger.warning("LDAP unbind failed (%s)", type(exc).__name__)


def _with_connection(
    settings: LDAPSyncSettings,
    connect: Callable[[LDAPSyncSettings], LDAPConnection],
    stop: Event,
    action: Callable[[LDAPConnection], _T],
) -> _T | DirectoryError:
    try:
        _check_cancelled(stop)
        client: Final = connect(settings)
        try:
            _ = client.open()
            _check_cancelled(stop)
            if settings.start_tls and urlsplit(settings.server_url).scheme == "ldap" and not client.start_tls():
                return DirectoryError("LDAP TLS negotiation failed")
            _check_cancelled(stop)
            if not client.bind():
                return DirectoryError("LDAP bind failed")
            _check_cancelled(stop)
            return action(client)
        finally:
            _unbind(client)
    except Exception as exc:  # noqa: BLE001  # SDK errors must abort safely without exposing bind credentials
        return DirectoryError(f"LDAP read failed ({type(exc).__name__})")


def select_groups(
    settings: LDAPSyncSettings, connect: Callable[[LDAPSyncSettings], LDAPConnection], stop: Event
) -> tuple[SelectedGroup | DirectoryError, ...] | DirectoryError:
    return _with_connection(settings, connect, stop, lambda client: _select(client, settings, stop))


def read_group(
    settings: LDAPSyncSettings,
    group: SelectedGroup,
    connect: Callable[[LDAPSyncSettings], LDAPConnection],
    stop: Event,
) -> DirectoryGroup | DirectoryError:
    def attempt(searching: bool) -> DirectoryGroup | DirectoryError:
        return _with_connection(
            settings, connect, stop, lambda client: _read_selected(client, settings, group, stop, searching)
        )

    first: Final = attempt(True)
    lost: Final = isinstance(first, DirectoryError) and first.reason == _CONNECTION_LOST.reason
    read: Final = attempt(False) if lost else first
    return DirectoryError(read.reason, group.dn) if isinstance(read, DirectoryError) else read


def _matching_dns(
    client: LDAPConnection, settings: LDAPSyncSettings, required_filter: str, dns: Sequence[str], stop: Event
) -> frozenset[str] | DirectoryError:
    parsed: Final = MappingProxyType({dn: candidate for dn in dns if (candidate := _parse_dn(dn)) is not None})
    matches: Final = _lookup(
        client, settings, settings.user_search_base, required_filter, tuple(parsed.values()), ("objectClass",), stop
    )
    failure: Final = next(
        (match for match in matches.values() if isinstance(match, DirectoryError) and match != _REFERRED), None
    )
    if failure is not None:
        return failure
    return frozenset(dn for dn, user in parsed.items() if isinstance(matches.get(user.key), _Entry))


def users_matching(
    settings: LDAPSyncSettings,
    required_filter: str,
    dns: Sequence[str],
    connect: Callable[[LDAPSyncSettings], LDAPConnection],
    stop: Event,
) -> frozenset[str] | DirectoryError:
    return _with_connection(
        settings, connect, stop, lambda client: _matching_dns(client, settings, required_filter, dns, stop)
    )
