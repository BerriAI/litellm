import copy
import re
import ssl
import unicodedata
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import reduce
from itertools import chain
from threading import Event
from types import MappingProxyType
from typing import Final

import pytest
from ldap3.core.exceptions import (
    LDAPAdminLimitExceededResult,
    LDAPCommunicationError,
    LDAPInsufficientAccessRightsResult,
    LDAPNoSuchObjectResult,
    LDAPOperationsErrorResult,
    LDAPSocketOpenError,
    LDAPSocketReceiveError,
    LDAPSocketSendError,
)
from pydantic import TypeAdapter, ValidationError

from litellm.proxy.common_utils.ldap_directory import (
    DirectoryError,
    DirectoryGroup,
    DirectoryUser,
    open_ldap_connection,
    read_group,
    select_groups,
    users_matching,
)
from litellm.types.proxy.ldap_sync import LDAPSyncSettings

PEOPLE: Final = "ou=people,dc=example,dc=org"
GROUPS: Final = "ou=groups,dc=example,dc=org"
SETTINGS: Final = LDAPSyncSettings(
    enabled=True,
    server_url="ldap://directory.example.org",
    start_tls=True,
    group_search_base=GROUPS,
    group_filter="(cn=project-*)",
    user_search_base=PEOPLE,
)
ALICE: Final = f"uid=alice,{PEOPLE}"
BOB: Final = f"uid=bob,{PEOPLE}"
CAROL: Final = f"uid=carol,{PEOPLE}"
_STRINGS: Final = TypeAdapter(tuple[str, ...])
_ATTRIBUTES: Final = TypeAdapter(Mapping[str, object])

Entry = Mapping[str, object]
Truth = bool | None
Predicate = Callable[[Mapping[str, object]], Truth]


@dataclass(frozen=True)
class Partial:
    """A result code other than success that still carries entries, as size and time limits do."""

    code: int
    entries: Sequence[Entry]


@dataclass(frozen=True)
class Slow:
    release: Event
    answer: Sequence[Entry]
    entered: Event = field(default_factory=Event)
    left: Event = field(default_factory=Event)


@dataclass(frozen=True)
class Once:
    first: "Answer"
    then: "Answer"
    spent: Event = field(default_factory=Event)


Answer = int | Exception | Partial | Slow | Once | Sequence[Entry]


def entry(dn: str, **attributes: object) -> Entry:
    return {"type": "searchResEntry", "dn": dn, "attributes": attributes}


def group(name: str = "project-a", **attributes: object) -> Entry:
    return entry(f"cn={name},{GROUPS}", **{"cn": [name], "objectClass": ["groupOfNames"], **attributes})


def group_dn(name: str) -> str:
    return f"cn={name},{GROUPS}"


def person(name: str, **attributes: object) -> Entry:
    return entry(
        f"uid={name},{PEOPLE}",
        **{"uid": [name], "mail": [f"{name}@example.org"], "objectClass": ["person"], **attributes},
    )


def found(uid: str) -> DirectoryUser:
    return DirectoryUser(f"{uid}@example.org", f"uid={uid},{PEOPLE}")


def team(name: str, *uids: str, ignored: tuple[str, ...] = ()) -> DirectoryGroup:
    return DirectoryGroup(name, name, tuple(found(uid) for uid in sorted(uids)), group_dn(name), ignored)


def _values(attributes: Mapping[str, object], name: str) -> tuple[str, ...]:
    value: Final = next((value for key, value in attributes.items() if key.lower() == name.lower()), ())
    return (value,) if isinstance(value, str) else _STRINGS.validate_python(value)


def _unescape(value: str) -> str:
    return re.sub(r"\\([0-9a-fA-F]{2})", lambda escape: chr(int(escape[1], 16)), value)


def _server_form(value: str) -> str:
    """How OpenLDAP 2.4.57 compares caseIgnore values: NFKC, each character mapped to its simple lowercase on its
    own, and spaces trimmed and collapsed, so ß stays apart from ss, a final sigma from a medial one and a tab from a
    space, while ſ matches s, a no-break space matches a space and İ matches a plain i (str.lower adds a combining
    dot). Measured on 2026-12-18 by adding entries whose cn differs by one such character to osixia/openldap:1.5.0 and
    seeing which adds it refused as already existing, and on 2026-12-19 by seeing (uid=ilker) return uid=İlker."""
    return "".join("i" if char == "\u0130" else char.lower() for char in _exact_form(value))


def _exact_form(value: str) -> str:
    return " ".join(part for part in unicodedata.normalize("NFKC", value).split(" ") if part)


def _dn_form(dn: str, exact: frozenset[str]) -> tuple[str, str, str]:
    rdn, _, rest = dn.partition(",")
    name, _, value = rdn.partition("=")
    attribute: Final = name.strip().lower()
    return attribute, _exact_form(value) if attribute in exact else _server_form(value), _server_form(rest)


def _project(item: Entry, attributes: Sequence[str]) -> Entry:
    if "attributes" not in item:
        return item
    wanted: Final = {name.lower() for name in attributes}
    held: Final = _ATTRIBUTES.validate_python(item["attributes"])
    return {**item, "attributes": {key: value for key, value in held.items() if key.split(";")[0].lower() in wanted}}


def _every(truths: Iterable[Truth]) -> Truth:
    held: Final = tuple(truths)
    if False in held:
        return False
    return None if None in held else True


def _some(truths: Iterable[Truth]) -> Truth:
    held: Final = tuple(truths)
    if True in held:
        return True
    return None if None in held else False


def _negated(truth: Truth) -> Truth:
    return None if truth is None else not truth


def _schema(directory: Sequence[Entry]) -> frozenset[str]:
    classes: Final = chain.from_iterable(
        _values(_ATTRIBUTES.validate_python(item["attributes"]), "objectClass") for item in directory
    )
    return frozenset(name.casefold() for name in classes)


def _children(
    text: str, schema: frozenset[str], exact: frozenset[str], hidden: frozenset[str]
) -> tuple[tuple[Predicate, ...], str]:
    if text[0] == ")":
        return (), text[1:]
    child, rest = _parse(text, schema, exact, hidden)
    siblings, remaining = _children(rest, schema, exact, hidden)
    return (child, *siblings), remaining


def _parse(
    text: str, schema: frozenset[str], exact: frozenset[str] = frozenset(), hidden: frozenset[str] = frozenset()
) -> tuple[Predicate, str]:
    """Just enough of RFC 4515 for the filters the reader builds: &, |, !, equality and presence, evaluated with
    RFC 4511 three-valued logic. Like OpenLDAP, an objectClass outside the schema is Undefined (None), and so is any
    assertion on an attribute in `hidden`, which the bind has no search access to, except (objectClass=*), which
    OpenLDAP 2.4.57 holds True for every entry even when the bind may not search objectClass (seen on 2026-12-19 under
    an =rd objectClass ACL). Attributes in `exact` compare case-sensitively, as caseExactMatch does. Equality assertion
    values are stripped with str.strip() before sending, as ldap3 2.9.1 does in operation/search.py."""
    if text[1] in "&|":
        children, rest = _children(text[2:], schema, exact, hidden)
        combine: Final = _every if text[1] == "&" else _some
        return (lambda attributes: combine(child(attributes) for child in children)), rest
    if text[1] == "!":
        negated, rest = _parse(text[2:], schema, exact, hidden)
        return (lambda attributes: _negated(negated(attributes))), rest[1:]
    end: Final = text.index(")")
    name, _, value = text[1:end].partition("=")
    if name.lower() == "objectclass" and value == "*":
        return (lambda _: True), text[end + 1 :]
    if name.lower() in hidden:
        return (lambda _: None), text[end + 1 :]
    if value == "*":
        return (lambda attributes: bool(_values(attributes, name))), text[end + 1 :]
    form: Final = _exact_form if name.lower() in exact else _server_form
    expected: Final = form(_unescape(value.strip()))
    if name.lower() == "objectclass" and expected not in schema:
        return (lambda _: None), text[end + 1 :]
    return (
        lambda attributes: expected in {form(held) for held in _values(attributes, name)},
        text[end + 1 :],
    )


class Connection:
    """An in-process directory: the group search returns `selected`, other searches evaluate their filter over
    `directory` (whose schema holds only the object classes its entries carry) and end with a continuation reference
    for each of `references`, BASE reads of `member;range=...` answer from `ranges`, other BASE reads evaluate their
    filter on the entry named by their base or raise noSuchObject when there is none, and entries carry only
    requested attributes. An attribute named by one of its `aliases` is filtered and returned under its primary name,
    attributes in `case_exact` compare case-sensitively, attributes in `unreadable` match filters but are never
    returned, and attributes in `unsearchable` are returned but any filter on them is Undefined. A `failing` key
    that names a DN answers BASE reads of that DN. A paged search asking for pages larger than `max_page` raises
    adminLimitExceeded, as OpenLDAP 2.4.57 under olcLimits size.pr did on 2026-12-19 (-E pr=1000 against size.pr=500
    returned result 11, "illegal pagedResults page size"). A member search matching more than `size_limit` entries
    ends with sizeLimitExceeded and the first entries, since ldap3 2.9.1 lists that code in DO_NOT_RAISE_EXCEPTIONS
    (core/results.py). After a communication error the session's socket is closed and every later search on it raises
    LDAPSocketOpenError, as ldap3 2.9.1's strategy/sync.py closes the socket before raising LDAPSocketReceiveError and
    strategy/base.py refuses to send on a closed one. A send error leaves the socket marked open, so unbind sends again
    and raises LDAPSocketSendError, as ldap3 2.9.1's strategy/base.py send() does. A `Once` answer gives its first
    answer to the first session that asks and its second to every later one."""

    def __init__(
        self,
        selected: Iterable[Entry],
        directory: Sequence[Entry] = (),
        *,
        result_code: int = 0,
        tls_ok: bool = True,
        stop_after_search: Event | None = None,
        failing: Mapping[str, Answer] = MappingProxyType({}),
        ranges: Mapping[tuple[str, str], Answer] = MappingProxyType({}),
        references: Sequence[str] = (),
        aliases: Mapping[str, str] = MappingProxyType({}),
        case_exact: frozenset[str] = frozenset(),
        unreadable: frozenset[str] = frozenset(),
        unsearchable: frozenset[str] = frozenset(),
        max_page: int | None = None,
        size_limit: int | None = None,
    ) -> None:
        self.selected = selected
        self.max_page = max_page
        self.size_limit = size_limit
        self.lost: LDAPCommunicationError | None = None
        self.references = references
        self.aliases = aliases
        self.case_exact = case_exact
        self.unreadable = unreadable
        self.unsearchable = unsearchable
        self.directory = directory
        self.schema = _schema(directory)
        self.failing = failing
        self.ranges = ranges
        self.result_code = result_code
        self.result: Mapping[str, object] = {"result": result_code}
        self.response: object = ()
        self.searches: list[tuple[str, str, str]] = []  # mutable-ok: records every search the reader sent
        self.sessions: list[Connection] = []  # mutable-ok: records every session the reader opened
        self.unbound = False
        self.tls_ok = tls_ok
        self.stop_after_search = stop_after_search

    def __call__(self, settings: LDAPSyncSettings) -> "Connection":
        session: Final = copy.copy(self)
        self.sessions.append(session)
        return session

    @property
    def closed(self) -> bool:
        return bool(self.sessions) and all(session.unbound for session in self.sessions)

    @property
    def extend(self) -> "Connection":
        return self

    @property
    def standard(self) -> "Connection":
        return self

    def open(self) -> None:
        self.unbound = False

    def bind(self) -> bool:
        return True

    def unbind(self) -> bool:
        if isinstance(self.lost, LDAPSocketSendError):
            raise LDAPSocketSendError("socket sending error")
        self.unbound = True
        return True

    def start_tls(self) -> bool:
        return self.tls_ok

    def _answer(self, answer: Answer) -> Sequence[Entry]:
        if isinstance(answer, Once):
            spent: Final = answer.spent.is_set()
            answer.spent.set()
            return self._answer(answer.then if spent else answer.first)
        if isinstance(answer, LDAPCommunicationError):
            self.lost = answer
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, int):
            self.result = {"result": answer}
            return ()
        if isinstance(answer, Partial):
            self.result = {"result": answer.code}
            return answer.entries
        if isinstance(answer, Slow):
            answer.entered.set()
            released: Final = answer.release.wait(10)
            answer.left.set()
            if not released:
                pytest.fail("a slow directory answer was never released")
            return self._answer(answer.answer)
        self.result = {"result": 0}
        return answer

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
    ) -> object:
        if self.lost is not None:
            raise LDAPSocketOpenError("unable to send message, socket is not open")
        self.searches.append((search_base, search_filter, search_scope))
        if self.max_page is not None and paged_size > self.max_page:
            raise LDAPAdminLimitExceededResult(result=11)
        if search_filter == SETTINGS.group_filter:
            self.result = {"result": self.result_code}
            return (_project(item, attributes) for item in self.selected)
        if self.stop_after_search is not None:
            self.stop_after_search.set()
        injected: Final = next((answer for marker, answer in self.failing.items() if marker in search_filter), None)
        if injected is not None:
            return self._answer(injected)
        primary_filter: Final = reduce(
            lambda text, alias: re.sub(rf"\({alias[0]}=", f"({alias[1]}=", text, flags=re.IGNORECASE),
            self.aliases.items(),
            search_filter,
        )
        primary_names: Final = (self.aliases.get(name.lower(), name) for name in attributes)
        returned: Final = tuple(name for name in primary_names if name.lower() not in self.unreadable)
        matches: Final = _parse(primary_filter, self.schema, self.case_exact, self.unsearchable)[0]
        found: Final = tuple(
            _project(item, returned)
            for item in self.directory
            if _server_form(str(item["dn"])).endswith(_server_form(search_base))
            and matches(_ATTRIBUTES.validate_python(item["attributes"])) is True
        )
        if self.size_limit is not None and len(found) > self.size_limit:
            return self._answer(Partial(4, found[: self.size_limit]))
        return self._answer((*found, *({"type": "searchResRef", "uri": [uri]} for uri in self.references)))

    def search(
        self,
        *,
        search_base: str,
        search_filter: str,
        search_scope: str,
        attributes: Sequence[str],
        time_limit: int,
    ) -> bool:
        if self.lost is not None:
            raise LDAPSocketOpenError("unable to send message, socket is not open")
        self.searches.append((search_base, search_filter, search_scope))
        if self.stop_after_search is not None:
            self.stop_after_search.set()
        ranged: Final = ";range=" in attributes[0].lower()
        answer: Final = (
            self.ranges.get((search_base, attributes[0]), ())
            if ranged
            else self._read(search_base, search_filter, attributes)
        )
        self.response = self._answer(answer)
        return self.result.get("result") == 0

    def _read(self, dn: str, search_filter: str, attributes: Sequence[str]) -> Answer:
        injected: Final = self.failing.get(dn)
        if injected is not None:
            return injected
        wanted: Final = _dn_form(dn, self.case_exact)
        held: Final = next(
            (item for item in self.directory if _dn_form(str(item["dn"]), self.case_exact) == wanted), None
        )
        if held is None:
            return LDAPNoSuchObjectResult(result=32)
        matches: Final = _parse(search_filter, self.schema, self.case_exact, self.unsearchable)[0]
        if matches(_ATTRIBUTES.validate_python(held["attributes"])) is not True:
            return ()
        return (_project(held, tuple(name for name in attributes if name.lower() not in self.unreadable)),)


def member_searches(connection: Connection, marker: str = "") -> list[str]:
    return [
        search_filter
        for _, search_filter, scope in connection.searches
        if search_filter != SETTINGS.group_filter and scope == "SUBTREE" and marker in search_filter
    ]


def entry_reads(connection: Connection) -> list[str]:
    return [search_base for search_base, _, scope in connection.searches if scope == "BASE"]


def read_directory(
    settings: LDAPSyncSettings, connection: Connection, stop: Event | None = None
) -> tuple[DirectoryGroup | DirectoryError, ...] | DirectoryError:
    cancellation: Final = stop if stop is not None else Event()
    selected: Final = select_groups(settings, connection, cancellation)
    if isinstance(selected, DirectoryError):
        return selected
    read: Final = (
        group if isinstance(group, DirectoryError) else read_group(settings, group, connection, cancellation)
        for group in selected
    )
    return tuple(sorted(read, key=lambda result: result.group_dn or ""))


def test_direct_members_resolve_to_user_identities_and_connection_is_closed():
    connection: Final = Connection([group(member=[ALICE, BOB])], [person("alice"), person("bob")])
    assert read_directory(SETTINGS, connection) == (team("project-a", "alice", "bob"),)
    assert connection.closed


def test_deleted_member_entry_is_skipped_and_its_group_keeps_the_other_members():
    connection: Final = Connection(
        [group("project-a", member=[ALICE, BOB]), group("project-b", member=[BOB])], [person("alice")]
    )
    assert read_directory(SETTINGS, connection) == (
        team("project-a", "alice", ignored=(BOB,)),
        team("project-b", ignored=(BOB,)),
    )


def test_member_the_bind_can_read_but_not_search_for_is_resolved_by_reading_each_spelling_once():
    spelled: Final = "UID=Alice,OU=People,dc=example,dc=org"
    connection: Final = Connection(
        [group(member=[ALICE, BOB, spelled])], [person("alice"), person("bob")], unsearchable=frozenset({"uid"})
    )
    assert read_directory(SETTINGS, connection) == (team("project-a", "alice", "bob"),)
    assert sorted(entry_reads(connection)) == sorted([ALICE, BOB, spelled])


@pytest.mark.parametrize(
    ("unsearchable", "failing"),
    [
        (frozenset({"cn"}), MappingProxyType({})),
        (frozenset(), MappingProxyType({"(cn=": LDAPNoSuchObjectResult(result=32)})),
    ],
    ids=["unsearchable", "failed_batch"],
)
def test_entry_reads_that_find_two_entries_for_one_member_fail_the_group_instead_of_merging(
    unsearchable: frozenset[str], failing: Mapping[str, Answer]
):
    upper: Final = f"cn=Bob,{PEOPLE}"
    lower: Final = f"cn=bob,{PEOPLE}"
    connection: Final = Connection(
        [group("project-a", member=[upper, ALICE, lower]), group("project-b", member=[ALICE])],
        [
            entry(upper, cn=["Bob"], mail=["bob-upper@example.org"], objectClass=["person"]),
            entry(lower, cn=["bob"], mail=["bob-lower@example.org"], objectClass=["person"]),
            person("alice"),
        ],
        case_exact=frozenset({"cn"}),
        unsearchable=unsearchable,
        failing=failing,
    )
    assert read_directory(SETTINGS, connection) == (
        DirectoryError("LDAP member lookup was ambiguous", group_dn("project-a")),
        team("project-b", "alice"),
    )


@pytest.mark.parametrize(
    ("unsearchable", "failing"),
    [
        (frozenset({"uid"}), MappingProxyType({})),
        (frozenset(), MappingProxyType({"(uid=": LDAPNoSuchObjectResult(result=32)})),
    ],
    ids=["unsearchable", "failed_batch"],
)
def test_member_resolves_when_one_spelling_reads_nothing_and_another_reads_its_entry(
    unsearchable: frozenset[str], failing: Mapping[str, Answer]
):
    connection: Final = Connection(
        [group(member=["uid=Alice,ou=people,dc=example,dc=org", ALICE])],
        [person("alice")],
        case_exact=frozenset({"uid"}),
        unsearchable=unsearchable,
        failing=failing,
    )
    assert read_directory(SETTINGS, connection) == (team("project-a", "alice"),)


def test_entry_read_that_fails_for_one_spelling_fails_the_group_even_when_another_spelling_resolves():
    connection: Final = Connection(
        [group(member=[ALICE, "UID=Alice,OU=People,dc=example,dc=org"])],
        [person("alice")],
        unsearchable=frozenset({"uid"}),
        failing={ALICE: LDAPInsufficientAccessRightsResult(result=50)},
    )
    assert read_directory(SETTINGS, connection) == (
        DirectoryError("LDAP member read did not complete successfully", group_dn("project-a")),
    )


@pytest.mark.parametrize(
    "unreadable",
    [frozenset[str](), frozenset({"objectclass"})],
    ids=["classes_readable", "classes_hidden_from_the_bind"],
)
def test_members_and_nested_groups_the_searches_return_are_never_read_one_by_one(unreadable: frozenset[str]):
    settings: Final = SETTINGS.model_copy(
        update={"user_search_base": "dc=example,dc=org", "group_search_base": "dc=example,dc=org"}
    )
    connection: Final = Connection(
        [group(member=[ALICE, group_dn("staff")])],
        [person("alice"), person("bob"), group("staff", member=[BOB])],
        unreadable=unreadable,
    )
    users: Final = tuple(
        DirectoryUser(f"{uid}@example.org", f"uid={uid},{PEOPLE}", provisionable=not unreadable)
        for uid in ("alice", "bob")
    )
    assert read_directory(settings, connection) == (
        DirectoryGroup("project-a", "project-a", users, group_dn("project-a")),
    )
    assert entry_reads(connection) == []


def test_member_outside_the_user_search_base_is_never_read_and_stays_out_of_the_team():
    outsider: Final = "uid=erin,ou=elsewhere,dc=example,dc=org"
    connection: Final = Connection(
        [group(member=[ALICE, outsider])],
        [person("alice"), entry(outsider, uid=["erin"], mail=["erin@example.org"], objectClass=["person"])],
    )
    assert read_directory(SETTINGS, connection) == (team("project-a", "alice", ignored=(outsider,)),)
    assert entry_reads(connection) == []


@pytest.mark.parametrize(
    "failure",
    [LDAPInsufficientAccessRightsResult(result=50), Partial(3, []), 10],
    ids=["insufficient_access", "time_limit", "referral"],
)
def test_member_entry_read_that_fails_fails_only_its_group(failure: Answer):
    connection: Final = Connection(
        [group("project-a", member=[ALICE, BOB]), group("project-b", member=[ALICE])],
        [person("alice")],
        failing={BOB: failure},
    )
    assert read_directory(SETTINGS, connection) == (
        DirectoryError("LDAP member read did not complete successfully", group_dn("project-a")),
        team("project-b", "alice"),
    )


def test_member_search_that_fails_falls_back_to_reading_each_member_entry():
    connection: Final = Connection(
        [group(member=[ALICE, BOB, CAROL])],
        [person("alice"), person("bob")],
        failing={"(uid=": LDAPNoSuchObjectResult(result=32)},
    )
    assert read_directory(SETTINGS, connection) == (team("project-a", "alice", "bob", ignored=(CAROL,)),)
    assert entry_reads(connection) == [ALICE, BOB, CAROL]


def test_member_entry_reads_stop_at_the_first_one_that_fails():
    connection: Final = Connection(
        [group(member=[ALICE, BOB, CAROL])], [], failing={ALICE: LDAPInsufficientAccessRightsResult(result=50)}
    )
    assert read_directory(SETTINGS, connection) == (
        DirectoryError("LDAP member read did not complete successfully", group_dn("project-a")),
    )
    assert entry_reads(connection) == [ALICE]


@pytest.mark.parametrize(
    "not_a_user",
    [
        entry(BOB, uid=["bob"], mail=["bob@example.org"], objectClass=["groupOfNames"]),
        entry(BOB, uid=["bob"], mail=["bob@example.org"], objectClass=["top", "groupOfMembers"]),
        entry(BOB, uid=["bob"], mail=["bob@example.org"]),
    ],
    ids=["group_class", "unknown_class", "no_object_class"],
)
def test_member_entry_that_is_not_a_user_is_not_a_member(not_a_user: Entry):
    connection: Final = Connection([group(member=[ALICE, BOB])], [person("alice"), not_a_user])
    assert read_directory(SETTINGS, connection) == (team("project-a", "alice", ignored=(BOB,)),)


@pytest.mark.parametrize(
    "object_classes",
    [
        ["top", "person", "organizationalPerson", "contact"],
        ["top", "person", "organizationalPerson", "user", "computer"],
    ],
    ids=["contact", "computer"],
)
@pytest.mark.parametrize(
    ("member_attribute", "alice", "other"),
    [("member", ALICE, f"cn=srv01,{PEOPLE}"), ("memberUid", "alice", "srv01")],
)
def test_contact_or_computer_without_an_identity_is_ignored_and_its_group_still_syncs(
    member_attribute: str, alice: str, other: str, object_classes: list[str]
):
    settings: Final = SETTINGS.model_copy(update={"member_attribute": member_attribute})
    no_mail: Final = entry(f"cn=srv01,{PEOPLE}", cn=["srv01"], uid=["srv01"], objectClass=object_classes)
    connection: Final = Connection([group(**{member_attribute: [alice, other]})], [person("alice"), no_mail])
    assert read_directory(settings, connection) == (team("project-a", "alice", ignored=(other,)),)


CONTACT_CLASSES: Final = ["top", "person", "organizationalPerson", "contact"]
COMPUTER_CLASSES: Final = ["top", "person", "organizationalPerson", "user", "computer"]


CONTACT_ONLY: Final = DirectoryGroup(
    "project-a",
    "project-a",
    (found("alice"), DirectoryUser("srv01@example.org", f"cn=srv01-contact,{PEOPLE}", provisionable=False)),
    group_dn("project-a"),
)


@pytest.mark.parametrize(
    ("contact_mail", "computer_mail", "expected"),
    [
        ([], [], team("project-a", "alice", ignored=("srv01",))),
        (["srv01@example.org"], [], CONTACT_ONLY),
        (["srv01@example.org"], ["one@example.org", "two@example.org"], CONTACT_ONLY),
    ],
    ids=["both_without_identity", "only_the_contact_has_one", "computer_with_two"],
)
def test_member_uid_matching_no_account_ignores_contacts_and_computers_without_an_identity(
    contact_mail: list[str], computer_mail: list[str], expected: DirectoryGroup
):
    settings: Final = SETTINGS.model_copy(update={"member_attribute": "memberUid"})
    contact: Final = entry(
        f"cn=srv01-contact,{PEOPLE}",
        cn=["srv01-contact"],
        uid=["srv01"],
        mail=contact_mail,
        objectClass=CONTACT_CLASSES,
    )
    computer: Final = entry(
        f"cn=srv01,{PEOPLE}", cn=["srv01"], uid=["srv01"], mail=computer_mail, objectClass=COMPUTER_CLASSES
    )
    connection: Final = Connection([group(memberUid=["alice", "srv01"])], [person("alice"), contact, computer])
    assert read_directory(settings, connection) == (expected,)


@pytest.mark.parametrize("mail", [[], ["one@example.org", "two@example.org"], [" "]])
@pytest.mark.parametrize(("member_attribute", "alice", "bob"), [("member", ALICE, BOB), ("memberUid", "alice", "bob")])
def test_member_with_a_missing_or_multivalued_identity_fails_its_group(
    member_attribute: str, alice: str, bob: str, mail: list[str]
):
    settings: Final = SETTINGS.model_copy(update={"member_attribute": member_attribute})
    connection: Final = Connection(
        [group("project-a", **{member_attribute: [alice, bob]}), group("project-b", **{member_attribute: [alice]})],
        [person("alice"), person("bob", mail=mail)],
    )
    assert read_directory(settings, connection) == (
        DirectoryError("LDAP member identity is missing or multivalued", group_dn("project-a")),
        team("project-b", "alice"),
    )


@pytest.mark.parametrize(
    "failure",
    [
        Partial(4, [person("alice")]),
        LDAPInsufficientAccessRightsResult(result=50),
        [{"type": "searchResRef", "uri": ["ldap://other.example.org"]}],
    ],
    ids=["size_limit_with_partial_results", "server_error", "continuation_reference"],
)
def test_failed_member_search_fails_only_the_groups_that_needed_it(failure: Answer):
    connection: Final = Connection(
        [group("project-a", member=[ALICE]), group("project-b", member=[group_dn("staff")]), group("project-c")],
        [person("alice"), person("bob"), group("staff", member=[BOB])],
        failing={"(uid=alice)": failure, ALICE: failure},
    )
    result: Final = read_directory(SETTINGS, connection)
    assert isinstance(result, tuple) and isinstance(result[0], DirectoryError), result
    assert result[0].group_dn == group_dn("project-a")
    assert result[1:] == (team("project-b", "bob"), team("project-c"))


@pytest.mark.parametrize(
    ("member_attribute", "members", "failing", "expected"),
    [
        ("member", [ALICE], {"(uid=alice)": LDAPSocketReceiveError("timed out")}, team("project-a", "alice")),
        (
            "memberUid",
            ["alice", "bob"],
            {"(uid=alice)(uid=bob)": LDAPSocketReceiveError("timed out")},
            team("project-a", "alice", "bob"),
        ),
        (
            "member",
            [ALICE],
            {"(uid=alice)": LDAPSocketReceiveError("timed out"), ALICE: LDAPSocketReceiveError("timed out")},
            DirectoryError("LDAP lookup lost its connection", group_dn("project-a")),
        ),
    ],
    ids=["member_entry_read_on_a_fresh_connection", "member_uid_names_searched_alone", "fresh_connection_lost_too"],
)
def test_connection_lost_during_member_search_rereads_only_that_group_on_a_fresh_connection(
    member_attribute: str, members: list[str], failing: Mapping[str, Answer], expected: DirectoryGroup | DirectoryError
):
    settings: Final = SETTINGS.model_copy(update={"member_attribute": member_attribute})
    connection: Final = Connection(
        [group("project-a", **{member_attribute: members}), group("project-b")],
        [person("alice"), person("bob")],
        failing=failing,
    )
    assert read_directory(settings, connection) == (expected, team("project-b"))
    assert connection.closed


def test_send_error_that_breaks_unbind_still_rereads_the_group_on_a_fresh_connection():
    connection: Final = Connection(
        [group("project-a", member=[ALICE]), group("project-b")],
        [person("alice")],
        failing={"(uid=alice)": LDAPSocketSendError("socket sending error")},
    )
    assert read_directory(SETTINGS, connection) == (team("project-a", "alice"), team("project-b"))
    assert len(connection.sessions) == 4


@pytest.mark.parametrize(
    "members", [[BOB, ALICE], [ALICE, BOB]], ids=["lost_read_listed_last", "lost_read_listed_first"]
)
def test_lost_entry_read_after_a_failed_batch_rereads_the_group_whatever_the_member_order(members: list[str]):
    connection: Final = Connection(
        [group("project-a", member=members)],
        [person("alice"), person("bob")],
        failing={
            "(uid=alice)": LDAPAdminLimitExceededResult(result=11),
            ALICE: Once(LDAPSocketReceiveError("timed out"), [person("alice")]),
        },
    )
    assert read_directory(SETTINGS, connection) == (team("project-a", "alice", "bob"),)
    assert len(connection.sessions) == 3


def test_directory_that_limits_paged_searches_to_500_entries_per_page_still_syncs():
    connection: Final = Connection([group(member=[ALICE, BOB])], [person("alice"), person("bob")], max_page=500)
    assert read_directory(SETTINGS, connection) == (team("project-a", "alice", "bob"),)


@pytest.mark.parametrize(("member_attribute", "members"), [("member", [ALICE, BOB]), ("memberUid", ["alice", "bob"])])
def test_members_the_bind_can_read_but_not_search_by_object_class_still_resolve(
    member_attribute: str, members: list[str]
):
    settings: Final = SETTINGS.model_copy(update={"member_attribute": member_attribute})
    connection: Final = Connection(
        [group(**{member_attribute: members})],
        [person("alice"), person("bob")],
        unsearchable=frozenset({"objectclass"}),
    )
    assert read_directory(settings, connection) == (team("project-a", "alice", "bob"),)


@pytest.mark.parametrize("membership", [[], ()])
def test_successfully_read_empty_group_has_empty_roster(membership: Sequence[str]):
    assert read_directory(SETTINGS, Connection([group(member=membership)])) == (team("project-a"),)


def test_omitted_membership_attribute_is_an_empty_roster_with_complete_read_permissions():
    assert read_directory(SETTINGS, Connection([group()])) == (team("project-a"),)


def test_ldap_attribute_names_are_case_insensitive():
    connection: Final = Connection(
        [entry(group_dn("project-a"), CN=["project-a"], MEMBER=[ALICE])],
        [entry(ALICE, UID=["alice"], MAIL=["alice@example.org"], OBJECTCLASS=["InetOrgPerson"])],
    )
    assert read_directory(SETTINGS, connection) == (team("project-a", "alice"),)


@pytest.mark.parametrize(
    "object_classes",
    [
        ["top", "person", "organizationalPerson", "user", "computer"],
        ["top", "person", "organizationalPerson", "contact"],
        ["Top", "Person", "OrganizationalPerson", "Contact"],
    ],
    ids=["computer", "contact", "contact_in_another_case"],
)
@pytest.mark.parametrize(
    ("member_attribute", "alice", "other"),
    [("member", ALICE, f"cn=srv01,{PEOPLE}"), ("memberUid", "alice", "srv01")],
)
def test_computer_or_contact_member_still_matches_an_existing_user_but_is_never_provisioned(
    member_attribute: str, alice: str, other: str, object_classes: list[str]
):
    settings: Final = SETTINGS.model_copy(update={"member_attribute": member_attribute})
    not_an_account: Final = entry(
        f"cn=srv01,{PEOPLE}", cn=["srv01"], uid=["srv01"], mail=["srv01@example.org"], objectClass=object_classes
    )
    connection: Final = Connection([group(**{member_attribute: [alice, other]})], [person("alice"), not_an_account])
    srv01: Final = DirectoryUser("srv01@example.org", f"cn=srv01,{PEOPLE}", provisionable=False)
    assert read_directory(settings, connection) == (
        DirectoryGroup("project-a", "project-a", (found("alice"), srv01), group_dn("project-a")),
    )


@pytest.mark.parametrize(("member_attribute", "members"), [("member", [ALICE, BOB]), ("memberUid", ["alice", "bob"])])
def test_members_resolve_on_a_directory_whose_schema_has_no_computer_class(member_attribute: str, members: list[str]):
    settings: Final = SETTINGS.model_copy(update={"member_attribute": member_attribute})
    connection: Final = Connection(
        [group(**{member_attribute: members})], [person("alice"), person("bob", objectClass=["inetOrgPerson"])]
    )
    assert read_directory(settings, connection) == (team("project-a", "alice", "bob"),)


@pytest.mark.parametrize("object_class", ["person", "inetOrgPerson", "organizationalPerson", "user", "posixAccount"])
def test_standard_user_object_classes_resolve_as_members(object_class: str):
    connection: Final = Connection([group(member=[ALICE])], [person("alice", objectClass=["top", object_class])])
    assert read_directory(SETTINGS, connection) == (team("project-a", "alice"),)


def test_configured_group_id_and_name_attributes_identify_the_team():
    settings: Final = SETTINGS.model_copy(
        update={"group_id_attribute": "entryUUID", "group_name_attribute": "description"}
    )
    connection: Final = Connection(
        [group(member=[ALICE], entryUUID=["0b6f-team"], description=["Project A"])], [person("alice")]
    )
    assert read_directory(settings, connection) == (
        DirectoryGroup("0b6f-team", "Project A", (found("alice"),), group_dn("project-a")),
    )


def test_configured_user_match_attribute_supplies_member_identity():
    settings: Final = SETTINGS.model_copy(update={"user_match_attribute": "uid"})
    connection: Final = Connection([group(member=[ALICE])], [person("alice")])
    assert read_directory(settings, connection) == (
        DirectoryGroup("project-a", "project-a", (DirectoryUser("alice", ALICE),), group_dn("project-a")),
    )


def test_provisioning_attributes_are_read_with_each_member():
    settings: Final = SETTINGS.model_copy(
        update={"provision_users": True, "user_id_attribute": "uid", "user_email_attribute": "mail"}
    )
    connection: Final = Connection([group(member=[ALICE])], [person("alice")])
    assert read_directory(settings, connection) == (
        DirectoryGroup(
            "project-a",
            "project-a",
            (DirectoryUser("alice@example.org", ALICE, "alice", "alice@example.org"),),
            group_dn("project-a"),
        ),
    )


@pytest.mark.parametrize("member_attribute", ["uniqueMember", "roleOccupant"])
def test_dn_valued_member_attributes_resolve_member_entries(member_attribute: str):
    settings: Final = SETTINGS.model_copy(update={"member_attribute": member_attribute})
    connection: Final = Connection([group(**{member_attribute: [ALICE]})], [person("alice")])
    assert read_directory(settings, connection) == (team("project-a", "alice"),)


def test_duplicate_ids_are_rejected_even_when_one_group_cannot_resolve_members():
    result: Final = read_directory(SETTINGS, Connection([group(member=[]), group(member=[ALICE])]))
    assert result == DirectoryError("LDAP group IDs are not unique within the selected groups")


@pytest.mark.parametrize("code", [4, 10, 50])
def test_partial_directory_results_are_rejected(code: int):
    result: Final = read_directory(SETTINGS, Connection([group(member=[])], result_code=code))
    assert result == DirectoryError("LDAP group search did not complete successfully")


def test_continuation_reference_in_the_group_search_is_skipped_and_returned_groups_still_sync():
    connection: Final = Connection(
        [group(member=[ALICE]), {"type": "searchResRef", "uri": ["ldap://other.example.org/dc=other,dc=org"]}],
        [person("alice")],
    )
    assert read_directory(SETTINGS, connection) == (team("project-a", "alice"),)


def test_missing_group_preserves_absence_in_snapshot():
    assert read_directory(SETTINGS, Connection([])) == ()


def test_binary_group_identifiers_are_not_implicitly_decoded():
    result: Final = read_directory(SETTINGS, Connection([entry(group_dn("project-a"), cn=[b"project-a"], member=[])]))
    assert isinstance(result, DirectoryError)


def test_ranged_membership_is_completed_with_follow_up_range_reads():
    dn: Final = group_dn("project-a")
    connection: Final = Connection(
        [group(**{"member;range=0-1": [ALICE, BOB]})],
        [person("alice"), person("bob"), person("carol"), person("dave")],
        ranges={
            (dn, "member;range=2-*"): [entry(dn, **{"member;range=2-2": [CAROL]})],
            (dn, "member;range=3-*"): [entry(dn, **{"member;range=3-*": [f"uid=dave,{PEOPLE}"]})],
        },
    )
    assert read_directory(SETTINGS, connection) == (team("project-a", "alice", "bob", "carol", "dave"),)


@pytest.mark.parametrize("empty", [None, []], ids=["decoded_as_none", "empty_list"])
def test_ranged_membership_ending_exactly_on_a_range_boundary_completes_on_an_empty_final_range(empty: object):
    dn: Final = group_dn("project-a")
    connection: Final = Connection(
        [group(**{"member": [], "member;range=0-1": [ALICE, BOB]})],
        [person("alice"), person("bob")],
        ranges={(dn, "member;range=2-*"): [entry(dn, **{"member;range=2-*": empty})]},
    )
    assert read_directory(SETTINGS, connection) == (team("project-a", "alice", "bob"),)


@pytest.mark.parametrize(
    ("first", "follow_up"),
    [
        ({"member;range=0-1": [ALICE, BOB]}, {"member;range=3-*": [CAROL]}),
        ({"member;range=0-1": [ALICE, BOB]}, {"member;range=1-*": [CAROL]}),
        ({"member;range=0-1": [ALICE, BOB]}, {"member": [CAROL]}),
        ({"member;range=0-1": [ALICE, BOB]}, {"member;range=2-1": [CAROL]}),
        ({"member;range=0-1": [ALICE, BOB]}, 51),
        ({"member;range=0-1": [ALICE, BOB]}, Partial(3, [entry(group_dn("project-a"), **{"member;range=2-*": []})])),
        ({"member;range=0-1": [ALICE, BOB]}, LDAPOperationsErrorResult(result=1)),
        ({"member;range=1-2": [ALICE, BOB]}, {"member;range=3-*": [CAROL]}),
        ({"member": [ALICE], "member;range=0-1": [ALICE, BOB]}, {"member;range=2-*": [CAROL]}),
        ({"member;range=0-*": [ALICE], "member;range=0-1": [ALICE, BOB]}, {"member;range=2-*": [CAROL]}),
        ({"member;binary": [ALICE]}, {"member;range=2-*": [CAROL]}),
    ],
    ids=[
        "gap",
        "overlap",
        "missing_ranged_key",
        "high_below_low",
        "failed_result",
        "time_limit_with_partial_result",
        "server_error",
        "first_range_not_at_zero",
        "values_next_to_ranged_key",
        "two_ranged_keys",
        "unknown_option",
    ],
)
def test_incomplete_ranged_membership_fails_only_its_group(
    first: Mapping[str, object], follow_up: Mapping[str, object] | int | Exception | Partial
):
    dn: Final = group_dn("project-a")
    answer: Final = follow_up if isinstance(follow_up, int | Exception | Partial) else [entry(dn, **follow_up)]
    connection: Final = Connection(
        [group(**first), group("project-b", member=[ALICE])],
        [person("alice"), person("bob"), person("carol")],
        ranges={(dn, "member;range=2-*"): answer},
    )
    assert read_directory(SETTINGS, connection) == (
        DirectoryError("LDAP ranged membership read was incomplete", dn),
        team("project-b", "alice"),
    )


def test_nested_group_members_join_the_parent_group_with_its_direct_members():
    connection: Final = Connection(
        [group(member=[ALICE, group_dn("staff")])], [person("alice"), person("bob"), group("staff", member=[BOB])]
    )
    assert read_directory(SETTINGS, connection) == (team("project-a", "alice", "bob"),)


def test_nested_group_with_ranged_members_is_completed():
    staff: Final = group_dn("staff")
    connection: Final = Connection(
        [group(member=[staff])],
        [person("bob"), person("carol"), group("staff", **{"member;range=0-0": [BOB]})],
        ranges={(staff, "member;range=1-*"): [entry(staff, **{"member;range=1-*": [CAROL]})]},
    )
    assert read_directory(SETTINGS, connection) == (team("project-a", "bob", "carol"),)


@pytest.mark.parametrize("ranged", ["project-a", "staff"], ids=["selected_group", "nested_group"])
def test_range_read_that_loses_its_connection_rereads_the_group_on_a_fresh_connection(ranged: str):
    staff: Final = group_dn("staff")
    first: Final = {"member;range=0-0": [BOB]}
    connection: Final = Connection(
        [group("project-a", **(first if ranged == "project-a" else {"member": [staff]}))],
        [person("bob"), person("carol"), group("staff", **(first if ranged == "staff" else {"member": []}))],
        ranges={
            (group_dn(ranged), "member;range=1-*"): Once(
                LDAPSocketReceiveError("timed out"), [entry(group_dn(ranged), **{"member;range=1-*": [CAROL]})]
            )
        },
    )
    assert read_directory(SETTINGS, connection) == (team("project-a", "bob", "carol"),)
    assert len(connection.sessions) == 3
    assert connection.closed


def test_failed_range_read_of_a_nested_group_fails_every_group_that_reaches_it():
    staff: Final = group_dn("staff")
    connection: Final = Connection(
        [group("project-a", member=[ALICE, staff]), group("project-b", member=[ALICE])],
        [person("alice"), person("bob"), group("staff", **{"member;range=0-0": [BOB]})],
        ranges={(staff, "member;range=1-*"): 51},
    )
    assert read_directory(SETTINGS, connection) == (
        DirectoryError("LDAP ranged membership read was incomplete", group_dn("project-a")),
        team("project-b", "alice"),
    )


def test_group_cycle_terminates_with_each_member_once():
    connection: Final = Connection(
        [group("project-a", member=[ALICE, group_dn("staff")])],
        [
            person("alice"),
            person("bob"),
            group("staff", member=[BOB, group_dn("eng")]),
            group("eng", member=[group_dn("staff"), group_dn("project-a")]),
        ],
    )
    assert read_directory(SETTINGS, connection) == (team("project-a", "alice", "bob"),)
    assert member_searches(connection, "(cn=project-a)") == []


def test_group_reached_by_two_paths_is_read_once_even_when_spelled_differently():
    shared: Final = group_dn("shared")
    connection: Final = Connection(
        [group("project-a", member=[group_dn("staff"), shared])],
        [
            person("bob"),
            group("staff", member=["CN=Shared, OU=Groups,DC=Example,DC=Org"]),
            group("shared", member=[BOB]),
        ],
    )
    assert read_directory(SETTINGS, connection) == (team("project-a", "bob"),)
    assert len(member_searches(connection, "(cn=shared)")) == 1
    assert member_searches(connection, "(CN=Shared)") == []


def test_nested_group_outside_the_group_base_is_not_followed():
    outsiders: Final = "cn=outsiders,ou=elsewhere,dc=example,dc=org"
    connection: Final = Connection(
        [group(member=[ALICE, outsiders])],
        [
            person("alice"),
            person("bob"),
            entry(outsiders, cn=["outsiders"], objectClass=["groupOfNames"], member=[BOB]),
        ],
    )
    assert read_directory(SETTINGS, connection) == (team("project-a", "alice", ignored=(outsiders,)),)
    assert member_searches(connection, "outsiders") == []


def test_dns_under_both_bases_resolve_as_users_and_as_groups():
    settings: Final = SETTINGS.model_copy(
        update={"user_search_base": "dc=example,dc=org", "group_search_base": "dc=example,dc=org"}
    )
    connection: Final = Connection(
        [group(member=[ALICE, group_dn("staff")])], [person("alice"), person("bob"), group("staff", member=[BOB])]
    )
    assert read_directory(settings, connection) == (team("project-a", "alice", "bob"),)


OVERLAPPING: Final = SETTINGS.model_copy(
    update={"user_search_base": "dc=example,dc=org", "group_search_base": "dc=example,dc=org"}
)
ALICE_WITH_GROUP_CLASS: Final = person(
    "alice", objectClass=["inetOrgPerson", "posixAccount", "groupOfNames"], member=[CAROL]
)
ALICE_BATCH: Final = "(objectClass=user))(|(uid=alice)"


@pytest.mark.parametrize(
    ("failing", "references"),
    [
        (MappingProxyType({}), ()),
        (MappingProxyType({ALICE_BATCH: LDAPOperationsErrorResult(result=1)}), ()),
        (MappingProxyType({ALICE_BATCH: LDAPSocketReceiveError("timed out")}), ()),
        (MappingProxyType({}), ("ldap://other.example.org",)),
    ],
    ids=[
        "batched_search",
        "failed_batch_read_one_by_one",
        "reread_after_lost_connection",
        "search_returns_a_reference_without_a_dn",
    ],
)
def test_member_carrying_a_person_and_a_group_class_under_both_bases_is_a_user_and_not_walked(
    failing: Mapping[str, Answer], references: tuple[str, ...]
):
    connection: Final = Connection(
        [group(member=[ALICE, group_dn("staff")])],
        [ALICE_WITH_GROUP_CLASS, person("bob"), person("carol"), group("staff", member=[BOB])],
        failing=failing,
        references=references,
    )
    assert read_directory(OVERLAPPING, connection) == (team("project-a", "alice", "bob"),)
    assert member_searches(connection, "(uid=carol)") == []
    assert CAROL not in entry_reads(connection)


ALICE_WITH_A_PERSON_CLASS_ONLY_THE_SERVER_KNOWS: Final = person(
    "alice", objectClass=["staffMember", "posixGroup"], member=[CAROL]
)


@pytest.mark.parametrize(
    ("member", "failing", "unreadable", "expected"),
    [
        (
            ALICE_WITH_GROUP_CLASS,
            MappingProxyType({ALICE_BATCH: LDAPSocketReceiveError("timed out")}),
            frozenset({"objectclass"}),
            DirectoryGroup(
                "project-a",
                "project-a",
                tuple(
                    DirectoryUser(f"{uid}@example.org", dn, provisionable=False)
                    for uid, dn in (("alice", ALICE), ("bob", BOB))
                ),
                group_dn("project-a"),
            ),
        ),
        (
            ALICE_WITH_GROUP_CLASS,
            MappingProxyType(
                {ALICE_BATCH: LDAPOperationsErrorResult(result=1), ALICE: LDAPOperationsErrorResult(result=1)}
            ),
            frozenset[str](),
            DirectoryError("LDAP member read did not complete successfully", group_dn("project-a")),
        ),
        (
            ALICE_WITH_A_PERSON_CLASS_ONLY_THE_SERVER_KNOWS,
            MappingProxyType(
                {
                    ALICE_BATCH: LDAPOperationsErrorResult(result=1),
                    ALICE: [ALICE_WITH_A_PERSON_CLASS_ONLY_THE_SERVER_KNOWS],
                }
            ),
            frozenset[str](),
            team("project-a", "alice", "bob"),
        ),
        (
            ALICE_WITH_A_PERSON_CLASS_ONLY_THE_SERVER_KNOWS,
            MappingProxyType(
                {
                    ALICE_BATCH: LDAPSocketReceiveError("timed out"),
                    ALICE: [ALICE_WITH_A_PERSON_CLASS_ONLY_THE_SERVER_KNOWS],
                }
            ),
            frozenset[str](),
            team("project-a", "alice", "bob"),
        ),
    ],
    ids=[
        "classes_hidden_from_the_bind",
        "entry_read_fails",
        "person_subclass_after_a_failed_batch",
        "person_subclass_on_the_reread",
    ],
)
def test_member_carrying_a_person_and_a_group_class_is_settled_by_reading_its_entry_when_the_search_cannot_tell(
    member: Entry,
    failing: Mapping[str, Answer],
    unreadable: frozenset[str],
    expected: DirectoryGroup | DirectoryError,
):
    connection: Final = Connection(
        [group(member=[ALICE, group_dn("staff")])],
        [member, person("bob"), person("carol"), group("staff", member=[BOB])],
        failing=failing,
        unreadable=unreadable,
    )
    assert read_directory(OVERLAPPING, connection) == (expected,)
    assert CAROL not in entry_reads(connection)


def test_member_carrying_a_person_and_a_group_class_that_resolves_to_two_entries_fails_its_group():
    upper: Final = f"cn=Bob,{PEOPLE}"
    lower: Final = f"cn=bob,{PEOPLE}"
    connection: Final = Connection(
        [group(member=[upper, lower])],
        [
            entry(upper, cn=["Bob"], mail=["bob@example.org"], objectClass=["person", "groupOfNames"], member=[CAROL]),
            entry(lower, cn=["bob"], mail=["bob@example.org"], objectClass=["person"]),
            person("carol"),
        ],
        case_exact=frozenset({"cn"}),
    )
    assert read_directory(OVERLAPPING, connection) == (
        DirectoryError("LDAP member lookup was ambiguous", group_dn("project-a")),
    )


def test_member_the_bind_cannot_search_for_is_read_as_a_user_when_the_group_lookup_fails_under_both_bases():
    connection: Final = Connection(
        [group(member=[ALICE, BOB])],
        [person("alice"), person("bob")],
        unsearchable=frozenset({"uid"}),
        failing=MappingProxyType({"(objectClass=posixgroup))(|": LDAPOperationsErrorResult(result=1)}),
    )
    assert read_directory(OVERLAPPING, connection) == (team("project-a", "alice", "bob"),)
    assert sorted(entry_reads(connection)) == [ALICE, BOB]


@pytest.mark.parametrize(
    "unparseable",
    ["not a dn", "cn=#04024869,ou=people,dc=example,dc=org", r"cn=bad\escape,ou=people,dc=example,dc=org", "cn=a,"],
    ids=["no_attribute", "ber_value", "invalid_escape", "trailing_separator"],
)
def test_unparseable_member_dn_fails_its_group(unparseable: str):
    connection: Final = Connection(
        [group("project-a", member=[ALICE, unparseable]), group("project-b", member=[ALICE])], [person("alice")]
    )
    assert read_directory(SETTINGS, connection) == (
        DirectoryError("LDAP member DN cannot be parsed", group_dn("project-a")),
        team("project-b", "alice"),
    )


def test_escaped_member_dns_are_unescaped_into_safe_search_filter_values():
    tricky: Final = r"cn=Smith\, John (\2A)\+1,ou=people,dc=example,dc=org"
    accented: Final = r"cn=J\C3\BCrgen,ou=people,dc=example,dc=org"
    connection: Final = Connection(
        [group(member=[tricky, accented])],
        [
            entry(
                r"CN=Smith\, John (*)\+1, OU=People,dc=example,dc=org",
                cn=["Smith, John (*)+1"],
                mail=["smith"],
                objectClass=["person"],
            ),
            entry("cn=Jürgen,ou=people,dc=example,dc=org", cn=["Jürgen"], mail=["jurgen"], objectClass=["person"]),
        ],
    )
    result: Final = read_directory(SETTINGS, connection)
    assert isinstance(result, tuple) and isinstance(result[0], DirectoryGroup), result
    assert result[0].identities == ("jurgen", "smith")
    assert r"(cn=Smith, John \28\2a\29+1)" in member_searches(connection)[0]


@pytest.mark.parametrize(
    "names",
    [
        ("Max Weiss", "Max Wei\u00df"),
        ("\u0391\u03bb\u03ad\u03be\u03b7\u03c2", "\u0391\u03bb\u03ad\u03be\u03b7\u03c3"),
        ("\u039d\u0399\u039a\u039f\u03a3", "\u039d\u03b9\u03ba\u03bf\u03c2"),
        ("Max Weiss", "Max\tWeiss"),
    ],
    ids=["sharp_s", "final_and_medial_sigma", "capital_sigma_and_final_sigma", "space_and_tab"],
)
def test_member_dns_the_server_keeps_apart_resolve_to_separate_users(names: tuple[str, str]):
    first, second = (f"cn={name},{PEOPLE}" for name in names)
    connection: Final = Connection(
        [group(member=[first, second])],
        [
            entry(first, cn=[names[0]], mail=["first@example.org"], objectClass=["person"]),
            entry(second, cn=[names[1]], mail=["second@example.org"], objectClass=["person"]),
        ],
    )
    assert read_directory(SETTINGS, connection) == (
        DirectoryGroup(
            "project-a",
            "project-a",
            (DirectoryUser("first@example.org", first), DirectoryUser("second@example.org", second)),
            group_dn("project-a"),
        ),
    )


@pytest.mark.parametrize(
    ("member_name", "entry_name"),
    [
        ("\u017fam", "Sam"),
        ("\u00b5x", "\u03bcx"),
        ("Jose\u0301", "Jos\u00e9"),
        ("Max\u00a0Weiss", "Max Weiss"),
    ],
    ids=["long_s", "micro_sign", "decomposed_accent", "no_break_space"],
)
def test_member_dn_in_a_form_the_server_folds_to_its_entry_still_matches(member_name: str, entry_name: str):
    stored: Final = f"cn={entry_name},{PEOPLE}"
    connection: Final = Connection(
        [group(member=[f"cn={member_name},{PEOPLE}"])],
        [entry(stored, cn=[entry_name], mail=["one@example.org"], objectClass=["person"])],
    )
    assert read_directory(SETTINGS, connection) == (
        DirectoryGroup("project-a", "project-a", (DirectoryUser("one@example.org", stored),), group_dn("project-a")),
    )


def test_two_entries_returned_for_one_member_dn_fail_the_group_instead_of_merging():
    upper: Final = f"cn=Bob,{PEOPLE}"
    lower: Final = f"cn=bob,{PEOPLE}"
    connection: Final = Connection(
        [group("project-a", member=[upper, lower]), group("project-b", member=[ALICE])],
        [
            entry(upper, cn=["Bob"], mail=["bob-upper@example.org"], objectClass=["person"]),
            entry(lower, cn=["bob"], mail=["bob-lower@example.org"], objectClass=["person"]),
            person("alice"),
        ],
        case_exact=frozenset({"cn"}),
    )
    assert read_directory(SETTINGS, connection) == (
        DirectoryError("LDAP member lookup was ambiguous", group_dn("project-a")),
        team("project-b", "alice"),
    )


def test_user_search_base_spelled_with_doubled_inner_spaces_still_covers_its_members():
    staff: Final = "ou=Staff People,dc=example,dc=org"
    frank: Final = f"uid=frank,{staff}"
    settings: Final = SETTINGS.model_copy(update={"user_search_base": "ou=Staff  People,dc=example,dc=org"})
    connection: Final = Connection(
        [group(member=[frank])],
        [entry(frank, uid=["frank"], mail=["frank@example.org"], objectClass=["person"])],
    )
    assert read_directory(settings, connection) == (
        DirectoryGroup("project-a", "project-a", (DirectoryUser("frank@example.org", frank),), group_dn("project-a")),
    )


def test_same_named_entry_elsewhere_under_the_base_is_not_a_member():
    connection: Final = Connection(
        [group(member=[ALICE])],
        [entry(f"uid=alice,ou=x,{PEOPLE}", uid=["alice"], mail=["contractor@example.org"], objectClass=["person"])],
    )
    assert read_directory(SETTINGS, connection) == (team("project-a", ignored=(ALICE,)),)


def test_member_lookups_are_batched_into_bounded_or_filters():
    uids: Final = tuple(f"user{index:03d}" for index in range(150))
    connection: Final = Connection(
        [group(member=[f"uid={uid},{PEOPLE}" for uid in uids])], [person(uid) for uid in uids]
    )
    assert read_directory(SETTINGS, connection) == (team("project-a", *uids),)
    searches: Final = member_searches(connection)
    assert len(searches) == 2
    assert max(search.count("(uid=") for search in searches) <= 100


def test_failed_batch_is_not_masked_by_an_entry_a_later_batch_returned():
    later: Final = tuple(f"user{index:03d}" for index in range(1, 101))
    connection: Final = Connection(
        [
            group("project-a", member=[f"uid=user000,{PEOPLE}"]),
            group("project-b", member=[f"uid={uid},{PEOPLE}" for uid in later]),
        ],
        [person("user000", uid=["user000", "user100"]), *(person(uid) for uid in later)],
        failing={"(uid=user000)": 50, f"uid=user000,{PEOPLE}": 50},
    )
    result: Final = read_directory(SETTINGS, connection)
    assert isinstance(result, tuple)
    assert [item.group_dn for item in result if isinstance(item, DirectoryError)] == [group_dn("project-a")]
    assert result[1] == team("project-b", *later)


DOMAIN_ROOT: Final = SETTINGS.model_copy(update={"user_search_base": "dc=example,dc=org"})
CHILD_DOMAIN_USER: Final = "uid=carol,dc=child,dc=example,dc=org"


def test_reference_to_a_partition_under_the_base_fails_no_member_outside_it():
    connection: Final = Connection(
        [group(member=[ALICE, BOB, CAROL])],
        [person("alice"), person("bob")],
        references=["ldap://example.org/DC=DomainDnsZones,DC=example,DC=org"],
    )
    assert read_directory(DOMAIN_ROOT, connection) == (team("project-a", "alice", "bob", ignored=(CAROL,)),)


@pytest.mark.parametrize(
    "reference",
    ["ldap://child.example.org/DC=child,DC=example,DC=org??sub", "ldap://example.org/not%20a%20dn"],
    ids=["referred_child_domain", "unparseable_reference"],
)
def test_member_the_search_did_not_return_under_a_reference_fails_only_its_group(reference: str):
    connection: Final = Connection(
        [group("project-a", member=[ALICE, CHILD_DOMAIN_USER]), group("project-b", member=[BOB])],
        [person("alice"), person("bob")],
        references=[reference],
    )
    assert read_directory(DOMAIN_ROOT, connection) == (
        DirectoryError("LDAP member entry is in a referred partition", group_dn("project-a")),
        team("project-b", "bob"),
    )


def test_member_uid_search_that_returns_a_reference_fails_its_groups():
    settings: Final = SETTINGS.model_copy(update={"member_attribute": "memberUid"})
    connection: Final = Connection(
        [group(memberUid=["alice"])], [person("alice")], references=["ldap://example.org/dc=other,dc=org"]
    )
    assert read_directory(settings, connection) == (
        DirectoryError("LDAP search returned a referral or incomplete entry", group_dn("project-a")),
    )


def test_member_uid_values_are_resolved_in_one_batch_and_unknown_names_are_skipped():
    settings: Final = SETTINGS.model_copy(update={"member_attribute": "memberUid"})
    connection: Final = Connection(
        [group(memberUid=["alice", "BOB", "ghost"])], [person("alice"), person("bob"), person("carol")]
    )
    assert read_directory(settings, connection) == (team("project-a", "alice", "bob", ignored=("ghost",)),)
    assert len(member_searches(connection)) == 1


def test_member_uid_lookups_are_batched_into_bounded_or_filters():
    uids: Final = tuple(f"user{index:03d}" for index in range(150))
    settings: Final = SETTINGS.model_copy(update={"member_attribute": "memberUid"})
    connection: Final = Connection([group(memberUid=list(uids))], [person(uid) for uid in uids])
    assert read_directory(settings, connection) == (team("project-a", *uids),)
    searches: Final = member_searches(connection)
    assert len(searches) == 2
    assert max(search.count("(uid=") for search in searches) <= 100


def test_member_uid_lookup_escapes_filter_values():
    settings: Final = SETTINGS.model_copy(update={"member_attribute": "memberUid"})
    connection: Final = Connection(
        [group(memberUid=["alice*)(uid=*"])], [person("alice"), person("x", uid=["alice*)(uid=*"])]
    )
    assert read_directory(settings, connection) == (team("project-a", "x"),)
    assert r"(uid=alice\2a\29\28uid=\2a)" in member_searches(connection)[0]


@pytest.mark.parametrize(
    ("names", "uids"),
    [
        (["alice ", " bob", "carol"], ("alice", "bob", "carol")),
        (["alice\t", "\u00a0bob"], ("alice", "bob")),
        (["weiss", "wei\u00df"], ("weiss", "wei\u00df")),
    ],
    ids=["stray_whitespace", "tab_and_no_break_padding", "sharp_s_twin"],
)
def test_member_uid_names_resolve_to_the_entries_the_server_matched(names: list[str], uids: tuple[str, ...]):
    settings: Final = SETTINGS.model_copy(update={"member_attribute": "memberUid"})
    connection: Final = Connection([group(memberUid=names)], [person(uid) for uid in uids])
    assert read_directory(settings, connection) == (team("project-a", *uids),)


def test_member_uid_batch_over_the_bind_size_limit_falls_back_to_one_search_per_name():
    uids: Final = tuple(f"u{index:02d}" for index in range(1, 31))
    settings: Final = SETTINGS.model_copy(update={"member_attribute": "memberUid"})
    connection: Final = Connection([group(memberUid=list(uids))], [person(uid) for uid in uids], size_limit=20)
    assert read_directory(settings, connection) == (team("project-a", *uids),)
    assert len(member_searches(connection)) <= 1 + len(uids)


def test_member_uid_search_that_keeps_failing_fails_the_group_with_at_most_one_more_search_per_batch():
    uids: Final = tuple(f"u{index:03d}" for index in range(250))
    settings: Final = SETTINGS.model_copy(update={"member_attribute": "memberUid"})
    connection: Final = Connection(
        [group(memberUid=list(uids))],
        [person(uid) for uid in uids],
        failing={"(uid=": LDAPInsufficientAccessRightsResult(result=50)},
    )
    assert read_directory(settings, connection) == (
        DirectoryError("LDAP member search did not complete successfully", group_dn("project-a")),
    )
    assert len(member_searches(connection)) <= 2 * 3


def test_member_uid_search_that_fails_after_a_failed_batch_still_fails_the_group():
    settings: Final = SETTINGS.model_copy(update={"member_attribute": "memberUid"})
    connection: Final = Connection(
        [group(memberUid=["alice", "bob"])],
        [person("alice"), person("bob")],
        failing={"(uid=bob)": LDAPOperationsErrorResult(result=1)},
    )
    assert read_directory(settings, connection) == (
        DirectoryError("LDAP member search did not complete successfully", group_dn("project-a")),
    )


def test_member_uid_the_server_matches_by_a_case_mapping_the_client_lacks_stays_in_a_multi_name_group():
    settings: Final = SETTINGS.model_copy(update={"member_attribute": "memberUid"})
    connection: Final = Connection([group(memberUid=["alice", "ilker"])], [person("alice"), person("\u0130lker")])
    assert read_directory(settings, connection) == (team("project-a", "alice", "\u0130lker"),)


@pytest.mark.parametrize(
    ("member_attribute", "members", "unsearchable"),
    [
        ("memberUid", ["alice", "bob", "srv01"], frozenset[str]()),
        ("member", [ALICE, BOB, f"cn=srv01,{PEOPLE}"], frozenset({"uid"})),
    ],
    ids=["member_uid_search", "member_batch_and_entry_read"],
)
def test_members_the_bind_can_search_but_not_read_by_object_class_resolve_but_are_never_provisioned(
    member_attribute: str, members: list[str], unsearchable: frozenset[str]
):
    settings: Final = SETTINGS.model_copy(update={"member_attribute": member_attribute})
    contact: Final = entry(
        f"cn=srv01,{PEOPLE}",
        cn=["srv01"],
        uid=["srv01"],
        mail=["srv01@example.org"],
        objectClass=["top", "person", "organizationalPerson", "contact"],
    )
    connection: Final = Connection(
        [group(**{member_attribute: members})],
        [person("alice"), person("bob"), contact],
        unreadable=frozenset({"objectclass"}),
        unsearchable=unsearchable,
    )
    users: Final = tuple(
        DirectoryUser(f"{uid}@example.org", dn, provisionable=False)
        for uid, dn in (("alice", ALICE), ("bob", BOB), ("srv01", f"cn=srv01,{PEOPLE}"))
    )
    assert read_directory(settings, connection) == (
        DirectoryGroup("project-a", "project-a", users, group_dn("project-a")),
    )


@pytest.mark.parametrize(
    "unsearchable", [frozenset[str](), frozenset({"objectclass"})], ids=["searchable", "unsearchable"]
)
def test_member_uid_entry_carrying_a_person_and_a_group_class_is_a_member_as_on_the_dn_path(
    unsearchable: frozenset[str],
):
    settings: Final = SETTINGS.model_copy(update={"member_attribute": "memberUid"})
    connection: Final = Connection(
        [group(memberUid=["alice", "bob"])],
        [person("alice", objectClass=["inetOrgPerson", "groupOfNames"]), person("bob")],
        unsearchable=unsearchable,
    )
    assert read_directory(settings, connection) == (team("project-a", "alice", "bob"),)


@pytest.mark.parametrize(
    "unsearchable", [frozenset[str](), frozenset({"objectclass"})], ids=["searchable", "unsearchable"]
)
def test_member_uid_matched_only_by_an_entry_that_is_not_a_user_is_not_a_member(unsearchable: frozenset[str]):
    settings: Final = SETTINGS.model_copy(update={"member_attribute": "memberUid"})
    service: Final = entry(f"uid=svc,{PEOPLE}", uid=["svc"], mail=["svc@example.org"], objectClass=["account"])
    connection: Final = Connection(
        [group(memberUid=["alice", "svc"])], [person("alice"), service], unsearchable=unsearchable
    )
    assert read_directory(settings, connection) == (team("project-a", "alice", ignored=("svc",)),)


def test_member_uid_lookup_attribute_the_server_returns_under_its_primary_name_still_resolves_members():
    settings: Final = SETTINGS.model_copy(update={"member_attribute": "memberUid", "member_lookup_attribute": "userid"})
    connection: Final = Connection(
        [group(memberUid=["alice", "bob", "ghost"])],
        [person("alice"), person("bob"), person("carol")],
        aliases=MappingProxyType({"userid": "uid"}),
    )
    assert read_directory(settings, connection) == (team("project-a", "alice", "bob", ignored=("ghost",)),)


@pytest.mark.parametrize(
    "object_classes",
    [
        ["top", "person", "organizationalPerson", "contact"],
        ["top", "person", "organizationalPerson", "user", "computer"],
    ],
    ids=["contact", "computer"],
)
def test_member_uid_shared_by_an_account_and_a_contact_or_computer_resolves_to_the_account(object_classes: list[str]):
    settings: Final = SETTINGS.model_copy(update={"member_attribute": "memberUid"})
    connection: Final = Connection(
        [group("project-a", memberUid=["alice"])],
        [person("alice"), person("alice-contact", uid=["alice"], objectClass=object_classes)],
    )
    assert read_directory(settings, connection) == (team("project-a", "alice"),)


def test_ambiguous_member_uid_fails_its_group():
    settings: Final = SETTINGS.model_copy(update={"member_attribute": "memberUid"})
    connection: Final = Connection(
        [group("project-a", memberUid=["alice"]), group("project-b", memberUid=["bob"])],
        [person("alice"), person("alice2", uid=["alice"]), person("bob")],
    )
    assert read_directory(settings, connection) == (
        DirectoryError("LDAP member lookup was ambiguous", group_dn("project-a")),
        team("project-b", "bob"),
    )


def test_member_uid_shared_by_two_accounts_fails_its_group_without_searching_the_name_again():
    settings: Final = SETTINGS.model_copy(update={"member_attribute": "memberUid"})
    connection: Final = Connection(
        [group(memberUid=["alice", "bob"])], [person("alice"), person("alice2", uid=["alice"]), person("bob")]
    )
    assert read_directory(settings, connection) == (
        DirectoryError("LDAP member lookup was ambiguous", group_dn("project-a")),
    )
    assert len(member_searches(connection)) == 1


def test_member_uid_listed_with_and_without_padding_is_still_looked_up_in_one_search():
    settings: Final = SETTINGS.model_copy(update={"member_attribute": "memberUid"})
    connection: Final = Connection([group(memberUid=["alice ", "alice", "bob"])], [person("alice"), person("bob")])
    assert read_directory(settings, connection) == (team("project-a", "alice", "bob"),)
    assert len(member_searches(connection)) == 1


def test_member_uid_lookup_attribute_the_bind_can_filter_on_but_not_read_still_resolves_members():
    settings: Final = SETTINGS.model_copy(update={"member_attribute": "memberUid"})
    connection: Final = Connection(
        [group(memberUid=["alice", "bob"])], [person("alice"), person("bob")], unreadable=frozenset({"uid"})
    )
    assert read_directory(settings, connection) == (team("project-a", "alice", "bob"),)


def test_member_uid_batch_whose_lookup_value_search_fails_is_searched_again_one_name_at_a_time():
    settings: Final = SETTINGS.model_copy(update={"member_attribute": "memberUid"})
    without_uid: Final = [
        entry(dn, mail=[f"{name}@example.org"], objectClass=["person"]) for dn, name in ((ALICE, "alice"), (BOB, "bob"))
    ]
    connection: Final = Connection(
        [group(memberUid=["alice", "bob"])],
        [person("alice"), person("bob")],
        unreadable=frozenset({"uid"}),
        failing={"(uid=alice)(uid=bob)": Once(without_uid, LDAPAdminLimitExceededResult(result=11))},
    )
    assert read_directory(settings, connection) == (team("project-a", "alice", "bob"),)
    assert len(member_searches(connection)) == 4


def test_member_uid_matched_only_by_a_contact_never_resolves_to_an_account_spelled_in_another_case():
    settings: Final = SETTINGS.model_copy(update={"member_attribute": "memberUid"})
    contact: Final = person("alice-c", uid=["alice"], objectClass=["top", "person", "organizationalPerson", "contact"])
    connection: Final = Connection(
        [group(memberUid=["Alice", "alice"])], [person("Alice"), contact], case_exact=frozenset({"uid"})
    )
    stored_contact: Final = DirectoryUser("alice-c@example.org", f"uid=alice-c,{PEOPLE}", provisionable=False)
    assert read_directory(settings, connection) == (
        DirectoryGroup("project-a", "project-a", (found("Alice"), stored_contact), group_dn("project-a")),
    )


@pytest.mark.parametrize(
    ("case_exact", "expected"),
    [
        (frozenset({"uid"}), team("project-a", "Alice", "alice")),
        (frozenset(), DirectoryError("LDAP member lookup was ambiguous", group_dn("project-a"))),
    ],
    ids=["case_exact_lookup_attribute", "case_ignore_lookup_attribute"],
)
def test_member_uid_names_differing_only_in_case_resolve_as_the_server_matches_each_name(
    case_exact: frozenset[str], expected: DirectoryGroup | DirectoryError
):
    settings: Final = SETTINGS.model_copy(update={"member_attribute": "memberUid"})
    connection: Final = Connection(
        [group(memberUid=["Alice", "alice"])], [person("Alice"), person("alice")], case_exact=case_exact
    )
    assert read_directory(settings, connection) == (expected,)


@pytest.mark.parametrize(
    ("case_exact", "expected"),
    [
        (frozenset({"uid"}), team("project-a", "alice", ignored=("Alice",))),
        (frozenset(), team("project-a", "alice")),
    ],
    ids=["case_exact_lookup_attribute", "case_ignore_lookup_attribute"],
)
def test_member_uid_spelling_folded_onto_one_entry_resolves_only_when_the_server_matches_it(
    case_exact: frozenset[str], expected: DirectoryGroup
):
    settings: Final = SETTINGS.model_copy(update={"member_attribute": "memberUid"})
    connection: Final = Connection([group(memberUid=["Alice", "alice"])], [person("alice")], case_exact=case_exact)
    assert read_directory(settings, connection) == (expected,)


def test_users_matching_keeps_only_dns_the_server_side_filter_accepts():
    connection: Final = Connection(
        [], [person("alice", employeeType=["staff"]), person("bob", employeeType=["contractor"])]
    )
    assert users_matching(SETTINGS, "(employeeType=staff)", (ALICE, BOB), connection, Event()) == frozenset({ALICE})


def test_users_matching_reports_a_failed_search():
    connection: Final = Connection([], [person("alice")], failing={"(employeeType=staff)": 50})
    assert users_matching(SETTINGS, "(employeeType=staff)", (ALICE,), connection, Event()) == DirectoryError(
        "LDAP member search did not complete successfully"
    )


def test_start_tls_failure_prevents_search_and_closes_connection():
    connection: Final = Connection([group(member=[])], tls_ok=False)
    assert read_directory(SETTINGS.model_copy(update={"start_tls": True}), connection) == DirectoryError(
        "LDAP TLS negotiation failed"
    )
    assert connection.closed


def test_disabled_configuration_needs_no_connection_details():
    assert not LDAPSyncSettings(enabled=False).enabled


@pytest.mark.parametrize(
    "updates",
    [
        {"server_url": "https://example.org"},
        {"server_url": "ldap://user:password@example.org"},
        {"bind_dn": "cn=admin", "bind_password": "password", "start_tls": False},
        {"group_id_attribute": "cn)(uid=*"},
        {"litellm_match_field": "user_role"},
        {"interval_minutes": 0},
        {"interval_minutes": 4.9},
        {"user_id_attribute": "uid"},
        {"user_email_attribute": "mail"},
        {"provision_filter": "(employeeType=staff)"},
        {"provision_users": True, "user_id_attribute": "uid)(cn=*", "litellm_match_field": "user_email"},
        {"provision_users": True, "litellm_match_field": "user_email"},
        {"provision_users": True, "litellm_match_field": "sso_user_id"},
        {"provision_users": True, "litellm_match_field": "user_id", "user_id_attribute": "cn"},
        {
            "provision_users": True,
            "litellm_match_field": "user_email",
            "user_id_attribute": "uid",
            "user_email_attribute": "otherMail",
        },
    ],
)
def test_invalid_configuration_is_rejected(updates: Mapping[str, object]):
    with pytest.raises(ValidationError):
        LDAPSyncSettings.model_validate({**SETTINGS.model_dump(), **updates})


@pytest.mark.parametrize(
    "updates",
    [
        {"provision_users": True, "litellm_match_field": "user_id"},
        {"provision_users": True, "litellm_match_field": "user_id", "user_id_attribute": "MAIL"},
        {"provision_users": True, "user_id_attribute": "uid", "user_email_attribute": "mail"},
        {"provision_users": True, "litellm_match_field": "sso_user_id", "user_id_attribute": "uid"},
        {"provision_users": True, "litellm_match_field": "user_id", "provision_filter": "(employeeType=staff)"},
    ],
)
def test_provisioning_configuration_that_fills_the_matched_field_is_accepted(updates: Mapping[str, object]):
    assert LDAPSyncSettings.model_validate({**SETTINGS.model_dump(), **updates}).provision_users


@pytest.mark.parametrize(
    "updates,message",
    [
        ({"bind_dn": "cn=admin", "start_tls": False}, "require TLS"),
        ({}, "bind_dn and bind_password must be configured together"),
    ],
)
def test_invalid_configuration_errors_do_not_expose_bind_password(updates: Mapping[str, object], message: str):
    password: Final = "qa-secret-42"
    with pytest.raises(ValidationError, match=message) as error:
        LDAPSyncSettings.model_validate(
            {**SETTINGS.model_dump(exclude_unset=True), **updates, "bind_password": password}
        )
    assert password not in str(error.value)


def test_cancelled_reader_stops_before_opening_ldap():
    cancellation: Final = Event()
    cancellation.set()
    connection: Final = Connection([group(member=[])])
    result: Final = read_directory(SETTINGS, connection, cancellation)
    assert isinstance(result, DirectoryError)
    assert not connection.closed
    assert connection.searches == []


def test_cancellation_after_a_member_search_stops_remaining_lookups_and_closes_connection():
    cancellation: Final = Event()
    connection: Final = Connection(
        [group(member=[ALICE, group_dn("staff")])],
        [person("alice"), person("bob"), group("staff", member=[BOB])],
        stop_after_search=cancellation,
    )
    result: Final = read_directory(SETTINGS, connection, cancellation)
    assert result == (DirectoryError("LDAP read failed (InterruptedError)", group_dn("project-a")),)
    assert len(member_searches(connection)) == 1
    assert connection.closed


def test_cancellation_during_paged_snapshot_discards_results_before_membership_reads():
    cancellation: Final = Event()

    def pages() -> Iterable[Entry]:
        cancellation.set()
        yield group(member=[ALICE])
        pytest.fail("LDAP snapshot should stop consuming pages after cancellation")

    connection: Final = Connection(pages())
    result: Final = read_directory(SETTINGS, connection, cancellation)
    assert isinstance(result, DirectoryError)
    assert member_searches(connection) == []
    assert connection.closed


@pytest.mark.parametrize(
    "url, ssl_enabled, port",
    [("ldaps://directory.example.org", True, 636), ("ldap://directory.example.org:1389", False, 1389)],
)
def test_real_ldap_client_constructor_verifies_tls_and_disables_referrals(url: str, ssl_enabled: bool, port: int):
    pytest.importorskip("ldap3")
    client: Final = open_ldap_connection(SETTINGS.model_copy(update={"server_url": url}))
    assert client.server.tls.validate == ssl.CERT_REQUIRED
    assert client.server.ssl is ssl_enabled
    assert client.server.port == port
    assert client.auto_referrals is False


@pytest.mark.parametrize("invalid_id", [(), ("",), ("one", "two")])
def test_multiple_malformed_group_ids_do_not_block_healthy_groups(invalid_id: tuple[str, ...]):
    connection: Final = Connection(
        [
            entry("cn=broken-a", cn=invalid_id, member=[ALICE]),
            entry("cn=broken-b", cn=invalid_id, member=[ALICE]),
            group("healthy", member=[ALICE]),
        ],
        [person("alice")],
    )
    result: Final = read_directory(SETTINGS, connection)
    assert isinstance(result, tuple)
    assert len(result) == 3
    assert all(isinstance(item, DirectoryError) for item in result[:2])
    assert result[2] == team("healthy", "alice")
    assert connection.closed


@pytest.mark.parametrize("dry_run", [False, True])
def test_anonymous_sync_rejects_unprotected_directory_responses(dry_run: bool):
    with pytest.raises(ValidationError, match="TLS"):
        LDAPSyncSettings.model_validate({**SETTINGS.model_dump(), "start_tls": False, "dry_run": dry_run})


@pytest.mark.parametrize(
    "url,start_tls", [("ldaps://directory.example.org", False), ("ldap://directory.example.org", True)]
)
def test_anonymous_sync_accepts_verified_encrypted_transport(url: str, start_tls: bool):
    settings: Final = LDAPSyncSettings.model_validate(
        {**SETTINGS.model_dump(), "server_url": url, "start_tls": start_tls}
    )
    client: Final = open_ldap_connection(settings)
    assert client.server.tls.validate == ssl.CERT_REQUIRED
    assert client.server.ssl or settings.start_tls


def test_real_client_leaves_ranged_memberships_to_the_explicit_range_loop():
    client: Final = open_ldap_connection(SETTINGS)
    assert client.auto_range is False
