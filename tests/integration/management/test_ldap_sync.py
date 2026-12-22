"""LDAP group sync against a scripted LDAPS peer that answers like Active Directory.

One sync run per proxy. Proxy A uses only the original `ldap_sync` keys and covers nested groups (including a
cycle, a group reached by two paths, and a nested group outside the group base), member lists served in 1,500-value
ranges, a ranged group whose second range fails, and members the bind can read but not search for. Proxy B turns
on provisioning for members with no LiteLLM user. Proxy C runs at the shortest interval, where a ranged group that
takes minutes to read must not hold back the other groups and still syncs once its read finishes. Proxy D syncs
`memberUid` groups through a lookup attribute alias that the server answers under its primary name, including names
stored with stray whitespace.
"""

import os
import uuid
from collections.abc import Iterator, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final

import pytest
import yaml
from pydantic import BaseModel, ConfigDict, JsonValue

from tests.integration._support.client import Gateway, eventually, held
from tests.integration._support.database import write_rows
from tests.integration._support.ldap import DirectoryEntry, LDAPPeer, LDAPRequest
from tests.integration._support.process import OwnedState, graceful_stop_seconds, owned_proxy

SUFFIX: Final = "DC=example,DC=test"
PEOPLE: Final = f"OU=people,{SUFFIX}"
GROUPS: Final = f"OU=groups,{SUFFIX}"
ELSEWHERE: Final = f"OU=elsewhere,{SUFFIX}"
RESTRICTED: Final = f"OU=restricted,{PEOPLE}"
RESTRICTED_USERS: Final = ("rita", "ryan")
BIND_DN: Final = f"CN=litellm-sync,{SUFFIX}"
BIND_PASSWORD: Final = uuid.uuid4().hex
RANGE_SIZE: Final = 1500
BULK_USERS: Final = tuple(f"bulk-{index:04d}" for index in range(3200))
BROKEN: Final = "ldap-big-broken"
SELECTED: Final = (
    "ldap-direct",
    "ldap-proj",
    "ldap-big",
    BROKEN,
    "ldap-cycle-a",
    "ldap-diamond",
    "ldap-with-foreign",
    "ldap-twins",
    "ldap-restricted",
)
TWINS: Final = MappingProxyType({"max-weiss": "Max Weiss", "max-weisz": "Max Wei\u00df"})
SYNC_SECONDS: Final = 240
SETTLE_SECONDS: Final = 15
GATE_SECONDS: Final = 120
SLOW_BIG: Final = "ldap-slow-big"
SLOW_SMALL: Final = "ldap-slow-small"
SLOW_MEMBERS: Final = tuple(f"slow-{index:02d}" for index in range(60))
KEEPERS: Final = ("keeper-1", "keeper-2")
SLOW_RANGE_SIZE: Final = 5
SLOW_RANGE_SECONDS: Final = 20.0
SLOW_READ_SECONDS: Final = (len(SLOW_MEMBERS) // SLOW_RANGE_SIZE - 1) * SLOW_RANGE_SECONDS
TEAM_KEYS_SQL: Final = """
SELECT token FROM "LiteLLM_VerificationToken" WHERE team_id = %s
"""
SEED_USERS_SQL: Final = """
INSERT INTO "LiteLLM_UserTable" (user_id, user_role, models)
SELECT user_id, 'internal_user', ARRAY[]::text[] FROM unnest(string_to_array(%s, ',')) AS user_id
"""
SEEDED_USERS_SQL: Final = """
SELECT count(*)::int AS users FROM "LiteLLM_UserTable" WHERE user_id = ANY(string_to_array(%s, ','))
"""
OWNED_PROXY_SECONDS: Final = int(2 * graceful_stop_seconds() + SYNC_SECONDS + GATE_SECONDS + 6 * SETTLE_SECONDS)

pytestmark: Final = pytest.mark.timeout(OWNED_PROXY_SECONDS)


def _person_dn(uid: str, container: str = PEOPLE) -> str:
    return f"CN={uid},{container}"


def _group_dn(name: str, container: str = GROUPS) -> str:
    return f"CN={name},{container}"


def _person(uid: str, *extra: tuple[str, str], container: str = PEOPLE) -> DirectoryEntry:
    return DirectoryEntry(
        _person_dn(uid, container),
        MappingProxyType(
            {
                "objectClass": ("top", "person", "organizationalPerson", "user"),
                "cn": (uid,),
                "uid": (uid,),
                "mail": (f"{uid}@example.test",),
                **{name: (value,) for name, value in extra},
            }
        ),
    )


def _named_person(uid: str, cn: str) -> DirectoryEntry:
    return DirectoryEntry(
        f"CN={cn},{PEOPLE}",
        MappingProxyType(
            {
                "objectClass": ("top", "person", "organizationalPerson", "user"),
                "cn": (cn,),
                "uid": (uid,),
                "mail": (f"{uid}@example.test",),
            }
        ),
    )


def _not_an_account(uid: str, classes: tuple[str, ...]) -> DirectoryEntry:
    return DirectoryEntry(
        _person_dn(uid),
        MappingProxyType({"objectClass": classes, "cn": (uid,), "uid": (uid,), "mail": (f"{uid}@example.test",)}),
    )


def _group(name: str, members: tuple[str, ...], container: str = GROUPS) -> DirectoryEntry:
    return DirectoryEntry(
        _group_dn(name, container),
        MappingProxyType({"objectClass": ("top", "group"), "cn": (name,), "member": members}),
    )


def _posix_group(name: str, member_uids: tuple[str, ...]) -> DirectoryEntry:
    return DirectoryEntry(
        _group_dn(name),
        MappingProxyType({"objectClass": ("top", "posixGroup"), "cn": (name,), "memberUid": member_uids}),
    )


def _container(dn: str) -> DirectoryEntry:
    return DirectoryEntry(dn, MappingProxyType({"objectClass": ("top", "organizationalUnit")}))


CONTAINERS: Final = (
    DirectoryEntry(SUFFIX, MappingProxyType({"objectClass": ("top", "domain"), "dc": ("example",)})),
    _container(PEOPLE),
    _container(GROUPS),
    _container(ELSEWHERE),
    _container(RESTRICTED),
)
NESTED_DIRECTORY: Final = (
    *CONTAINERS,
    _person("alice"),
    _person("bob"),
    *(_person(uid) for uid in BULK_USERS),
    _group("ldap-direct", (_person_dn("alice"), _person_dn("bob"))),
    _group("ldap-proj", (_person_dn("alice"), _group_dn("ldap-staff"))),
    _group("ldap-staff", (_person_dn("bob"),)),
    _group("ldap-big", tuple(_person_dn(uid) for uid in BULK_USERS)),
    _group(BROKEN, tuple(_person_dn(uid) for uid in BULK_USERS)),
    _group("ldap-cycle-a", (_group_dn("ldap-cycle-b"),)),
    _group("ldap-cycle-b", (_group_dn("ldap-cycle-a"), _person_dn("bob"))),
    _group("ldap-diamond", (_group_dn("ldap-left"), _group_dn("ldap-right"))),
    _group("ldap-left", (_group_dn("ldap-shared"),)),
    _group("ldap-right", (_group_dn("ldap-right-inner"),)),
    _group("ldap-right-inner", (_group_dn("ldap-shared"),)),
    _group("ldap-shared", (_person_dn("alice"),)),
    _group("ldap-with-foreign", (_person_dn("alice"), _group_dn("ldap-foreign", ELSEWHERE))),
    _group("ldap-foreign", (_person_dn("bob"),), ELSEWHERE),
    _group("ldap-outsider", (_person_dn("alice"), _person_dn("bob"))),
    *(_named_person(uid, cn) for uid, cn in TWINS.items()),
    _group("ldap-twins", tuple(f"CN={cn},{PEOPLE}" for cn in TWINS.values())),
    *(_person(uid, container=RESTRICTED) for uid in RESTRICTED_USERS),
    _group("ldap-restricted", tuple(_person_dn(uid, RESTRICTED) for uid in RESTRICTED_USERS)),
)
PROVISIONING_DIRECTORY: Final = (
    *CONTAINERS,
    _person("carol"),
    _person("dave", ("description", "disabled")),
    _group("ldap-new-joiners", (_person_dn("carol"), _person_dn("dave"))),
)
CONTACT: Final = ("top", "person", "organizationalPerson", "contact")
COMPUTER: Final = ("top", "person", "organizationalPerson", "user", "computer")
NOT_ACCOUNTS: Final = MappingProxyType({"kim": CONTACT, "srv-01": COMPUTER, "lou": CONTACT, "srv-02": COMPUTER})
MATCHED_NOT_ACCOUNTS: Final = ("kim", "srv-01")
MIXED: Final = "ldap-mixed"
MIXED_DIRECTORY: Final = (
    *CONTAINERS,
    _person("gina"),
    *(_not_an_account(uid, classes) for uid, classes in NOT_ACCOUNTS.items()),
    _group(MIXED, tuple(_person_dn(uid) for uid in ("gina", *NOT_ACCOUNTS))),
)
POSIX_ALIAS: Final = "ldap-posix-alias"
POSIX_SPACES: Final = "ldap-posix-spaces"
POSIX_USERS: Final = ("pat", "quinn", "rae", "sam", "tess")
POSIX_DIRECTORY: Final = (
    *CONTAINERS,
    *(_person(uid) for uid in POSIX_USERS),
    _posix_group(POSIX_ALIAS, ("pat", "quinn")),
    _posix_group(POSIX_SPACES, ("rae ", " sam", "tess")),
)
SLOW_DIRECTORY: Final = (
    *CONTAINERS,
    *(_person(uid) for uid in ("erin", *SLOW_MEMBERS)),
    _group(SLOW_BIG, tuple(_person_dn(uid) for uid in SLOW_MEMBERS)),
    _group(SLOW_SMALL, (_person_dn("erin"),)),
)
SHARED_SETTINGS: Final[Mapping[str, JsonValue]] = MappingProxyType(
    {
        "enabled": True,
        "bind_dn": BIND_DN,
        "bind_password": BIND_PASSWORD,
        "group_search_base": "ou=groups,dc=example,dc=test",
        "user_search_base": "ou=people,dc=example,dc=test",
        "member_attribute": "member",
        "user_match_attribute": "uid",
        "litellm_match_field": "user_id",
        "interval_minutes": 30,
        "timeout_seconds": 120,
    }
)
NESTED_SETTINGS: Final[Mapping[str, JsonValue]] = MappingProxyType(
    {**SHARED_SETTINGS, "group_filter": "(|" + "".join(f"(cn={name})" for name in SELECTED) + ")"}
)
PROVISIONING_SETTINGS: Final[Mapping[str, JsonValue]] = MappingProxyType(
    {
        **SHARED_SETTINGS,
        "group_filter": "(cn=ldap-new-joiners)",
        "user_email_attribute": "mail",
        "provision_users": True,
        "provision_filter": "(!(description=disabled))",
    }
)
MIXED_SETTINGS: Final[Mapping[str, JsonValue]] = MappingProxyType(
    {
        **SHARED_SETTINGS,
        "group_filter": f"(cn={MIXED})",
        "user_email_attribute": "mail",
        "provision_users": True,
    }
)
POSIX_SETTINGS: Final[Mapping[str, JsonValue]] = MappingProxyType(
    {
        **SHARED_SETTINGS,
        "group_filter": f"(|(cn={POSIX_ALIAS})(cn={POSIX_SPACES}))",
        "member_attribute": "memberUid",
        "member_lookup_attribute": "userid",
    }
)
SLOW_SETTINGS: Final[Mapping[str, JsonValue]] = MappingProxyType(
    {**SHARED_SETTINGS, "interval_minutes": 5, "group_filter": f"(|(cn={SLOW_BIG})(cn={SLOW_SMALL}))"}
)


class _Member(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    user_id: str | None = None


class _TeamInfo(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    members_with_roles: tuple[_Member, ...] = ()


class _Team(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    team_info: _TeamInfo


class _User(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    user_id: str
    user_email: str | None = None
    user_role: str | None = None
    metadata: dict[str, JsonValue] | None = None
    key_count: int = 0


class _Users(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    users: tuple[_User, ...]


@dataclass(frozen=True, slots=True)
class SyncedDirectory:
    proxy: Gateway
    peer: LDAPPeer
    broken_roster_before_sync: frozenset[str]


@dataclass(frozen=True, slots=True)
class SlowGroupDirectory:
    proxy: Gateway
    big_roster_before_sync: frozenset[str]
    big_keys_before_sync: frozenset[str]


@dataclass(frozen=True, slots=True)
class Booted:
    proxy: Gateway


@dataclass(frozen=True, slots=True)
class BootFailed:
    reason: str


def _config(directory: Path, peer: LDAPPeer, settings: Mapping[str, JsonValue]) -> Path:
    path: Final = directory / f"ldap-sync-{peer.port}.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "model_list": [],
                "general_settings": {
                    "master_key": "os.environ/LITELLM_MASTER_KEY",
                    "database_url": "os.environ/DATABASE_URL",
                    "coordination_redis": {"host": "os.environ/REDIS_HOST", "port": "os.environ/REDIS_PORT"},
                    "ldap_sync": {**settings, "server_url": peer.url, "ca_cert_path": str(peer.ca_cert_path)},
                },
            },
            sort_keys=False,
        )
    )
    return path


def _members(proxy: Gateway, team_id: str) -> frozenset[str] | None:
    response: Final = proxy.request("GET", "/team/info", params={"team_id": team_id})
    if response.status_code == 404:
        return None
    assert response.status_code == 200, f"/team/info {team_id}: {response.status_code} {response.text}"
    members: Final = _Team.model_validate_json(response.content).team_info.members_with_roles
    return frozenset(member.user_id for member in members if member.user_id is not None)


def _users(proxy: Gateway, user_ids: tuple[str, ...]) -> Mapping[str, _User]:
    response: Final = proxy.request("GET", "/user/list", params={"user_ids": ",".join(user_ids), "page_size": "100"})
    assert response.status_code == 200, f"/user/list: {response.status_code} {response.text}"
    return MappingProxyType({user.user_id: user for user in _Users.model_validate_json(response.content).users})


def _difference(observed: frozenset[str] | None, expected: frozenset[str]) -> str | None:
    if observed == expected:
        return None
    if observed is None:
        return "the team does not exist, so the sync skipped the group"
    return (
        f"{len(observed)} members instead of {len(expected)}, missing {sorted(expected - observed)[:5]}, "
        f"unexpected {sorted(observed - expected)[:5]}"
    )


def _assert_team(proxy: Gateway, team_id: str, expected: frozenset[str], *, seconds: float = SETTLE_SECONDS) -> None:
    observed: Final = eventually(
        lambda: _members(proxy, team_id),
        lambda members: members == expected,
        seconds=seconds,
        return_last_on_timeout=True,
    )
    difference: Final = _difference(observed, expected)
    assert difference is None, f"team {team_id}: {difference}"


def _seed_users(proxy: Gateway, user_ids: tuple[str, ...]) -> None:
    write_rows(SEED_USERS_SQL, (",".join(user_ids),), database_url=proxy.database_url)
    seeded: Final = proxy.rows(SEEDED_USERS_SQL, (",".join(user_ids),))
    assert seeded == [{"users": len(user_ids)}], seeded


def _seed_team(proxy: Gateway, team_id: str, user_ids: tuple[str, ...]) -> frozenset[str]:
    proxy.post(
        "/team/new",
        {
            "team_id": team_id,
            "team_alias": team_id,
            "members_with_roles": [{"role": "user", "user_id": user_id} for user_id in user_ids],
        },
    )
    roster: Final = _members(proxy, team_id)
    assert roster is not None and roster >= frozenset(user_ids), roster
    return roster


def _team_keys(proxy: Gateway, team_id: str) -> frozenset[str]:
    return frozenset(str(row["token"]) for row in proxy.rows(TEAM_KEYS_SQL, (team_id,)))


def _small_team_reconciled(members: frozenset[str] | None) -> bool:
    return members is not None and "erin" in members and "frank" not in members


def _big_team_state(slow_group: SlowGroupDirectory) -> tuple[frozenset[str] | None, bool]:
    return (
        _members(slow_group.proxy, SLOW_BIG),
        _team_keys(slow_group.proxy, SLOW_BIG) == slow_group.big_keys_before_sync,
    )


def _searches(requests: tuple[LDAPRequest, ...], text: str) -> tuple[LDAPRequest, ...]:
    return tuple(request for request in requests if request.operation == "search" and request.mentions(text))


def _boot_failure(logs: frozenset[Path]) -> str:
    lines: Final = tuple(line for path in sorted(logs) for line in path.read_text(errors="replace").splitlines())
    start: Final = next(
        (index for index, line in enumerate(lines) if "validation error" in line and "LDAPSyncSettings" in line), None
    )
    excerpt: Final = lines[-20:] if start is None else lines[start : start + 12]
    return "The proxy with provisioning keys in ldap_sync did not boot:\n" + "\n".join(excerpt)


def _boot(stack: ExitStack, gateway: Gateway, directory: Path, config: Path) -> Booted | BootFailed:
    results: Final = Path(os.environ.get("INTEGRATION_RESULTS_DIR", str(directory)))
    earlier: Final = frozenset(results.glob("owned-proxy-*.log"))
    try:
        return Booted(stack.enter_context(owned_proxy(gateway, directory, {}, config=config, state=OwnedState.PRIVATE)))
    except AssertionError:
        return BootFailed(_boot_failure(frozenset(results.glob("owned-proxy-*.log")) - earlier))


@pytest.fixture(scope="module")
def synced(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[SyncedDirectory]:
    directory: Final = tmp_path_factory.mktemp("ldap-sync-nested")
    with (
        LDAPPeer(
            directory,
            NESTED_DIRECTORY,
            bind_dn=BIND_DN,
            bind_password=BIND_PASSWORD,
            range_size=RANGE_SIZE,
            failing_range_reads=(_group_dn(BROKEN),),
            gate_base=GROUPS,
            unsearchable=MappingProxyType({"cn": RESTRICTED}),
        ) as peer,
        owned_proxy(
            session_gateway,
            directory,
            {},
            config=_config(directory, peer, NESTED_SETTINGS),
            state=OwnedState.PRIVATE,
        ) as proxy,
    ):
        _seed_users(proxy, ("alice", "bob", *TWINS, *RESTRICTED_USERS, *BULK_USERS))
        proxy.post(
            "/team/new",
            {"team_id": BROKEN, "team_alias": BROKEN, "members_with_roles": [{"role": "user", "user_id": "alice"}]},
        )
        broken_roster: Final = _members(proxy, BROKEN)
        assert broken_roster is not None and "alice" in broken_roster, broken_roster
        peer.wait_for_gate(GATE_SECONDS)
        peer.open_gate()
        eventually(
            lambda: _members(proxy, "ldap-direct"), lambda members: members == {"alice", "bob"}, seconds=SYNC_SECONDS
        )
        yield SyncedDirectory(proxy, peer, broken_roster)


@pytest.fixture(scope="module")
def slow_group(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[SlowGroupDirectory]:
    directory: Final = tmp_path_factory.mktemp("ldap-sync-slow-group")
    with (
        LDAPPeer(
            directory,
            SLOW_DIRECTORY,
            bind_dn=BIND_DN,
            bind_password=BIND_PASSWORD,
            range_size=SLOW_RANGE_SIZE,
            gate_base=GROUPS,
            slow_bases=MappingProxyType({_group_dn(SLOW_BIG): SLOW_RANGE_SECONDS}),
        ) as peer,
        owned_proxy(
            session_gateway,
            directory,
            {},
            config=_config(directory, peer, SLOW_SETTINGS),
            state=OwnedState.PRIVATE,
        ) as proxy,
    ):
        _seed_users(proxy, ("erin", "frank", *KEEPERS, *SLOW_MEMBERS))
        _seed_team(proxy, SLOW_SMALL, ("frank",))
        big_roster: Final = _seed_team(proxy, SLOW_BIG, KEEPERS)
        proxy.post("/key/generate", {"team_id": SLOW_BIG, "user_id": KEEPERS[0]})
        big_keys: Final = _team_keys(proxy, SLOW_BIG)
        assert len(big_keys) == 1, len(big_keys)
        peer.wait_for_gate(GATE_SECONDS)
        peer.open_gate()
        yield SlowGroupDirectory(proxy, big_roster, big_keys)


@pytest.fixture(scope="module")
def provisioning(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Booted | BootFailed]:
    directory: Final = tmp_path_factory.mktemp("ldap-sync-provisioning")
    with (
        LDAPPeer(directory, PROVISIONING_DIRECTORY, bind_dn=BIND_DN, bind_password=BIND_PASSWORD) as peer,
        ExitStack() as stack,
    ):
        yield _boot(stack, session_gateway, directory, _config(directory, peer, PROVISIONING_SETTINGS))


@pytest.fixture(scope="module")
def mixed(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    directory: Final = tmp_path_factory.mktemp("ldap-sync-mixed")
    with (
        LDAPPeer(directory, MIXED_DIRECTORY, bind_dn=BIND_DN, bind_password=BIND_PASSWORD, gate_base=GROUPS) as peer,
        owned_proxy(
            session_gateway,
            directory,
            {},
            config=_config(directory, peer, MIXED_SETTINGS),
            state=OwnedState.PRIVATE,
        ) as proxy,
    ):
        _seed_users(proxy, MATCHED_NOT_ACCOUNTS)
        _ = _seed_team(proxy, MIXED, ("srv-01",))
        peer.wait_for_gate(GATE_SECONDS)
        peer.open_gate()
        yield proxy


@pytest.fixture(scope="module")
def posix(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    directory: Final = tmp_path_factory.mktemp("ldap-sync-posix")
    with (
        LDAPPeer(
            directory,
            POSIX_DIRECTORY,
            bind_dn=BIND_DN,
            bind_password=BIND_PASSWORD,
            gate_base=GROUPS,
            attribute_aliases=MappingProxyType({"userid": "uid"}),
        ) as peer,
        owned_proxy(
            session_gateway,
            directory,
            {},
            config=_config(directory, peer, POSIX_SETTINGS),
            state=OwnedState.PRIVATE,
        ) as proxy,
    ):
        _seed_users(proxy, POSIX_USERS)
        peer.wait_for_gate(GATE_SECONDS)
        peer.open_gate()
        yield proxy


def _booted(provisioning: Booted | BootFailed) -> Gateway:
    match provisioning:
        case Booted(proxy=proxy):
            return proxy
        case BootFailed(reason=reason):
            pytest.fail(reason, pytrace=False)


def _provisioned_roster(proxy: Gateway) -> frozenset[str] | None:
    return eventually(
        lambda: _members(proxy, "ldap-new-joiners"),
        lambda members: members is not None and "carol" in members,
        seconds=SYNC_SECONDS,
        return_last_on_timeout=True,
    )


def test_flat_group_gets_its_direct_members(synced: SyncedDirectory) -> None:
    assert _members(synced.proxy, "ldap-direct") == {"alice", "bob"}


def test_nested_group_members_join_the_parent_team(synced: SyncedDirectory) -> None:
    _assert_team(synced.proxy, "ldap-proj", frozenset({"alice", "bob"}))


def test_every_range_of_a_large_group_joins_the_team(synced: SyncedDirectory) -> None:
    _assert_team(synced.proxy, "ldap-big", frozenset(BULK_USERS))


def test_members_of_a_large_group_the_batched_search_returns_are_never_read_one_by_one(synced: SyncedDirectory) -> None:
    _assert_team(synced.proxy, "ldap-big", frozenset(BULK_USERS))
    entry_reads: Final = tuple(
        request for request in synced.peer.requests() if request.scope == "base" and request.mentions("bulk-")
    )
    assert entry_reads == (), f"{len(entry_reads)} member entries read one by one, first {entry_reads[:2]}"


def test_failed_range_read_leaves_the_team_roster_unchanged(synced: SyncedDirectory) -> None:
    before: Final = synced.broken_roster_before_sync
    roster: Final = held(
        lambda: _members(synced.proxy, BROKEN), lambda members: members == before, holding=SETTLE_SECONDS
    )
    assert roster is not None and "alice" in roster, roster


def test_group_cycle_terminates_with_each_member_once(synced: SyncedDirectory) -> None:
    _assert_team(synced.proxy, "ldap-cycle-a", frozenset({"bob"}))


def test_group_reached_by_two_paths_is_read_once(synced: SyncedDirectory) -> None:
    _assert_team(synced.proxy, "ldap-diamond", frozenset({"alice"}))
    shared_reads: Final = _searches(synced.peer.requests(), "ldap-shared")
    assert len(shared_reads) == 1, shared_reads


def test_nested_group_outside_the_group_base_is_never_read(synced: SyncedDirectory) -> None:
    _assert_team(synced.proxy, "ldap-with-foreign", frozenset({"alice"}))
    requests: Final = synced.peer.requests()
    assert _searches(requests, "ldap-with-foreign"), requests
    assert _searches(requests, "ou=elsewhere") + _searches(requests, "ldap-foreign") == ()


def test_unselected_group_is_never_read(synced: SyncedDirectory) -> None:
    requests: Final = synced.peer.requests()
    assert _searches(requests, "ldap-direct"), requests
    assert _searches(requests, "ldap-outsider") == ()


def test_member_dns_the_directory_keeps_apart_join_the_team_as_separate_users(synced: SyncedDirectory) -> None:
    _assert_team(synced.proxy, "ldap-twins", frozenset(TWINS))


def test_members_the_bind_can_read_but_not_search_for_join_the_team(synced: SyncedDirectory) -> None:
    _assert_team(synced.proxy, "ldap-restricted", frozenset(RESTRICTED_USERS))


def test_member_uid_lookup_attribute_the_server_returns_under_its_primary_name_resolves_members(posix: Gateway) -> None:
    _assert_team(posix, POSIX_ALIAS, frozenset({"pat", "quinn"}), seconds=SYNC_SECONDS)


def test_member_uid_values_stored_with_stray_whitespace_join_the_team(posix: Gateway) -> None:
    _assert_team(posix, POSIX_SPACES, frozenset({"rae", "sam", "tess"}), seconds=SYNC_SECONDS)


def test_provisioning_creates_a_member_with_no_user_and_adds_them_to_the_team(
    provisioning: Booted | BootFailed,
) -> None:
    proxy: Final = _booted(provisioning)
    roster: Final = _provisioned_roster(proxy)
    assert roster is not None and "carol" in roster, _difference(roster, frozenset({"carol"}))
    carol: Final = _users(proxy, ("carol",)).get("carol")
    assert carol is not None
    assert (carol.user_email, carol.user_role, carol.key_count) == ("carol@example.test", "internal_user", 0)
    assert (carol.metadata or {}).get("created_via") == "ldap_sync", carol.metadata


def test_provision_filter_keeps_an_excluded_member_out(provisioning: Booted | BootFailed) -> None:
    proxy: Final = _booted(provisioning)
    roster: Final = _provisioned_roster(proxy)
    users: Final = _users(proxy, ("carol", "dave"))
    assert "carol" in users and "dave" not in users, sorted(users)
    difference: Final = _difference(roster, frozenset({"carol"}))
    assert difference is None, f"team ldap-new-joiners: {difference}"


def test_existing_users_matching_a_contact_or_computer_keep_their_team_and_neither_is_ever_provisioned(
    mixed: Gateway,
) -> None:
    _assert_team(mixed, MIXED, frozenset({"gina", *MATCHED_NOT_ACCOUNTS}), seconds=SYNC_SECONDS)
    unmatched: Final = tuple(uid for uid in NOT_ACCOUNTS if uid not in MATCHED_NOT_ACCOUNTS)
    assert not _users(mixed, unmatched), sorted(_users(mixed, unmatched))


def test_small_group_syncs_while_a_slow_group_is_read_and_the_slow_group_syncs_when_its_read_finishes(
    slow_group: SlowGroupDirectory,
) -> None:
    small: Final = eventually(
        lambda: _members(slow_group.proxy, SLOW_SMALL),
        _small_team_reconciled,
        seconds=SYNC_SECONDS,
        return_last_on_timeout=True,
    )
    assert _small_team_reconciled(small), f"{SLOW_SMALL} lists {sorted(small or ())}, erin should replace frank"
    unchanged: Final = (slow_group.big_roster_before_sync, True)
    while_read: Final = held(lambda: _big_team_state(slow_group), lambda state: state == unchanged, holding=5)
    assert while_read == unchanged, while_read
    _assert_team(slow_group.proxy, SLOW_BIG, frozenset(SLOW_MEMBERS), seconds=SLOW_READ_SECONDS + SETTLE_SECONDS)
    assert not _team_keys(slow_group.proxy, SLOW_BIG), "the removed member kept a key for the slow group's team"
