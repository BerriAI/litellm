import os
from concurrent.futures import ThreadPoolExecutor
from typing import Final
from uuid import uuid4

import pytest

from litellm.proxy.agent_discovery.contracts import Agent, Page, Source, parse
from litellm.proxy.agent_discovery.inventory import Inventory

pytestmark = pytest.mark.skipif(
    os.environ.get("DISCOVERY_TEST_DB") != "disposable",
    reason="requires the isolated database in check_db.sh",
)


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DISCOVERY_INSTALLATION", str(OWNER))
    if (
        os.environ["DISCOVERY_DATABASE_URL"]
        != f"postgresql://discovery_demo@localhost:56347/discovery_test?host={os.environ['PGHOST']}"
    ):
        raise RuntimeError("Requires the isolated discovery database")
    db = Inventory.from_env()
    with db.connection() as conn:
        assert conn.execute("SELECT current_database()").fetchone()["current_database"] == "discovery_test"
    db.install()
    try:
        yield db
    finally:
        with db.connection() as conn:
            conn.execute("TRUNCATE discovery.installation, discovery.source, discovery.cooldown CASCADE")
        db.close()


OWNER = uuid4()
SOURCE = Source(provider="vertex_ai", region="us-central1", project="demo-cloud")


def page(name, cursor=None):
    return Page(agents=(Agent(external_id=name, name=name),), cursor=cursor)


def expire(db):
    with db.connection() as conn:
        conn.execute("UPDATE discovery.cooldown SET deadline = now()")
        conn.execute("UPDATE discovery.source SET due = now(), lease_until = lease_until - interval '31 seconds'")


def names(db):
    return [item["name"] for item in db.resources()]


@pytest.mark.parametrize("lock", ["source", "publication", "run"])
def test_lease_is_checked_after_waiting_for_locks(store, lock):
    store.put("blue", SOURCE)
    claim = store.claim()
    assert claim is not None

    def consume():
        with store.connection() as writer:
            writer.execute("SET LOCAL lock_timeout = '35s'")
            writer.execute("SET LOCAL statement_timeout = '40s'")
            return store._consume(writer, claim)

    with ThreadPoolExecutor(1) as pool:
        with store.connection() as blocker:
            if lock == "source":
                blocker.execute("SELECT name FROM discovery.source WHERE name = 'blue' FOR UPDATE")
            elif lock == "run":
                blocker.execute("SELECT id FROM discovery.run WHERE id = %s FOR UPDATE", (claim.scan,))
            else:
                blocker.execute("SELECT singleton FROM discovery.publication FOR UPDATE")
            blocker.execute("SET LOCAL statement_timeout = '40s'")
            pending = pool.submit(consume)
            blocker.execute("SELECT pg_sleep_until(lease_until + interval '20 milliseconds') FROM discovery.source")
            assert not pending.done()
        assert pending.result() is None


def test_one_claim_crash_expiry_and_atomic_publication(store):
    store.put("blue", SOURCE)
    with ThreadPoolExecutor(max_workers=12) as pool:
        winners = [claim for claim in pool.map(lambda _: store.claim(), range(12)) if claim]
    assert len(winners) == 1
    initial = winners[0]
    assert store.commit(initial, page("previous"))
    assert not store.commit(initial, page("replayed"))
    store.sync("blue")
    assert store.commit(store.claim(), page("first", "next"))
    assert names(store) == ["previous"]
    expired = store.claim()
    expire(store)
    assert not store.commit(expired, page("too-late"))
    current = store.claim()
    assert current.cursor == "next"
    assert not store.fail(expired, "invalid_page")
    assert store.commit(current, page("last"))
    assert names(store) == ["first", "last"]


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("action", ["disable", "delete", "expire", "retry", "invalid", "complete", "empty"])
def test_transition_matrix(store, partial, action):
    store.put("blue", SOURCE)
    assert store.commit(store.claim(), page("old"))
    store.sync("blue")
    if partial:
        assert store.commit(store.claim(), page("a", "cursor"))
    old = store.claim()
    expected = ["old"]
    if action == "disable":
        store.put("blue", SOURCE.model_copy(update={"enabled": False}))
        store.put("blue", SOURCE)
    elif action == "delete":
        store.delete("blue")
        store.put("blue", SOURCE)
        expected = []
    elif action == "expire":
        expire(store)
    elif action == "retry":
        assert store.fail(old, "unavailable", 60)
        assert store.claim() is None
    elif action == "invalid":
        assert store.fail(old, "invalid_page")
    elif action == "complete":
        assert store.commit(old, page("b"))
        expected = ["a", "b"] if partial else ["b"]
    else:
        assert store.commit(old, Page(agents=()))
        expected = ["a"] if partial else []
    assert not store.commit(old, page("replayed"))
    assert names(store) == expected


def test_external_identity_is_scoped_and_deleting_a_source_is_local(store):
    for source in ("blue", "green"):
        store.put(source, SOURCE)
        assert store.commit(store.claim(), page("same-id"))
    assert names(store) == ["same-id", "same-id"]
    store.delete("blue")
    assert [row["source"] for row in store.resources()] == ["green"]


def test_longer_cursor_cycle_never_switches_the_live_generation(store):
    store.put("blue", SOURCE)
    assert store.commit(store.claim(), page("published"))
    store.sync("blue")
    for cursor in ("a", "b", "a"):
        store.commit(store.claim(), page(str(uuid4()), cursor))
    assert store.claim() is None
    assert names(store) == ["published"]
    assert store.sources()[0]["last_error"] == "invalid_page"


def test_chart_ownership_does_not_erase_user_scopes(store):
    store.put("blue", SOURCE)
    store.reconcile({"green": SOURCE}, OWNER, 1)
    with pytest.raises(ValueError, match=r"configuration owner"):
        store.reconcile({"blue": SOURCE}, OWNER, 1)
    assert [s["name"] for s in store.sources()] == ["blue", "green"]
    with pytest.raises(ValueError, match=r"managed by Helm"):
        store.delete("green")
    store.reconcile({}, OWNER, 1)
    assert [s["name"] for s in store.sources()] == ["blue", "green"]


def test_retry_limit_preserves_last_good_snapshot_and_old_scan_is_collectible(store):
    store.put("blue", SOURCE)
    assert store.commit(store.claim(), page("before"))
    store.sync("blue")
    assert store.commit(store.claim(), page("unpublished", "next"))
    for attempt in range(5):
        if attempt:
            expire(store)
        claim = store.claim()
        assert (claim.cursor, claim.failures) == ("next", attempt)
        assert store.fail(claim, "unavailable", 60)
        assert store.claim() is None
    store.collect()
    assert names(store) == ["before"]
    assert store.runs("blue")[0]["status"] == "failed"
    with store.connection() as conn:
        assert conn.execute("SELECT name FROM discovery.agent").fetchall() == [{"name": "before"}]


def test_duplicate_id_across_pages_aborts_generation(store):
    store.put("blue", SOURCE)
    assert store.commit(store.claim(), page("before"))
    store.sync("blue")
    assert store.commit(store.claim(), page("duplicate", "next"))
    assert not store.commit(store.claim(), page("duplicate"))
    assert store.runs("blue")[0]["error"] == "invalid_page"
    assert names(store) == ["before"]


def test_expired_lease_moves_behind_waiting_sources_and_exhausts_budget(store):
    store.put("first", SOURCE)
    prior = store.claim()
    with store.connection() as conn:
        timing = conn.execute("SELECT due = lease_until AS deferred FROM discovery.source").fetchone()
        assert timing["deferred"]
    store.put("second", SOURCE)
    with store.connection() as conn:
        conn.execute("UPDATE discovery.source SET due = now() - interval '1 minute' WHERE name = 'second'")
    for attempt in range(5):
        with store.connection() as conn:
            conn.execute(
                "UPDATE discovery.source SET lease_until = now() - interval '1 second', "
                "due = now() - interval '1 second' WHERE name = 'first'"
            )
        if not attempt:
            other = store.claim()
            assert other.name == "second"
            assert store.commit(other, page("visible"))
        assert not store.commit(prior, page("stale"))
        prior = store.claim()
        if attempt < 4:
            assert prior.failures == attempt + 1
    assert prior is None
    assert store.runs("first")[0]["error"] == "lease_expired"
    assert names(store) == ["visible"]


def test_sync_respects_running_scan_and_final_retry_delay(store):
    store.put("blue", SOURCE)
    for attempt in range(5):
        claim = store.claim()
        with pytest.raises(ValueError, match=r"cooling down"):
            store.sync("blue")
        assert store.fail(claim, "unavailable", 3600)
        with pytest.raises(ValueError, match=r"cooling down"):
            store.sync("blue")
        with store.connection() as conn:
            assert conn.execute(
                "SELECT due > now() + interval '59 minutes' AS cooling FROM discovery.source"
            ).fetchone()["cooling"]
            if attempt < 4:
                conn.execute("UPDATE discovery.source SET due = now()")
                conn.execute("UPDATE discovery.cooldown SET deadline = now()")
    assert store.runs("blue")[0]["status"] == "failed"


def test_broken_connection_is_replaced_and_transactions_do_not_leak(store):
    store.put("kept", SOURCE)

    def cancel():
        with store.connection() as conn:
            conn.execute("DELETE FROM discovery.source")
            raise RuntimeError("cancel")

    with pytest.raises(RuntimeError, match="cancel"):
        cancel()
    with store.connection() as conn:
        pid = conn.info.backend_pid
    with store.connection() as conn:
        assert conn.info.backend_pid == pid
    conn.close()
    assert [row["name"] for row in store.sources()] == ["kept"]


@pytest.mark.parametrize("managed", [False, True])
@pytest.mark.parametrize("attempts", [1, 5])
def test_cloud_cooldown_survives_interval_edits_and_reenable(store, managed, attempts):
    revisions = iter(range(1, 5))

    def configure(definition):
        if managed:
            store.reconcile({"blue": definition}, OWNER, next(revisions))
        else:
            store.put("blue", definition)

    configure(SOURCE)
    for count in range(attempts):
        if count:
            expire(store)
        assert store.fail(store.claim(), "throttled", 3600)
    deadline = store.sources("blue")[0]["due"]
    for enabled in (True, False, True):
        configure(SOURCE.model_copy(update={"enabled": enabled, "interval_seconds": 61}))
        assert store.sources("blue")[0]["due"] == deadline
        with pytest.raises(ValueError, match=r"cooling down"):
            store.sync("blue")
        assert store.claim() is None
    expire(store)
    assert store.claim().failures == 0


def test_interval_change_releases_old_schedule_but_keeps_provider_delay(store):
    store.put("blue", SOURCE.model_copy(update={"interval_seconds": 86400}))
    for attempt in range(5):
        if attempt:
            expire(store)
        assert store.fail(store.claim(), "throttled", 90)
    previous = store.sources("blue")[0]["due"]
    store.put("blue", SOURCE.model_copy(update={"interval_seconds": 60}))
    updated = store.sources("blue")[0]["due"]
    assert (previous - updated).total_seconds() == 86400 - 90
    assert store.claim() is None
    with pytest.raises(ValueError, match=r"cooling down"):
        store.sync("blue")


@pytest.mark.parametrize("managed", [True, False])
def test_retire_more_than_one_batch_without_affecting_another_source(store, managed):
    if managed:
        store.reconcile({"blue": SOURCE}, OWNER, 1)
    else:
        store.put("blue", SOURCE)
    for i in range(11):
        agents = tuple(Agent(external_id=f"{i}-{j}", name="entry") for j in range(100))
        assert store.commit(store.claim(), Page(agents=agents, cursor=str(i) if i < 10 else None))
    assert store.snapshot("blue", 0)["total"] == 1100
    store.put("kept", SOURCE)
    assert store.commit(store.claim(), page("visible"))
    if managed:
        store.set_retired("blue", OWNER, 1, True)
        store.collect()
        assert store.snapshot("blue", 0)["total"] == 1100
        assert store.claim() is None
        assert store.snapshot("kept", 0)["agents"][0]["name"] == "visible"
        return
    else:
        store.delete("blue")
    assert store.snapshot("blue", 0) is None
    assert store.runs("blue") == []
    assert names(store) == ["visible"]


def test_retire_empty_history_across_multiple_run_batches(store):
    store.reconcile({"blue": SOURCE}, OWNER, 1)
    for _ in range(201):
        store.sync("blue")
        assert store.commit(store.claim(), Page(agents=(), cursor=None))
    assert len(store.runs("blue")) == 20
    store.set_retired("blue", OWNER, 1, True)
    with store.connection() as conn:
        conn.execute("UPDATE discovery.run SET finished_at = now() - interval '8 days'")
    store.collect()
    with store.connection() as conn:
        assert conn.execute("SELECT count(*) FROM discovery.run").fetchone()["count"] == 201


@pytest.mark.parametrize("desired", [{}, {"gamma": SOURCE}])
def test_omission_preserves_published_inventory_and_history(store, desired):
    store.reconcile({"beta": SOURCE}, OWNER, 1)
    assert store.commit(store.claim(), page("published"))
    before = store.snapshot("beta", 0), store.runs("beta")
    store.reconcile(desired, OWNER, 1)
    assert (store.snapshot("beta", 0), store.runs("beta")) == before


def test_installation_revision_and_retirement_fence(store, monkeypatch: pytest.MonkeyPatch):
    other = uuid4()
    store.reconcile({"beta": SOURCE}, OWNER, 3)
    store.reconcile({"gamma": SOURCE}, other, 1)
    assert store.commit(store.claim(), page("beta"))
    assert store.claim() is None
    monkeypatch.setenv("DISCOVERY_INSTALLATION", str(other))
    second = Inventory.from_env()
    try:
        claim = second.claim()
        assert claim.name == "gamma"
        assert not store.commit(claim, page("wrong"))
        assert second.commit(claim, page("gamma"))
    finally:
        second.close()
    store.sync("beta")
    late = store.claim()
    with pytest.raises(ValueError, match=r"configuration owner"):
        store.reconcile({"beta": SOURCE}, other, 4)
    store.reconcile({"beta": SOURCE.model_copy(update={"enabled": False})}, OWNER, 2)
    assert store.sources("beta")[0]["definition"]["enabled"]
    for owner, revision in [(other, 4), (OWNER, 2)]:
        with pytest.raises(ValueError, match=r"revision conflict"):
            store.set_retired("beta", owner, revision, True)
    store.set_retired("beta", OWNER, 3, True)
    store.reconcile({"beta": SOURCE}, OWNER, 5)
    assert store.sources("beta")[0]["retired"]
    with pytest.raises(ValueError, match=r"cooling down"):
        store.sync("beta")
    assert not store.commit(late, page("wrong"))
    assert store.claim() is None
    assert names(store) == ["beta", "gamma"]
    store.set_retired("beta", OWNER, 4, False)
    store.sync("beta")
    assert store.commit(store.claim(), page("new"))
    assert names(store) == ["new", "gamma"]
    with store.connection() as conn:
        events = conn.execute("SELECT revision, retired FROM discovery.lifecycle ORDER BY revision").fetchall()
    assert events == [{"revision": 4, "retired": True}, {"revision": 5, "retired": False}]


@pytest.mark.parametrize("remove", [False, True])
def test_scope_cooldown_survives_an_alias_and_source_deletion(store, remove):
    store.put("blue", SOURCE)
    assert store.fail(store.claim(), "throttled", 300)
    if remove:
        store.delete("blue")
    store.put("alias", SOURCE.model_copy(update={"interval_seconds": 60}))
    store.put("independent", SOURCE.model_copy(update={"project": "unrelated-project"}))
    healthy = store.claim()
    assert healthy.name == "independent"
    assert store.commit(healthy, page("healthy"))
    assert store.claim() is None
    with pytest.raises(ValueError, match=r"cooling down"):
        store.sync("alias")
    expire(store)
    store.collect()
    assert store.claim() is not None


@pytest.mark.parametrize("continuing", [True, False])
def test_thousandth_page_distinguishes_capacity_from_malformed_data(store, continuing):
    store.put("blue", SOURCE)
    assert store.commit(store.claim(), page("old"))
    store.sync("blue")
    for index in range(999):
        assert store.commit(store.claim(), Page(agents=(), cursor=str(index)))
    assert names(store) == ["old"]
    assert store.commit(store.claim(), page("new", "next" if continuing else None)) != continuing
    assert names(store) == (["old"] if continuing else ["new"])
    assert store.sources("blue")[0]["last_error"] == ("page_limit" if continuing else None)
    assert store.runs("blue")[0]["status"] == ("failed" if continuing else "complete")


def test_freshness_only_recovers_on_complete_publication(store):
    store.reconcile({"blue": SOURCE}, OWNER, 1)
    assert store.commit(store.claim(), page("previous"))
    store.sync("blue")
    assert store.fail(store.claim(), "invalid_page")
    store.sync("blue")
    assert store.commit(store.claim(), page("replacement", "next"))
    partial = store.snapshot("blue", 0)
    assert partial["agents"][0]["name"] == "previous"
    assert partial["stale"] is True
    assert store.commit(store.claim(), page("last"))
    assert store.snapshot("blue", 0)["stale"] is False
    store.set_retired("blue", OWNER, 1, True)
    store.set_retired("blue", OWNER, 2, False)
    assert store.snapshot("blue", 0)["stale"] is True
    store.sync("blue")
    assert store.commit(store.claim(), page("current"))
    assert store.snapshot("blue", 0)["stale"] is False
    with store.connection() as conn:
        conn.execute("UPDATE discovery.source SET published_at = now() - interval '2 hours'")
    assert store.snapshot("blue", 0)["stale"] is True


def test_lost_lease_budget_does_not_end_a_batch_with_other_work_due(store: Inventory) -> None:
    store.put("alpha", SOURCE)
    assert store.claim().name == "alpha"
    for _ in range(4):
        expire(store)
        assert store.claim().name == "alpha"
    expire(store)
    store.put("beta", SOURCE)
    assert store.claim().name == "beta"
    assert store.runs("alpha")[0]["error"] == "lease_expired"


def test_manual_sync_after_final_retry_honors_cooldown_only(store: Inventory) -> None:
    store.put("alpha", SOURCE)
    for _ in range(5):
        expire(store)
        assert store.fail(store.claim(), "throttled", 60)
    with pytest.raises(ValueError, match="cooling down"):
        store.sync("alpha")
    with store.connection() as conn:
        conn.execute("UPDATE discovery.cooldown SET deadline = now()")
        conn.execute("UPDATE discovery.source SET retry_until = now()")
    store.sync("alpha")
    assert store.claim().name == "alpha"


def test_readiness_is_scoped_to_installation_and_local_tick(store, monkeypatch: pytest.MonkeyPatch):
    store.collect()
    assert store.ready()
    monkeypatch.setenv("DISCOVERY_INSTALLATION", str(uuid4()))
    other = Inventory.from_env()
    try:
        assert not other.ready()
        other.collect()
        assert other.ready()
        other.last_tick = -61.0
        assert not other.ready()
    finally:
        other.close()


def test_manual_scan_stays_with_its_installation(store: Inventory, monkeypatch: pytest.MonkeyPatch) -> None:
    store.put("manual", SOURCE)
    monkeypatch.setenv("DISCOVERY_INSTALLATION", str(uuid4()))
    other = Inventory.from_env()
    try:
        assert other.claim() is None
        claim = store.claim()
        assert claim is not None
        assert not other.commit(claim, page("foreign"))
        assert store.commit(claim, page("local"))
    finally:
        other.close()


def test_unrelated_claim_preserves_published_resource_cursor(store: Inventory) -> None:
    store.put("first", SOURCE)
    assert store.commit(store.claim(), page("ready"))
    store.put("second", SOURCE)
    generation, _ = store.resource_page(1, 0, None)
    assert store.claim() is not None
    assert store.resource_page(1, 0, generation)[0] == generation


@pytest.mark.parametrize("cursor", [None, "next"])
def test_expiry_during_insert_preserves_inventory_and_retries_same_page(store, cursor):
    store.put("blue", SOURCE)
    assert store.commit(store.claim(), page("prior"))
    store.sync("blue")
    claim = store.claim()
    # Confirm that a valid claim actually reached the insert. Sequence increments survive rollback.
    with store.connection() as conn:
        conn.execute("CREATE SEQUENCE discovery.insert_started")
        conn.execute("""
            CREATE FUNCTION discovery.slow_insert() RETURNS trigger LANGUAGE plpgsql AS $$
            BEGIN
                PERFORM nextval('discovery.insert_started');
                PERFORM pg_sleep(0.8);
                RETURN NEW;
            END $$
        """)
        conn.execute("""
            CREATE TRIGGER delay_insert BEFORE INSERT ON discovery.agent
            FOR EACH ROW EXECUTE FUNCTION discovery.slow_insert()
        """)
        conn.execute("UPDATE discovery.source SET lease_until = clock_timestamp() + interval '400 ms'")
    try:
        accepted = store.commit(claim, page("late", cursor))
        with store.connection() as conn:
            assert conn.execute("SELECT is_called FROM discovery.insert_started").fetchone()["is_called"]
    finally:
        with store.connection() as conn:
            conn.execute("DROP TRIGGER delay_insert ON discovery.agent")
            conn.execute("DROP FUNCTION discovery.slow_insert()")
            conn.execute("DROP SEQUENCE discovery.insert_started")
    assert not accepted
    assert names(store) == ["prior"]
    expire(store)
    retry = store.claim()
    assert retry.scan == claim.scan and retry.cursor == claim.cursor
    assert retry.epoch > claim.epoch
    assert store.commit(retry, page("late"))
    assert names(store) == ["late"]


def test_cross_page_vertex_project_change_discards_the_whole_scan(store):
    def vertex(project_number, index, token=None):
        name = f"projects/{project_number}/locations/us-central1/reasoningEngines/{index}"
        body = {"reasoningEngines": [{"name": name, "displayName": str(index)}]}
        if token:
            body["nextPageToken"] = token
        return parse(SOURCE, None, body)

    store.put("blue", SOURCE)
    assert store.commit(store.claim(), vertex(111, 1))
    store.sync("blue")
    assert store.commit(store.claim(), vertex(111, 2, "second"))
    assert store.commit(store.claim(), Page(agents=(), cursor="third"))
    assert not store.commit(store.claim(), vertex(222, 3))
    assert names(store) == ["1"]
    assert store.runs("blue")[0]["error"] == "invalid_page"
    store.sync("blue")
    assert store.commit(store.claim(), vertex(111, 2, "last"))
    assert store.commit(store.claim(), vertex(111, 3))
    assert sorted(names(store)) == ["2", "3"]


@pytest.mark.parametrize("empty", [True, False])
def test_partial_rollout_rejects_mixed_staged_vertex_projects(store, empty):
    store.put("blue", SOURCE)
    assert store.commit(store.claim(), page("prior"))
    store.sync("blue")
    first = store.claim()
    prefix = "projects/111/locations/us-central1/reasoningEngines/"
    assert store.commit(first, page(prefix + "1", "next"))
    # Simulate a page accepted by an older worker that checked only one page at a time.
    with store.connection() as conn:
        conn.execute(
            "INSERT INTO discovery.agent (scan, external_id, name) VALUES (%s, %s, %s)",
            (first.scan, "projects/222/locations/us-central1/reasoningEngines/2", "foreign"),
        )
    terminal = Page(agents=()) if empty else page(prefix + "3")
    assert not store.commit(store.claim(), terminal)
    assert names(store) == ["prior"]
    assert store.runs("blue")[0]["error"] == "invalid_page"


@pytest.mark.parametrize("failure", ["project", "provider"])
def test_expiry_during_rejection_preserves_claim_for_recovery(store, failure):
    store.put("blue", SOURCE)
    prefix = "projects/111/locations/us-central1/reasoningEngines/"
    assert store.commit(store.claim(), page(prefix + "1", "next"))
    claim = store.claim()
    with store.connection() as conn:
        conn.execute("CREATE SEQUENCE discovery.failure_started")
        conn.execute("""
            CREATE FUNCTION discovery.slow_failure() RETURNS trigger LANGUAGE plpgsql AS $$
            BEGIN
                PERFORM nextval('discovery.failure_started');
                PERFORM pg_sleep(0.8);
                RETURN NEW;
            END $$
        """)
        conn.execute("""
            CREATE TRIGGER delay_failure BEFORE UPDATE OF status ON discovery.run
            FOR EACH ROW EXECUTE FUNCTION discovery.slow_failure()
        """)
        conn.execute("UPDATE discovery.source SET lease_until = clock_timestamp() + interval '400 ms'")
    try:
        if failure == "provider":
            accepted = store.fail(claim, "access_denied")
        else:
            accepted = store.commit(claim, page("projects/222/locations/us-central1/reasoningEngines/3"))
        with store.connection() as conn:
            assert conn.execute("SELECT is_called FROM discovery.failure_started").fetchone()["is_called"]
    finally:
        with store.connection() as conn:
            conn.execute("DROP TRIGGER delay_failure ON discovery.run")
            conn.execute("DROP FUNCTION discovery.slow_failure()")
            conn.execute("DROP SEQUENCE discovery.failure_started")
    assert not accepted
    assert store.runs("blue")[0]["status"] == "running"
    expire(store)
    retry = store.claim()
    assert retry.scan == claim.scan and retry.cursor == "next"
    assert store.commit(retry, page(prefix + "2"))


def test_provider_cooldown_survives_expiry_during_a_slow_write(store: Inventory) -> None:
    store.put("blue", SOURCE)
    assert store.commit(store.claim(), page("prior"))
    store.sync("blue")
    claim: Final = store.claim()
    with store.connection() as conn:
        conn.execute("CREATE SEQUENCE discovery.cooldown_started")
        conn.execute("""
            CREATE FUNCTION discovery.slow_cooldown() RETURNS trigger LANGUAGE plpgsql AS $$
            BEGIN
                PERFORM nextval('discovery.cooldown_started');
                PERFORM pg_sleep(1.5);
                RETURN NEW;
            END $$
        """)
        conn.execute("""
            CREATE TRIGGER delay_cooldown BEFORE INSERT ON discovery.cooldown
            FOR EACH ROW EXECUTE FUNCTION discovery.slow_cooldown()
        """)
        conn.execute("SET LOCAL statement_timeout = '40s'")
        conn.execute("SELECT pg_sleep_until(lease_until - interval '1 second') FROM discovery.source")
    try:
        assert not store.fail(claim, "throttled", 300)
        with store.connection() as conn:
            assert conn.execute("SELECT is_called FROM discovery.cooldown_started").fetchone()["is_called"]
            row: Final = conn.execute("""
                SELECT epoch, scan, lease_until < clock_timestamp() AS expired
                FROM discovery.source WHERE name = 'blue'
            """).fetchone()
            assert row == {"epoch": claim.epoch, "scan": claim.scan, "expired": True}
    finally:
        with store.connection() as conn:
            conn.execute("DROP TRIGGER delay_cooldown ON discovery.cooldown")
            conn.execute("DROP FUNCTION discovery.slow_cooldown()")
            conn.execute("DROP SEQUENCE discovery.cooldown_started")
    store.put("alias", SOURCE)
    assert store.claim() is None
    assert names(store) == ["prior"]
    with store.connection() as conn:
        assert conn.execute("""
            SELECT deadline > clock_timestamp() + interval '290 seconds' AS cooling FROM discovery.cooldown
        """).fetchone()["cooling"]
        conn.execute("UPDATE discovery.cooldown SET deadline = clock_timestamp()")
    assert store.claim().name in {"blue", "alias"}


def test_expired_foreign_and_replayed_claims_cannot_add_cooldown(
    store: Inventory, monkeypatch: pytest.MonkeyPatch
) -> None:
    store.put("blue", SOURCE)
    claim: Final = store.claim()
    monkeypatch.setenv("DISCOVERY_INSTALLATION", str(uuid4()))
    other: Final = Inventory.from_env()
    try:
        assert not other.fail(claim, "throttled", 600)
    finally:
        other.close()
    expire(store)
    assert not store.fail(claim, "throttled", 600)
    current: Final = store.claim()
    assert not store.fail(claim, "throttled", 600)
    assert store.commit(current, page("one"))
    assert not store.fail(current, "throttled", 600)
    with store.connection() as conn:
        assert not conn.execute("SELECT * FROM discovery.cooldown").fetchall()


@pytest.mark.parametrize("failures", [0, 4])
def test_scope_cooldown_serializes_claims_across_installations(
    store: Inventory, monkeypatch: pytest.MonkeyPatch, failures: int
) -> None:
    import time

    store.put("blue", SOURCE)
    for _ in range(failures):
        assert store.fail(store.claim(), "throttled", 300)
        expire(store)
    claim: Final = store.claim()
    monkeypatch.setenv("DISCOVERY_INSTALLATION", str(uuid4()))
    other: Final = Inventory.from_env()
    try:
        other.put("alias", SOURCE)
        other.put("independent", SOURCE.model_copy(update={"project": "other-project"}))
        with store.connection() as conn:
            conn.execute("CREATE SEQUENCE discovery.entered")
            conn.execute("""
                CREATE FUNCTION discovery.delay_retry() RETURNS trigger LANGUAGE plpgsql AS $$
                BEGIN
                    PERFORM nextval('discovery.entered');
                    PERFORM pg_sleep(1.5);
                    RETURN NEW;
                END $$
            """)
            conn.execute("""
                CREATE TRIGGER delay_retry BEFORE INSERT ON discovery.cooldown
                FOR EACH ROW EXECUTE FUNCTION discovery.delay_retry()
            """)
        with ThreadPoolExecutor(1) as pool:
            pending: Final = pool.submit(store.fail, claim, "throttled", 300)
            deadline: Final = time.monotonic() + 2
            with store.connection() as conn:
                while not conn.execute("SELECT is_called FROM discovery.entered").fetchone()["is_called"]:
                    assert time.monotonic() < deadline
                    time.sleep(0.005)
            healthy: Final = other.claim()
            assert not pending.done()
            assert pending.result()
        with store.connection() as conn:
            row: Final = conn.execute("""
                SELECT retry_until = deadline AS same_deadline FROM discovery.source
                JOIN discovery.cooldown ON scope = discovery.scope_key(definition)
                WHERE name = 'blue'
            """).fetchone()
        assert (healthy.name, row["same_deadline"]) == ("independent", True)
        assert other.claim() is None
    finally:
        with store.connection() as conn:
            conn.execute("DROP TRIGGER IF EXISTS delay_retry ON discovery.cooldown")
            conn.execute("DROP FUNCTION IF EXISTS discovery.delay_retry()")
            conn.execute("DROP SEQUENCE IF EXISTS discovery.entered")
        other.close()


def test_local_failure_does_not_block_an_alias(store: Inventory) -> None:
    store.put("blue", SOURCE)
    claim: Final = store.claim()
    store.put("alias", SOURCE)
    assert store.fail(claim, "unavailable", 30, shared=False)
    assert store.claim().name == "alias"
    assert store.claim() is None
    with store.connection() as conn:
        assert not conn.execute("SELECT * FROM discovery.cooldown").fetchall()


@pytest.mark.parametrize("peer_delay", [1200, 7200])
def test_terminal_retry_does_not_add_the_interval_to_a_peers_deadline(
    store: Inventory, monkeypatch: pytest.MonkeyPatch, peer_delay: int
) -> None:
    store.put("blue", SOURCE.model_copy(update={"interval_seconds": 3600}))
    for _ in range(4):
        assert store.fail(store.claim(), "throttled", 100)
        expire(store)
    primary: Final = store.claim()
    assert primary.failures == 4
    monkeypatch.setenv("DISCOVERY_INSTALLATION", str(uuid4()))
    other: Final = Inventory.from_env()
    try:
        other.put("alias", SOURCE)
        peer: Final = other.claim()
        assert other.fail(peer, "throttled", peer_delay)
        with store.connection() as conn:
            before: Final = conn.execute("SELECT clock_timestamp() AS start").fetchone()["start"]
        assert store.fail(primary, "throttled", 100)
        with store.connection() as conn:
            row: Final = conn.execute("""
                SELECT due, retry_until, deadline, clock_timestamp() AS finish FROM discovery.source
                JOIN discovery.cooldown ON scope = discovery.scope_key(definition) WHERE name = 'blue'
            """).fetchone()
        from datetime import timedelta

        interval: Final = timedelta(seconds=3600)
        assert row["retry_until"] == row["deadline"]
        assert max(row["deadline"], before + interval) <= row["due"] <= max(row["deadline"], row["finish"] + interval)
    finally:
        other.close()


@pytest.mark.parametrize("isolation", ["read committed", "repeatable read", "serializable"])
def test_claim_sees_cooldown_committed_during_selection(store: Inventory, isolation: str) -> None:
    import time

    store.put("alias", SOURCE)
    other: Final = Inventory.from_env()
    try:
        with other.connection() as conn:
            conn.execute("SELECT set_config('default_transaction_isolation', %s, false)", (isolation,))
            conn.execute("SET lock_timeout = '2s'")
            pid: Final = conn.info.backend_pid
        with ThreadPoolExecutor(1) as pool:
            with store.connection() as conn:
                conn.execute("LOCK TABLE discovery.cooldown IN ACCESS EXCLUSIVE MODE")
                conn.execute("""
                    INSERT INTO discovery.cooldown (scope, deadline)
                    SELECT discovery.scope_key(definition), clock_timestamp() + interval '5 minutes'
                    FROM discovery.source WHERE name = 'alias'
                """)
                pending: Final = pool.submit(other.claim)
                deadline: Final = time.monotonic() + 2
                while not conn.execute(
                    """SELECT 1 FROM pg_locks WHERE pid = %s AND NOT granted
                       AND relation = 'discovery.cooldown'::regclass""",
                    (pid,),
                ).fetchone():
                    assert time.monotonic() < deadline
                    time.sleep(0.002)
            assert pending.result() is None
        with other.connection() as conn:
            assert conn.execute("SHOW transaction_isolation").fetchone()["transaction_isolation"] == isolation
    finally:
        other.close()


def test_explicit_zero_retries_the_same_scan_immediately(store: Inventory) -> None:
    store.put("blue", SOURCE)
    first: Final = store.claim()
    assert store.fail(first, "unavailable", 0)
    retry: Final = store.claim()
    assert retry is not None and retry.scan == first.scan and retry.failures == 1
    with store.connection() as conn:
        assert not conn.execute("SELECT * FROM discovery.cooldown").fetchall()


@pytest.mark.parametrize("isolation", ["read committed", "repeatable read"])
def test_concurrent_provider_response_keeps_the_longer_deadline(
    store: Inventory, monkeypatch: pytest.MonkeyPatch, isolation: str
) -> None:
    import time

    store.put("blue", SOURCE)
    first: Final = store.claim()
    monkeypatch.setenv("DISCOVERY_INSTALLATION", str(uuid4()))
    peer: Final = Inventory.from_env()
    try:
        peer.put("alias", SOURCE)
        second: Final = peer.claim()
        with peer.connection() as conn:
            conn.execute("SELECT set_config('default_transaction_isolation', %s, false)", (isolation,))
        with store.connection() as conn:
            conn.execute("CREATE SEQUENCE discovery.first_insert")
            conn.execute("""
                CREATE FUNCTION discovery.stall_first() RETURNS trigger LANGUAGE plpgsql AS $$
                BEGIN
                    IF nextval('discovery.first_insert') = 1 THEN
                        PERFORM pg_sleep(1.5);
                    END IF;
                    RETURN NEW;
                END $$
            """)
            conn.execute("""
                CREATE TRIGGER stall_first BEFORE INSERT ON discovery.cooldown
                FOR EACH ROW EXECUTE FUNCTION discovery.stall_first()
            """)
        with ThreadPoolExecutor(1) as pool:
            pending: Final = pool.submit(store.fail, first, "throttled", 300)
            with store.connection() as conn:
                deadline: Final = time.monotonic() + 2
                while not conn.execute("SELECT is_called FROM discovery.first_insert").fetchone()["is_called"]:
                    assert time.monotonic() < deadline
                    time.sleep(0.005)
            assert not pending.done()
            assert peer.fail(second, "throttled", 7200)
            assert pending.result()
        with store.connection() as conn:
            assert conn.execute("""
                SELECT deadline > clock_timestamp() + interval '7100 seconds' AS extended
                FROM discovery.cooldown
            """).fetchone()["extended"]
    finally:
        with store.connection() as conn:
            conn.execute("DROP TRIGGER IF EXISTS stall_first ON discovery.cooldown")
            conn.execute("DROP FUNCTION IF EXISTS discovery.stall_first()")
            conn.execute("DROP SEQUENCE IF EXISTS discovery.first_insert")
        peer.close()


def test_expired_refresh_stays_stale_until_success(store: Inventory) -> None:
    store.put("blue", SOURCE)
    assert store.commit(store.claim(), page("prior"))
    store.sync("blue")
    assert store.claim()
    expire(store)
    assert store.snapshot("blue", 0)["stale"] is True
    assert store.resources()[0]["stale"] is True
    retry: Final = store.claim()
    assert store.snapshot("blue", 0)["stale"] is True
    assert store.commit(retry, page("next"))
    assert store.snapshot("blue", 0)["stale"] is False


def test_fifth_expiry_anchors_poll_at_lease_end(store: Inventory) -> None:
    store.put("blue", SOURCE)
    for _ in range(4):
        assert store.fail(store.claim(), "throttled", 300)
        expire(store)
    assert store.claim().failures == 4
    with store.connection() as conn:
        lease: Final = conn.execute("""
            UPDATE discovery.source SET due = now(), lease_until = now() - interval '20 minutes'
            RETURNING lease_until + interval '1 hour' AS expected
        """).fetchone()
    assert store.claim() is None
    assert store.sources("blue")[0]["due"] == lease["expected"]


def test_busy_scope_does_not_hide_later_project(store: Inventory) -> None:
    for index in range(10):
        store.put(f"alias-{index}", SOURCE)
    store.put("later", SOURCE.model_copy(update={"project": "other-project"}))
    with store.connection() as conn:
        conn.execute("""
            SELECT pg_advisory_xact_lock(hashtextextended(discovery.scope_key(definition)::text, 0))
            FROM discovery.source WHERE name = 'alias-0'
        """)
        healthy: Final = store.claim()
        assert healthy is not None and healthy.name == "later"
    assert store.claim().name.startswith("alias-")


def test_publish_preserves_session_isolation(store: Inventory) -> None:
    store.put("blue", SOURCE)
    claim: Final = store.claim()
    with store.connection() as conn:
        conn.execute("SET default_transaction_isolation = 'serializable'")
        conn.execute("""
            CREATE FUNCTION discovery.require_serializable() RETURNS trigger LANGUAGE plpgsql AS $$
            BEGIN
                IF current_setting('transaction_isolation') <> 'serializable' THEN
                    RAISE EXCEPTION 'unexpected transaction isolation';
                END IF;
                RETURN NEW;
            END $$
        """)
        conn.execute("""
            CREATE TRIGGER check_publication BEFORE UPDATE OF active_scan ON discovery.source
            FOR EACH ROW EXECUTE FUNCTION discovery.require_serializable()
        """)
    try:
        assert store.commit(claim, page("one"))
        assert names(store) == ["one"]
    finally:
        with store.connection() as conn:
            conn.execute("DROP TRIGGER check_publication ON discovery.source")
            conn.execute("DROP FUNCTION discovery.require_serializable()")


def test_scope_wait_cannot_erase_an_admitted_response(store: Inventory) -> None:
    import time

    store.put("blue", SOURCE)
    claim: Final = store.claim()
    store.put("alias", SOURCE)
    with store.connection() as conn:
        conn.execute(
            "UPDATE discovery.source SET lease_until = clock_timestamp() + interval '1 second' WHERE name = 'blue'"
        )
    with ThreadPoolExecutor(1) as pool:
        with store.connection() as conn:
            conn.execute("""
                SELECT pg_advisory_xact_lock(hashtextextended(discovery.scope_key(definition)::text, 0))
                FROM discovery.source WHERE name = 'blue'
            """)
            pending: Final = pool.submit(store.fail, claim, "throttled", 7200)
            limit: Final = time.monotonic() + 1
            while not conn.execute("""
                SELECT 1 FROM pg_locks
                WHERE locktype = 'advisory' AND NOT granted AND pg_backend_pid() = ANY(pg_blocking_pids(pid))
            """).fetchone():
                assert time.monotonic() < limit
                time.sleep(0.005)
            assert conn.execute("""
                SELECT 1 FROM discovery.source WHERE name = 'blue' AND lease_until > clock_timestamp()
            """).fetchone()
            conn.execute("SELECT pg_sleep_until(lease_until) FROM discovery.source WHERE name = 'blue'")
        assert not pending.result()
    with store.connection() as conn:
        assert conn.execute(
            """
            SELECT 1 FROM discovery.source JOIN discovery.cooldown ON scope = discovery.scope_key(definition)
            WHERE name = 'blue' AND epoch = %s AND scan = %s AND deadline > clock_timestamp() + interval '7100 seconds'
        """,
            (claim.epoch, claim.scan),
        ).fetchone()
    assert store.claim() is None
