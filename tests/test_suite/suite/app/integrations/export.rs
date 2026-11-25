//! The scheduled finops export job (design §8.19.1 FinOps, plan Task 30): which windows a
//! destination is due for, that the high water moves only with a done window, that a rerun
//! and a second instance never export a done window twice, and that a global destination
//! only gets the organizations that consented. The run ledger here is an in-memory twin of
//! `export_runs` with the same claim rules, the real table is covered by
//! `infra_postgres::export_runs`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use futures_util::future::BoxFuture;
use jiff::{SignedDuration, Timestamp};
use litellm_app::integrations::{
    EXPORT_JOB, ExportJob, ExportRunError, ExportRunner, ExportServices, IntegrationRecord,
    IntegrationSecrets, QueuedExportRunner, SecretOpenError,
};
use litellm_app::jobs::Job;
use litellm_domain::ids::{EventId, InstanceId, IntegrationId, OrgId};
use litellm_domain::integrations::export::{Cadence, DayWindow, LastDone, plan};
use litellm_domain::integrations::policy::ContentMode;
use litellm_domain::integrations::{DeliveryError, IntegrationKind, IntegrationScope};
use litellm_domain::license::feature::FeatureId;
use litellm_ports::clock::Clock;
use litellm_ports::egress::{DriverRegistry, Egress, EgressError, EgressProvider, EgressResponse};
use litellm_ports::integration::{
    DeliveryCx, DeliveryEntitlement, ExportDriver, ExportOutcome, ExportReceipt,
    ExportRequestStore, ExportRequested, ExportRow, ExportRowSource, ExportRunStore,
    ExportStoreError, ExportWindow, IntegrationDriver, IntegrationRepo, RepoError,
};
use litellm_ports::jobs::{LeaderEpoch, LeaderLease};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use ulid::Ulid;

use crate::support::bounded;

fn at(text: &str) -> Timestamp {
    text.parse().unwrap()
}

fn day(text: &str) -> DayWindow {
    let start = at(&format!("{text}T00:00:00Z"));
    DayWindow {
        start,
        end: start.checked_add(SignedDuration::from_hours(24)).unwrap(),
    }
}

struct Clk(AtomicI64);

impl Clk {
    fn new(text: &str) -> Arc<Clk> {
        Arc::new(Clk(AtomicI64::new(at(text).as_second())))
    }

    fn set(&self, text: &str) {
        self.0.store(at(text).as_second(), Ordering::SeqCst);
    }
}

impl Clock for Clk {
    fn now(&self) -> Timestamp {
        Timestamp::from_second(self.0.load(Ordering::SeqCst)).unwrap()
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
struct Run {
    status: &'static str,
    window_end: Timestamp,
    started: Timestamp,
    finished: Option<Timestamp>,
}

#[derive(Default)]
struct Ledger {
    runs: Mutex<BTreeMap<(IntegrationId, Timestamp), Run>>,
    fail_finish: Mutex<bool>,
}

impl Ledger {
    fn statuses(&self, id: IntegrationId) -> Vec<(Timestamp, &'static str)> {
        self.runs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .filter(|((own, _), _)| *own == id)
            .map(|((_, start), run)| (*start, run.status))
            .collect()
    }
}

impl ExportRunStore for Ledger {
    fn last_done<'a>(
        &'a self,
        id: IntegrationId,
    ) -> BoxFuture<'a, Result<Option<LastDone>, ExportStoreError>> {
        Box::pin(async move {
            let runs = self.runs.lock().unwrap_or_else(PoisonError::into_inner);
            Ok(runs
                .iter()
                .rfind(|((own, _), run)| *own == id && run.status == "done")
                .and_then(|((_, start), run)| {
                    run.finished.map(|finished_at| LastDone {
                        window: DayWindow {
                            start: *start,
                            end: run.window_end,
                        },
                        finished_at,
                    })
                }))
        })
    }

    fn claim<'a>(
        &'a self,
        _lease: &'a LeaderLease,
        id: IntegrationId,
        window: DayWindow,
        refresh: bool,
        now: Timestamp,
    ) -> BoxFuture<'a, Result<bool, ExportStoreError>> {
        Box::pin(async move {
            let mut runs = self.runs.lock().unwrap_or_else(PoisonError::into_inner);
            let stale = now.checked_sub(SignedDuration::from_mins(15)).unwrap();
            let free = match runs.get(&(id, window.start)) {
                None => true,
                Some(run) => match run.status {
                    "failed" => true,
                    "running" => run.started < stale,
                    "done" => refresh,
                    _ => false,
                },
            };
            if free {
                runs.insert(
                    (id, window.start),
                    Run {
                        status: "running",
                        window_end: window.end,
                        started: now,
                        finished: None,
                    },
                );
            }
            Ok(free)
        })
    }

    fn finish<'a>(
        &'a self,
        _lease: &'a LeaderLease,
        id: IntegrationId,
        window: DayWindow,
        outcome: ExportOutcome,
        now: Timestamp,
    ) -> BoxFuture<'a, Result<(), ExportStoreError>> {
        Box::pin(async move {
            if *self
                .fail_finish
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
            {
                return Err(ExportStoreError::Db("down".to_owned()));
            }
            let mut runs = self.runs.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(run) = runs.get_mut(&(id, window.start))
                && run.status == "running"
            {
                run.status = match outcome {
                    ExportOutcome::Done { .. } => "done",
                    ExportOutcome::Failed => "failed",
                };
                run.finished = Some(now);
            }
            Ok(())
        })
    }
}

#[derive(Default)]
struct Rows {
    asked: Mutex<Vec<(DayWindow, Option<BTreeSet<OrgId>>)>>,
}

impl ExportRowSource for Rows {
    fn org_rows<'a>(
        &'a self,
        window: DayWindow,
        orgs: Option<&'a BTreeSet<OrgId>>,
    ) -> BoxFuture<'a, Result<Vec<ExportRow>, ExportStoreError>> {
        Box::pin(async move {
            self.asked
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push((window, orgs.cloned()));
            Ok(vec![ExportRow {
                event_id: EventId::new(Ulid::from_parts(1, 1)),
                at: window.start,
                values: json!({ "day": "x" }),
            }])
        })
    }
}

struct Driver {
    calls: Mutex<Vec<ExportWindow>>,
    fail_on: Mutex<BTreeSet<Timestamp>>,
    hold: Arc<tokio::sync::Semaphore>,
}

impl ExportDriver for Driver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::Focus
    }

    fn export<'a>(
        &'a self,
        _cx: &'a DeliveryCx<'a>,
        window: ExportWindow,
        rows: &'a [ExportRow],
    ) -> BoxFuture<'a, Result<ExportReceipt, DeliveryError>> {
        Box::pin(async move {
            let _permit = self.hold.acquire().await.unwrap();
            self.calls
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(window);
            if self
                .fail_on
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .contains(&window.from)
            {
                return Err(DeliveryError::Retryable { retry_after: None });
            }
            Ok(ExportReceipt {
                rows: u64::try_from(rows.len()).unwrap(),
                remote_ref: None,
            })
        })
    }
}

struct Registry(Arc<Driver>);

impl DriverRegistry for Registry {
    fn integration(&self, _kind: IntegrationKind) -> Option<Arc<dyn IntegrationDriver>> {
        None
    }

    fn export(&self, kind: IntegrationKind) -> Option<Arc<dyn ExportDriver>> {
        (kind == IntegrationKind::Focus).then(|| Arc::clone(&self.0) as Arc<dyn ExportDriver>)
    }
}

struct Wire;

impl Egress for Wire {
    fn send<'a>(
        &'a self,
        _req: http::Request<bytes::Bytes>,
    ) -> BoxFuture<'a, Result<EgressResponse, EgressError>> {
        Box::pin(async { Err(EgressError::Connect) })
    }
}

impl EgressProvider for Wire {
    fn egress_for(
        &self,
        _scope: &IntegrationScope,
        _endpoint: &url::Url,
        _credential: Option<litellm_domain::ids::CredentialId>,
    ) -> Result<Arc<dyn Egress>, EgressError> {
        Ok(Arc::new(Wire))
    }
}

struct NoSecrets;

impl IntegrationSecrets for NoSecrets {
    fn authorize<'a>(
        &'a self,
        _rec: &'a IntegrationRecord,
    ) -> BoxFuture<'a, Result<(), SecretOpenError>> {
        Box::pin(async { Ok(()) })
    }

    fn open<'a>(
        &'a self,
        _rec: &'a IntegrationRecord,
    ) -> BoxFuture<'a, Result<BTreeMap<String, SecretValue>, SecretOpenError>> {
        Box::pin(async { Ok(BTreeMap::new()) })
    }
}

struct Entitled;

impl DeliveryEntitlement for Entitled {
    fn entitled(&self, _feature: FeatureId, _scope_key: &str) -> bool {
        true
    }
}

struct Repo {
    records: Vec<IntegrationRecord>,
    consenting: BTreeSet<OrgId>,
}

impl IntegrationRepo for Repo {
    fn create<'a>(&'a self, _rec: &'a IntegrationRecord) -> BoxFuture<'a, Result<(), RepoError>> {
        Box::pin(async { Err(RepoError::Conflict) })
    }

    fn by_id(
        &self,
        id: IntegrationId,
    ) -> BoxFuture<'_, Result<Option<IntegrationRecord>, RepoError>> {
        Box::pin(async move { Ok(self.records.iter().find(|rec| rec.id == id).cloned()) })
    }

    fn list(&self) -> BoxFuture<'_, Result<Vec<IntegrationRecord>, RepoError>> {
        Box::pin(async move { Ok(self.records.clone()) })
    }

    fn update<'a>(&'a self, _rec: &'a IntegrationRecord) -> BoxFuture<'a, Result<(), RepoError>> {
        Box::pin(async { Err(RepoError::Conflict) })
    }

    fn delete(&self, _id: IntegrationId) -> BoxFuture<'_, Result<(), RepoError>> {
        Box::pin(async { Err(RepoError::NotFound) })
    }

    fn consenting_orgs(
        &self,
        _id: IntegrationId,
    ) -> BoxFuture<'_, Result<BTreeSet<OrgId>, RepoError>> {
        Box::pin(async move { Ok(self.consenting.clone()) })
    }
}

fn record(scope: IntegrationScope, config: Value) -> IntegrationRecord {
    IntegrationRecord {
        id: IntegrationId::new(Ulid::new()),
        kind: IntegrationKind::Focus,
        scope,
        name: "focus".to_owned(),
        enabled: true,
        config,
        credential_id: None,
        event_kinds: Vec::new(),
        suppress_inherited: false,
        content: ContentMode::None,
        version: 1,
        created_by: "test".to_owned(),
    }
}

fn config() -> Value {
    json!({ "endpoint": "https://storage.example.org" })
}

fn lease() -> LeaderLease {
    LeaderLease {
        job: EXPORT_JOB,
        epoch: LeaderEpoch(1),
        instance: InstanceId::new(Ulid::new()),
        last_started: None,
    }
}

struct Site {
    requests: Arc<Requests>,
    job: ExportJob,
    ledger: Arc<Ledger>,
    rows: Arc<Rows>,
    driver: Arc<Driver>,
    clock: Arc<Clk>,
}

fn site(records: Vec<IntegrationRecord>, consenting: BTreeSet<OrgId>, now: &str) -> Site {
    let ledger = Arc::new(Ledger::default());
    let rows = Arc::new(Rows::default());
    let driver = Arc::new(Driver {
        calls: Mutex::new(Vec::new()),
        fail_on: Mutex::new(BTreeSet::new()),
        hold: Arc::new(tokio::sync::Semaphore::new(1000)),
    });
    let requests = Arc::new(Requests::default());
    let clock = Clk::new(now);
    let job = ExportJob::new(
        Arc::new(Repo {
            records,
            consenting,
        }),
        Arc::clone(&ledger) as Arc<dyn ExportRunStore>,
        Arc::clone(&rows) as Arc<dyn ExportRowSource>,
        ExportServices {
            drivers: Arc::new(Registry(Arc::clone(&driver))),
            egress: Arc::new(Wire),
            secrets: Arc::new(NoSecrets),
            entitlement: Arc::new(Entitled),
            clock: Arc::clone(&clock) as Arc<dyn Clock>,
        },
    )
    .with_requests(Arc::clone(&requests) as Arc<dyn ExportRequestStore>);
    Site {
        requests,
        job,
        ledger,
        rows,
        driver,
        clock,
    }
}

impl Site {
    fn exported(&self) -> Vec<Timestamp> {
        self.driver
            .calls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .map(|window| window.from)
            .collect()
    }
}

#[tokio::test]
async fn missed_windows_are_backfilled_in_order() {
    bounded(async {
        let rec = record(IntegrationScope::Org(OrgId::new(Ulid::from_parts(5, 5))), {
            let mut config = config();
            config["backfill_days"] = json!(5);
            config
        });
        let site = site(vec![rec], BTreeSet::new(), "2026-11-09T10:00:00Z");
        site.job.run_once(&lease()).await.unwrap();
        let starts: Vec<Timestamp> = (4..=9)
            .map(|d| at(&format!("2026-11-0{d}T00:00:00Z")))
            .collect();
        assert_eq!(
            site.exported(),
            starts,
            "five days back to today, oldest first"
        );

        site.clock.set("2026-11-12T10:00:00Z");
        site.job.run_once(&lease()).await.unwrap();
        let later = site.exported();
        assert_eq!(
            &later[starts.len()..],
            [
                at("2026-11-09T00:00:00Z"),
                at("2026-11-10T00:00:00Z"),
                at("2026-11-11T00:00:00Z"),
                at("2026-11-12T00:00:00Z")
            ],
            "the three days missed are exported in order and the day that was open is closed first"
        );
    })
    .await;
}

#[tokio::test]
async fn high_water_advances_only_after_a_successful_window() {
    bounded(async {
        let rec = record(IntegrationScope::Org(OrgId::new(Ulid::from_parts(5, 5))), {
            let mut config = config();
            config["backfill_days"] = json!(3);
            config
        });
        let id = rec.id;
        let site = site(vec![rec], BTreeSet::new(), "2026-11-09T10:00:00Z");
        site.driver
            .fail_on
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(at("2026-11-07T00:00:00Z"));
        site.job.run_once(&lease()).await.unwrap();
        assert_eq!(
            site.ledger.statuses(id),
            [
                (at("2026-11-06T00:00:00Z"), "done"),
                (at("2026-11-07T00:00:00Z"), "failed")
            ],
            "the failure ends the destination's turn, later windows wait"
        );
        assert_eq!(
            site.exported(),
            [at("2026-11-06T00:00:00Z"), at("2026-11-07T00:00:00Z")]
        );

        site.driver
            .fail_on
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
        site.clock.set("2026-11-09T10:30:00Z");
        site.job.run_once(&lease()).await.unwrap();
        let after: Vec<Timestamp> = site.exported().split_off(2);
        assert_eq!(
            after,
            [
                at("2026-11-07T00:00:00Z"),
                at("2026-11-08T00:00:00Z"),
                at("2026-11-09T00:00:00Z")
            ],
            "the failed window is retried first, the one before it is not exported again"
        );
    })
    .await;
}

#[tokio::test]
async fn rerun_of_a_window_is_idempotent_by_export_runs_key() {
    bounded(async {
        let rec = record(
            IntegrationScope::Org(OrgId::new(Ulid::from_parts(5, 5))),
            config(),
        );
        let id = rec.id;
        let site = site(vec![rec], BTreeSet::new(), "2026-11-09T10:00:00Z");
        site.job.run_once(&lease()).await.unwrap();
        let first = site.exported().len();
        assert_eq!(first, 2, "yesterday and today");
        site.clock.set("2026-11-09T10:20:00Z");
        site.job.run_once(&lease()).await.unwrap();
        assert_eq!(
            site.exported().len(),
            first,
            "nothing is due within the cadence"
        );
        assert_eq!(
            site.ledger.statuses(id),
            [
                (at("2026-11-08T00:00:00Z"), "done"),
                (at("2026-11-09T00:00:00Z"), "done")
            ],
            "one row per window"
        );

        site.clock.set("2026-11-09T12:00:00Z");
        site.job.run_once(&lease()).await.unwrap();
        assert_eq!(
            site.exported().split_off(first),
            [at("2026-11-09T00:00:00Z")],
            "the open day alone is refreshed once its cadence passed"
        );
        assert_eq!(site.ledger.statuses(id).len(), 2, "under the same key");
    })
    .await;
}

#[tokio::test]
async fn two_instances_run_one_window_once() {
    bounded(async {
        let rec = record(
            IntegrationScope::Org(OrgId::new(Ulid::from_parts(5, 5))),
            config(),
        );
        let id = rec.id;
        let site = Arc::new(site(vec![rec], BTreeSet::new(), "2026-11-09T10:00:00Z"));
        let one = lease();
        let two = lease();
        let (a, b) = tokio::join!(site.job.run_once(&one), site.job.run_once(&two));
        a.unwrap();
        b.unwrap();
        let mut seen = site.exported();
        seen.sort();
        seen.dedup();
        assert_eq!(seen.len(), site.exported().len(), "no window twice");
        assert_eq!(site.ledger.statuses(id).len(), 2);
    })
    .await;
}

#[tokio::test]
async fn a_global_destination_gets_only_the_consenting_organizations() {
    bounded(async {
        let consenting = OrgId::new(Ulid::from_parts(8, 8));
        let global = record(IntegrationScope::Global, config());
        let org = OrgId::new(Ulid::from_parts(9, 9));
        let own = record(IntegrationScope::Org(org), config());
        let site = site(
            vec![global, own],
            BTreeSet::from([consenting]),
            "2026-11-09T10:00:00Z",
        );
        site.job.run_once(&lease()).await.unwrap();
        let asked = site
            .rows
            .asked
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let audiences: BTreeSet<BTreeSet<OrgId>> =
            asked.into_iter().map(|(_, orgs)| orgs.unwrap()).collect();
        assert_eq!(
            audiences,
            BTreeSet::from([BTreeSet::from([consenting]), BTreeSet::from([org])])
        );
    })
    .await;
}

#[tokio::test]
async fn disabled_and_malformed_destinations_export_nothing() {
    bounded(async {
        let org = OrgId::new(Ulid::from_parts(5, 5));
        let mut disabled = record(IntegrationScope::Org(org), config());
        disabled.enabled = false;
        let bad_cadence = record(IntegrationScope::Org(org), {
            let mut config = config();
            config["cadence"] = json!("weekly");
            config
        });
        let bad_backfill = record(IntegrationScope::Org(org), {
            let mut config = config();
            config["backfill_days"] = json!(400);
            config
        });
        let team = record(
            IntegrationScope::Team {
                org,
                team: litellm_domain::ids::TeamId::new(Ulid::from_parts(6, 6)),
            },
            config(),
        );
        let site = site(
            vec![disabled, bad_cadence, bad_backfill, team],
            BTreeSet::new(),
            "2026-11-09T10:00:00Z",
        );
        site.job.run_once(&lease()).await.unwrap();
        assert!(site.exported().is_empty());
    })
    .await;
}

#[test]
fn the_plan_follows_the_cadence_and_the_grace() {
    let done = |window: &str, finished: &str| {
        Some(LastDone {
            window: day(window),
            finished_at: at(finished),
        })
    };
    let starts =
        |planned: Vec<litellm_domain::integrations::export::Planned>| -> Vec<(Timestamp, bool)> {
            planned
                .into_iter()
                .map(|p| (p.window.start, p.closed))
                .collect()
        };
    let now = at("2026-11-09T10:00:00Z");

    assert_eq!(
        starts(plan(now, None, Cadence::Hourly, 0)),
        [(at("2026-11-09T00:00:00Z"), false)]
    );
    assert_eq!(
        starts(plan(
            now,
            done("2026-11-09", "2026-11-09T09:30:00Z"),
            Cadence::Hourly,
            1
        )),
        [],
        "an open day exported 30 minutes ago waits for its hour"
    );
    assert_eq!(
        starts(plan(
            now,
            done("2026-11-09", "2026-11-09T08:30:00Z"),
            Cadence::Hourly,
            1
        )),
        [(at("2026-11-09T00:00:00Z"), false)]
    );
    assert_eq!(
        starts(plan(
            now,
            done("2026-11-09", "2026-11-09T08:30:00Z"),
            Cadence::Daily,
            1
        )),
        [],
        "a daily destination does not refresh the open day within a day"
    );
    assert_eq!(
        starts(plan(
            at("2026-11-10T00:02:00Z"),
            done("2026-11-09", "2026-11-09T23:30:00Z"),
            Cadence::Daily,
            1
        )),
        [],
        "inside the grace the finished day is not closed and the new day is not started"
    );
    assert_eq!(
        starts(plan(
            at("2026-11-10T00:06:00Z"),
            done("2026-11-09", "2026-11-09T23:30:00Z"),
            Cadence::Daily,
            1
        )),
        [
            (at("2026-11-09T00:00:00Z"), true),
            (at("2026-11-10T00:00:00Z"), false)
        ],
        "past the grace the day is closed by one more export, then the new day follows"
    );
    assert_eq!(
        starts(plan(
            now,
            done("2026-11-05", "2026-11-06T00:30:00Z"),
            Cadence::Hourly,
            1
        )),
        [
            (at("2026-11-06T00:00:00Z"), true),
            (at("2026-11-07T00:00:00Z"), true),
            (at("2026-11-08T00:00:00Z"), true),
            (at("2026-11-09T00:00:00Z"), false)
        ]
    );
    assert_eq!(
        plan(at("2027-01-01T00:00:00Z"), None, Cadence::Daily, 31).len(),
        31,
        "a run exports at most 31 windows"
    );
    assert_eq!(
        Cadence::default_for(IntegrationKind::Focus),
        Cadence::Hourly
    );
}

#[derive(Default)]
struct Requests {
    queued: Mutex<BTreeSet<IntegrationId>>,
    running: Mutex<BTreeSet<IntegrationId>>,
}

impl ExportRequestStore for Requests {
    fn request<'a>(
        &'a self,
        id: IntegrationId,
        _now: Timestamp,
    ) -> BoxFuture<'a, Result<ExportRequested, ExportStoreError>> {
        Box::pin(async move {
            if self
                .running
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .contains(&id)
            {
                return Ok(ExportRequested::Running);
            }
            self.queued
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(id);
            Ok(ExportRequested::Queued)
        })
    }

    fn take<'a>(
        &'a self,
        _lease: &'a LeaderLease,
    ) -> BoxFuture<'a, Result<Vec<IntegrationId>, ExportStoreError>> {
        Box::pin(async move {
            Ok(
                std::mem::take(&mut *self.queued.lock().unwrap_or_else(PoisonError::into_inner))
                    .into_iter()
                    .collect(),
            )
        })
    }
}

fn runner(site: &Site, rec: IntegrationRecord) -> QueuedExportRunner {
    QueuedExportRunner::new(
        Arc::new(Repo {
            records: vec![rec],
            consenting: BTreeSet::new(),
        }),
        Arc::clone(&site.requests) as Arc<dyn ExportRequestStore>,
        Arc::clone(&site.clock) as Arc<dyn Clock>,
    )
}

#[tokio::test]
async fn a_manual_request_exports_the_open_day_again_on_the_next_pass() {
    bounded(async {
        let rec = record(IntegrationScope::Org(OrgId::new(Ulid::from_parts(5, 5))), {
            let mut config = config();
            config["backfill_days"] = json!(0);
            config
        });
        let id = rec.id;
        let site = site(vec![rec.clone()], BTreeSet::new(), "2026-11-09T10:00:00Z");
        site.job.run_once(&lease()).await.unwrap();
        site.clock.set("2026-11-09T10:10:00Z");
        site.job.run_once(&lease()).await.unwrap();
        assert_eq!(site.exported().len(), 1, "nothing is due without a request");

        runner(&site, rec).run_now(id).await.unwrap();
        site.job.run_once(&lease()).await.unwrap();
        assert_eq!(
            site.exported(),
            [at("2026-11-09T00:00:00Z"), at("2026-11-09T00:00:00Z")]
        );

        site.job.run_once(&lease()).await.unwrap();
        assert_eq!(site.exported().len(), 2, "a request is taken once");
    })
    .await;
}

#[tokio::test]
async fn a_manual_request_for_another_destination_does_not_export_this_one() {
    bounded(async {
        let rec = record(IntegrationScope::Org(OrgId::new(Ulid::from_parts(5, 5))), {
            let mut config = config();
            config["backfill_days"] = json!(0);
            config
        });
        let site = site(vec![rec], BTreeSet::new(), "2026-11-09T10:00:00Z");
        site.job.run_once(&lease()).await.unwrap();
        site.requests
            .queued
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(IntegrationId::new(Ulid::from_parts(9, 9)));
        site.job.run_once(&lease()).await.unwrap();
        assert_eq!(site.exported().len(), 1);
    })
    .await;
}

#[tokio::test]
async fn a_manual_run_is_refused_for_an_unknown_unscheduled_or_running_destination() {
    bounded(async {
        let scope = IntegrationScope::Org(OrgId::new(Ulid::from_parts(5, 5)));
        let rec = record(scope, config());
        let site = site(vec![rec.clone()], BTreeSet::new(), "2026-11-09T10:00:00Z");
        assert_eq!(
            runner(&site, rec.clone())
                .run_now(IntegrationId::new(Ulid::from_parts(9, 9)))
                .await,
            Err(ExportRunError::NotScheduled)
        );
        let mut event_based = rec.clone();
        event_based.kind = IntegrationKind::Internal;
        assert_eq!(
            runner(&site, event_based.clone())
                .run_now(event_based.id)
                .await,
            Err(ExportRunError::NotScheduled)
        );
        site.requests
            .running
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(rec.id);
        assert_eq!(
            runner(&site, rec.clone()).run_now(rec.id).await,
            Err(ExportRunError::Running)
        );
        assert!(
            site.requests
                .queued
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .is_empty()
        );
    })
    .await;
}
