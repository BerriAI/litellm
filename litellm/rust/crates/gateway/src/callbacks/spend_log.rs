//! The proxy's spend log callback (`_ProxyDBLogger`) over the engine in
//! `litellm-callbacks-spend-log`, writing each served call's row to the gateway's database,
//! with `RustSpendLogHost` answering its host calls.
//!
//! The Python proxy's spend log monitor decides when the writer flushes, so the gateway runs its
//! own: a pass every batch write interval and its jitter, or at once when a row asks for
//! it, and a last drain at shutdown. A pass that fails keeps its rows at the head of the queue for
//! the next one, unless `Delivery` parks its deliveries in the Redis transaction buffer as Python
//! does.

use std::{
    collections::BTreeSet,
    sync::{Arc, Weak},
    time::Duration,
};

use litellm_callbacks::ErasedCallback;
use litellm_callbacks_budgets::{Budgets, SpendReader};
use litellm_callbacks_spend_log::{SpendLogCallback, SpendLogParts};
use litellm_config::{AccountingMode, Environment, SpendSettings};
use litellm_redaction::TokenRedactor;
use litellm_redis_store::{
    Remote,
    auth_cache::{AuthCache, AuthObject},
    spend_counters::SpendCounters,
};
use litellm_repositories::{Database, SpendLogRepository, SpendLogWrite};
use litellm_spend_log_row::ChargedTable;
use litellm_spend_log_writer::{
    SpendLogWriter, WriterSettings,
    ledger::{CHARGE_LOCK_TIMEOUT, Charges, LedgerStore, PgLedgerStore, SpendLogFlusher},
};
use rand::Rng;
use tokio::sync::Notify;

use super::{Registered, budget_check::BudgetCheck, parallel_request_limiter::REDIS_DEFAULT_TTL};
use crate::{
    RedisClients,
    host::{FreeModels, Rows, RustSpendLogHost},
    periodic,
};
use litellm_redis_store::transaction_buffer::{MAX_PARKED_ROWS, TransactionBuffer};

/// `_BATCH_WRITE_JITTER_MAX_SECONDS`.
const JITTER_MAX_SECONDS: u64 = 5;
/// `SPEND_LOG_QUEUE_MAX_BACKOFF_SECONDS`.
const QUEUE_MAX_BACKOFF: Duration = Duration::from_secs(30);
/// `MAX_LOGS_PER_INTERVAL`.
const PASS_ROWS: usize = 10_000;
/// How long shutdown waits for the queue to drain before it gives the rest up.
const DRAIN_DEADLINE: Duration = Duration::from_secs(30);

fn settings(environment: &Environment) -> WriterSettings {
    let defaults = WriterSettings::default();
    let at_least_one = |set: Option<u64>, default: usize| {
        set.map_or(default, |set| {
            usize::try_from(set).unwrap_or(usize::MAX).max(1)
        })
    };
    WriterSettings {
        queue_max_bytes: at_least_one(
            environment.spend_log_queue_max_bytes,
            defaults.queue_max_bytes,
        ),
        write_batch_max_bytes: at_least_one(
            environment.spend_log_write_batch_max_bytes,
            defaults.write_batch_max_bytes,
        ),
        write_batch_max_rows: at_least_one(
            environment.spend_log_write_batch_max_rows,
            defaults.write_batch_max_rows,
        ),
        ..defaults
    }
}

/// A store, then what Python's accounting worker does once the charges it applied commit
/// (`invalidate_accounting_entities`): the cached project and team membership reservation rows
/// a charge changed are dropped, from this process and from the Redis every pod shares. A
/// delivery is not applied yet, so the pod that applies it drops them.
pub struct Evicting<S> {
    store: S,
    charges: Charges,
    auth_cache: Arc<AuthCache>,
}

impl<S: LedgerStore> LedgerStore for Evicting<S> {
    async fn insert(&self, writes: &[SpendLogWrite]) -> Result<usize, litellm_db::Error> {
        let written = self.store.insert(writes).await?;
        let keys = match self.charges {
            Charges::Applied => charged_cache_keys(writes),
            Charges::Delivered => Vec::new(),
        };
        if !keys.is_empty()
            && let Err(error) = self.auth_cache.delete(&keys).await
        {
            tracing::warn!(
                error = %litellm_error::Report::new(&error),
                "Spend tracking - the cached rows of charged projects and team members were not dropped"
            );
        }
        Ok(written)
    }
}

/// The auth cache keys of the projects and team memberships `writes` charge.
fn charged_cache_keys(writes: &[SpendLogWrite]) -> Vec<String> {
    let keys: BTreeSet<String> = writes
        .iter()
        .filter_map(|write| write.delivery.as_ref())
        .flat_map(|delivery| {
            litellm_spend_log_row::project(&serde_json::Value::Object(
                delivery.accounting_payload.clone(),
            ))
        })
        .filter_map(|charge| match charge.table {
            ChargedTable::Project => {
                Some(AuthObject::Project(charge.key("project_id")?.to_owned()))
            }
            ChargedTable::TeamMembership => Some(AuthObject::TeamMembershipReservation {
                user_id: charge.key("user_id")?.to_owned(),
                team_id: charge.key("team_id")?.to_owned(),
            }),
            _ => None,
        })
        .map(|object| object.key())
        .collect();
    keys.into_iter().collect()
}

/// `SPEND_ROLLUP_LOCK_TIMEOUT_MS` as Python reads it: at least one millisecond, and five seconds
/// when it is unset or no integer.
fn charge_lock_timeout(environment: &Environment) -> Duration {
    environment
        .spend_rollup_lock_timeout_ms
        .map_or(CHARGE_LOCK_TIMEOUT, |ms| {
            Duration::from_millis(u64::try_from(ms).unwrap_or(0).max(1))
        })
}

/// Where a pass of queued rows goes, fixed when the writer starts. Each row goes to Postgres
/// with its charge, which is applied in the same transaction or, on the ledger, stored as a
/// delivery. A failed ledger pass is parked in `buffer` for a Python pod to write. Any other
/// failed pass stays queued, since only the gateway applies the charges it holds.
struct Delivery {
    charges: Charges,
    buffer: Option<TransactionBuffer>,
    keep_logs: bool,
}

impl Default for Delivery {
    fn default() -> Self {
        Self {
            charges: Charges::Applied,
            buffer: None,
            keep_logs: true,
        }
    }
}

impl Delivery {
    /// The delivery that serves `asked`, or the unbuffered one that keeps the logs when the
    /// gateway has none for it: buffered settings with no Redis `buffer`, and unbuffered ones
    /// that turn the logs off. [`Delivery::settings`] then differs from `asked`, which `admit`
    /// reads.
    fn serving(asked: SpendSettings, buffer: Option<TransactionBuffer>) -> Self {
        let charges = match asked.accounting {
            AccountingMode::Ledger => Charges::Delivered,
            AccountingMode::Direct => Charges::Applied,
        };
        match (asked.buffered, buffer) {
            (true, Some(buffer)) => Self {
                charges,
                buffer: Some(buffer),
                keep_logs: asked.keep_logs,
            },
            _ => Self {
                charges,
                ..Self::default()
            },
        }
    }

    /// The spend settings this delivery carries out.
    fn settings(&self) -> SpendSettings {
        SpendSettings {
            accounting: match self.charges {
                Charges::Delivered => AccountingMode::Ledger,
                Charges::Applied => AccountingMode::Direct,
            },
            buffered: self.buffer.is_some(),
            keep_logs: self.keep_logs,
        }
    }

    /// Where a failed pass is parked: the Redis buffer, when the charges are deliveries a Python
    /// pod can write.
    fn park(&self) -> Option<&TransactionBuffer> {
        self.buffer
            .as_ref()
            .filter(|_| self.charges == Charges::Delivered)
    }
}

/// The spend log writer the callback queues to, and what wakes its flush loop.
pub struct SpendLogs<S: LedgerStore = Evicting<PgLedgerStore>> {
    writer: Arc<SpendLogWriter<S>>,
    wake: Arc<Notify>,
    interval: Duration,
    delivery: Delivery,
}

/// The spend log callback and what it keeps for the life of the process: the writer it queues
/// to, the spend counters it charges and the host that answers it. A reloaded config registers the
/// same callback again, so no row queued under the old config is lost.
pub struct SpendLog {
    logs: Arc<SpendLogs>,
    callback: Arc<dyn ErasedCallback>,
    host: Arc<RustSpendLogHost>,
    /// The spend counters the callback charges.
    budgets: Arc<Budgets>,
    /// The rows a cold spend counter is seeded from.
    rows: Arc<Rows>,
}

impl SpendLog {
    /// The callback over `database`, charging spend counters in `redis`'s coordination client
    /// when there is one, and the writer it queues to, whose flush loop runs every
    /// `batch_write_at` and its jitter from here on. A cold counter with no row starts from the
    /// spend `auth_cache` holds.
    pub(crate) fn start(
        database: &Database,
        redis: &RedisClients,
        environment: &Environment,
        batch_write_at: Duration,
        auth_cache: Arc<AuthCache>,
        asked: SpendSettings,
    ) -> Self {
        let settings = settings(environment);
        let delivery = Delivery::serving(
            asked,
            redis.transaction_buffer.clone().map(|client| {
                let max_len = environment
                    .redis_transaction_buffer_max_len
                    .unwrap_or(10_000)
                    .max(0) as u64;
                let ttl = environment
                    .redis_transaction_buffer_ttl_seconds
                    .unwrap_or(86_400)
                    .max(0) as u64;
                TransactionBuffer::new(client).with_limits(
                    usize::try_from(max_len).unwrap_or(usize::MAX),
                    Duration::from_secs(ttl),
                )
            }),
        );
        let store = PgLedgerStore::new(
            SpendLogRepository::new(database.clone()),
            settings.transaction_timeout,
        )
        .with_charges(delivery.charges)
        .with_charge_lock_timeout(charge_lock_timeout(environment));
        let store = Evicting {
            store,
            charges: delivery.charges,
            auth_cache: auth_cache.clone(),
        };
        let logs = SpendLogs::flushed(store, settings, batch_write_at, delivery);
        let counters = SpendCounters::new(redis.coordination.clone().map(|client| Remote {
            client,
            default_ttl: REDIS_DEFAULT_TTL,
        }));
        counters.set_committed_ttl(
            QUEUE_MAX_BACKOFF
                .saturating_add(batch_write_at)
                .saturating_add(Duration::from_secs(JITTER_MAX_SECONDS))
                .saturating_mul(2),
        );
        let budgets = Arc::new(Budgets::new(Arc::new(counters)));
        let rows = Arc::new(Rows::new(database.clone()));
        let callback = SpendLogCallback::new(SpendLogParts {
            writer: logs.writer.clone(),
            budgets: budgets.clone(),
            tokens: Arc::new(TokenRedactor::new(0, Vec::new())),
        });
        Self {
            logs,
            callback: Arc::new(callback),
            host: Arc::new(RustSpendLogHost::new(Some(rows.clone()), Some(auth_cache))),
            budgets,
            rows,
        }
    }

    /// The spend settings the writer carries out, which a config has to ask for to be served.
    pub(crate) fn settings(&self) -> SpendSettings {
        self.logs.delivery.settings()
    }

    /// The Redis lists a buffered delivery appends to, which the request counters share.
    pub(crate) fn buffered(&self) -> Option<TransactionBuffer> {
        self.logs.delivery.buffer.clone()
    }

    /// The spend counters the callback charges, which a spend reset another pod announces is
    /// applied to.
    pub(crate) fn spend_counters(&self) -> &Arc<SpendCounters> {
        self.budgets.store()
    }

    /// The budget checks over the counters this callback charges, so a check reads what every
    /// served call charged, skipped for a call to a model `free` holds free.
    pub(crate) fn budget_check(&self, free: Arc<FreeModels>) -> Arc<BudgetCheck> {
        BudgetCheck::new(
            SpendReader::new(self.budgets.store().clone(), self.rows.clone()),
            free,
        )
    }

    /// The callback as one config's callback stage runs it.
    pub(crate) fn to_registered(&self) -> Registered {
        Registered::with_host(self.callback.clone(), self.host.clone())
    }

    /// Writes what is still queued, for up to [`DRAIN_DEADLINE`], once the gateway stops serving.
    pub async fn drain(&self) {
        self.logs.drain().await;
    }
}

impl<S: LedgerStore + 'static> SpendLogs<S> {
    /// A writer over `store` whose flush loop runs every `interval` from here on.
    fn flushed(
        store: S,
        settings: WriterSettings,
        interval: Duration,
        delivery: Delivery,
    ) -> Arc<Self> {
        let wake = Arc::new(Notify::new());
        let woken = wake.clone();
        let writer = Arc::new(SpendLogWriter::new(
            SpendLogFlusher::new(store, settings),
            move || woken.notify_one(),
        ));
        let logs = Arc::new(Self {
            writer,
            wake,
            interval,
            delivery,
        });
        litellm_call_scope::spawn_detached(spend_logs_write_loop(Arc::downgrade(&logs)));
        logs
    }

    /// Delivers what is queued until the queue is empty or a delivery fails. A failed ledger
    /// batch is parked in Redis, or stays queued without a buffer to park it in.
    async fn flush(&self) {
        let (park, keep_logs) = (self.delivery.park(), &self.delivery.keep_logs);
        while !self.writer.is_empty() {
            let Err(failure) =
                Box::pin(
                    self.writer
                        .flush_with_policy(PASS_ROWS, None, !*keep_logs, false),
                )
                .await
            else {
                continue;
            };
            let Some(buffer) = park else {
                tracing::error!(
                    error = %litellm_error::Report::new(&failure.error),
                    queued = self.writer.len(),
                    "Spend tracking - the spend log pass failed, its rows stay queued"
                );
                return;
            };
            let rows = self.writer.take_failed_pass(failure.pass);
            let encoded: Vec<_> = rows.iter().map(|row| row.to_json()).collect();
            match buffer.park_spend_logs(&encoded).await {
                Ok(size) => tracing::warn!(
                    parked = rows.len(),
                    dropped = size.saturating_sub(MAX_PARKED_ROWS),
                    "parked failed ledger write in Redis"
                ),
                Err(error) => {
                    tracing::warn!(%error, "Redis parking failed, keeping ledger rows for retry");
                    self.writer.enqueue(rows, true);
                }
            }
            return;
        }
    }

    /// Writes what is still queued, for up to [`DRAIN_DEADLINE`], once the gateway stops serving.
    pub async fn drain(&self) {
        if tokio::time::timeout(DRAIN_DEADLINE, async {
            self.writer.idle().await;
            self.flush().await;
        })
        .await
        .is_err()
        {
            tracing::error!(
                queued = self.writer.len(),
                "Spend tracking - shutdown gave up on the spend logs still queued"
            );
        }
    }
}

/// The flush loop of `logs`, until the gateway drops them.
async fn spend_logs_write_loop<S: LedgerStore + 'static>(logs: Weak<SpendLogs<S>>) {
    loop {
        let Some((wake, interval)) = logs
            .upgrade() // this fails when the process drops the spendlogs
            .map(|logs| (logs.wake.clone(), logs.interval))
        else {
            return;
        };
        let jitter = rand::thread_rng().gen_range(0..=JITTER_MAX_SECONDS);
        tokio::select! {
            () = tokio::time::sleep(periodic::interval(interval, jitter)) => {}
            () = wake.notified() => {}
        }
        let Some(logs) = logs.upgrade() else {
            return;
        };
        logs.flush().await;
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use litellm_repositories::SpendLogWrite;
    use litellm_spend_log_writer::QueuedSpendLog;
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    /// A ledger that counts the rows it wrote, or refuses every write while `down`.
    #[derive(Default)]
    struct Ledger {
        written: AtomicUsize,
        down: AtomicBool,
    }

    struct Shared(Arc<Ledger>);

    impl LedgerStore for Shared {
        async fn insert(&self, writes: &[SpendLogWrite]) -> Result<usize, litellm_db::Error> {
            if self.0.down.load(Ordering::SeqCst) {
                return Err(litellm_db::Error::TransactionTimedOut);
            }
            self.0.written.fetch_add(writes.len(), Ordering::SeqCst);
            Ok(writes.len())
        }
    }

    fn charged_member_of_a_project() -> SpendLogWrite {
        let payload = json!({
            "request_id": "r",
            "call_type": "acompletion",
            "api_key": "hashed",
            "startTime": "2026-11-02T12:00:00+00:00",
            "model": "claude",
            "spend": 0.25,
            "metadata": {
                "accounting_entities": {
                    "api_key": "hashed",
                    "user": "u1",
                    "team_id": "t1",
                    "project_id": "p1",
                },
            },
        });
        let serde_json::Value::Object(accounting_payload) = payload else {
            unreachable!("the payload is an object")
        };
        SpendLogWrite {
            log: None,
            delivery: Some(litellm_repositories::SpendLogDelivery {
                delivery_id: "d".to_owned(),
                request_id: "r".to_owned(),
                accounting_payload,
                is_batch: false,
            }),
        }
    }

    fn cached(objects: &[AuthObject]) -> Arc<AuthCache> {
        let cache = AuthCache::new(None, Default::default());
        objects.iter().for_each(|object| {
            cache
                .set_local(object, litellm_python_compat::Value::from(1_i64), None)
                .unwrap();
        });
        Arc::new(cache)
    }

    #[rstest]
    #[case::the_project(Charges::Applied, AuthObject::Project("p1".to_owned()), false)]
    #[case::the_members_reservation(
        Charges::Applied,
        AuthObject::TeamMembershipReservation { user_id: "u1".to_owned(), team_id: "t1".to_owned() },
        false
    )]
    #[case::another_project(Charges::Applied, AuthObject::Project("p2".to_owned()), true)]
    #[case::the_team_itself(Charges::Applied, AuthObject::Team("t1".to_owned()), true)]
    #[case::a_delivery_not_applied_yet(Charges::Delivered, AuthObject::Project("p1".to_owned()), true)]
    #[tokio::test]
    async fn an_applied_charge_drops_the_cached_rows_python_drops(
        #[case] charges: Charges,
        #[case] object: AuthObject,
        #[case] kept: bool,
    ) {
        let auth_cache = cached(std::slice::from_ref(&object));
        let store = Evicting {
            store: Shared(Arc::default()),
            charges,
            auth_cache: auth_cache.clone(),
        };
        assert_eq!(
            store
                .insert(&[charged_member_of_a_project()])
                .await
                .unwrap(),
            1
        );
        assert_eq!(auth_cache.get_local(&object).unwrap().is_some(), kept);
    }

    fn unbuffered(accounting: AccountingMode, keep_logs: bool) -> SpendSettings {
        SpendSettings {
            accounting,
            buffered: false,
            keep_logs,
        }
    }

    #[rstest]
    #[case::direct(
        unbuffered(AccountingMode::Direct, true),
        unbuffered(AccountingMode::Direct, true)
    )]
    #[case::ledger(
        unbuffered(AccountingMode::Ledger, true),
        unbuffered(AccountingMode::Ledger, true)
    )]
    #[case::logs_turned_off(
        unbuffered(AccountingMode::Direct, false),
        unbuffered(AccountingMode::Direct, true)
    )]
    #[case::buffered_with_no_redis(
        SpendSettings { buffered: true, ..unbuffered(AccountingMode::Ledger, false) },
        unbuffered(AccountingMode::Ledger, true)
    )]
    fn an_unbuffered_delivery_charges_as_asked_and_keeps_the_logs(
        #[case] asked: SpendSettings,
        #[case] carried_out: SpendSettings,
    ) {
        let delivery = Delivery::serving(asked, None);
        assert_eq!(delivery.settings(), carried_out);
        assert!(delivery.park().is_none());
    }

    fn row(request_id: &str) -> QueuedSpendLog {
        let row = json!({
            "request_id": request_id,
            "call_type": "anthropic_messages",
            "api_key": "hashed",
            "spend": 0.25,
            "total_tokens": 3,
            "prompt_tokens": 1,
            "completion_tokens": 2,
            "startTime": "2026-11-02T12:00:00+00:00",
            "endTime": "2026-11-02T12:00:01+00:00",
            "completionStartTime": null,
            "model": "claude",
            "model_id": "deployment",
            "model_group": "claude",
            "mcp_namespaced_tool_name": null,
            "agent_id": null,
            "billing_agent_id": null,
            "api_base": "https://example.test",
            "user": "user",
            "metadata": "{\"status\": \"success\"}",
            "cache_hit": "False",
            "cache_key": "Cache OFF",
            "request_tags": "[]",
            "team_id": "",
            "organization_id": "",
            "end_user": "",
            "requester_ip_address": null,
            "custom_llm_provider": "anthropic",
            "messages": "[]",
            "response": "{}",
            "proxy_server_request": "{}",
            "session_id": null,
            "request_duration_ms": 1000,
            "status": "success",
            "litellm_call_id": null,
        });
        QueuedSpendLog::from_python(&row.to_string()).unwrap()
    }

    /// Spend logs over `ledger` with `queued` rows waiting and a flush loop that only a wake
    /// starts.
    fn queued(ledger: &Arc<Ledger>, queued: usize) -> Arc<SpendLogs<Shared>> {
        let logs = SpendLogs::flushed(
            Shared(ledger.clone()),
            WriterSettings::default(),
            Duration::from_secs(3_600),
            Delivery::default(),
        );
        let rows = (0..queued).map(|n| row(&format!("row-{n}"))).collect();
        logs.writer.enqueue(rows, false);
        logs
    }

    async fn written(ledger: &Ledger, rows: usize) -> usize {
        for _ in 0..200 {
            if ledger.written.load(Ordering::SeqCst) >= rows {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        ledger.written.load(Ordering::SeqCst)
    }

    #[rstest]
    #[tokio::test]
    async fn a_row_that_asks_for_a_pass_is_written_before_the_interval() {
        let ledger = Arc::new(Ledger::default());
        let logs = queued(&ledger, 3);
        logs.writer.request_flush();
        assert_eq!((written(&ledger, 3).await, logs.writer.len()), (3, 0));
    }

    #[rstest]
    #[tokio::test]
    async fn a_pass_that_fails_keeps_its_rows_for_the_next() {
        let ledger = Arc::new(Ledger::default());
        ledger.down.store(true, Ordering::SeqCst);
        let logs = queued(&ledger, 2);
        logs.flush().await;
        let kept = logs.writer.len();
        ledger.down.store(false, Ordering::SeqCst);
        logs.flush().await;
        assert_eq!(
            (
                kept,
                ledger.written.load(Ordering::SeqCst),
                logs.writer.len()
            ),
            (2, 2, 0)
        );
    }

    #[rstest]
    #[tokio::test]
    async fn shutdown_writes_what_is_still_queued() {
        let ledger = Arc::new(Ledger::default());
        let logs = queued(&ledger, 4);
        logs.drain().await;
        assert_eq!(
            (ledger.written.load(Ordering::SeqCst), logs.writer.len()),
            (4, 0)
        );
    }

    #[rstest]
    #[case::the_proxys_defaults(Environment::default(), (64_000_000, 2_000_000, 100))]
    #[case::the_variables_set(
        Environment {
            spend_log_queue_max_bytes: Some(1_000),
            spend_log_write_batch_max_bytes: Some(500),
            spend_log_write_batch_max_rows: Some(0),
            ..Environment::default()
        },
        (1_000, 500, 1)
    )]
    fn the_writers_limits_come_from_the_environment(
        #[case] environment: Environment,
        #[case] limits: (usize, usize, usize),
    ) {
        let settings = settings(&environment);
        assert_eq!(
            (
                settings.queue_max_bytes,
                settings.write_batch_max_bytes,
                settings.write_batch_max_rows
            ),
            limits
        );
    }
}
