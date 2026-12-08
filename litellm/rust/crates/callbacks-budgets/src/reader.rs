//! `get_current_spend` for a lifetime counter: what a budget is checked against before a call.
//!
//! The counter is read from Redis first, since every pod charges it there, and from this process's
//! memory only when Redis cannot answer, as memory holds only this pod's charges. A clean Redis miss
//! is a cold counter, seeded once from its row under the counter's seed lock (`SET NX`, so one pod
//! wins). For a cold counter with no row, a read answers the spend the caller's plan read and
//! writes nothing, as `get_current_spend` does.
//!
//! A counter Redis reloaded from an older snapshot reads below the spend its caller already knows
//! of, so a read under the budget that is below that spend is held to its row's spend as a floor,
//! and the counter is raised to it with `set_max`, never lowered. The floor is kept in memory for
//! [`FLOOR_TTL`], so a counter that stays stale costs one row read per window.
//!
//! Unlike Python, a kept floor never raises a counter that reads below it. Only a reset lowers a
//! counter once its floor was kept, and Python's budget reset job zeroes the row and deletes the
//! counter without announcing a floor, so a kept floor above the counter is reread from the row.
//!
//! As in Python, an end user's counter is never seeded from its row, only floored by it.
//!
//! Python's budget reset job zeroes a row, or leaves it a carried spend, advances its
//! `budget_reset_at` and deletes the counter from its own process and Redis, so without Redis
//! nothing reaches this process's memory copy. A read that names its row's `budget_reset_at`
//! keeps it in the copy's own memory entry, so it expires and is evicted with the copy. The job
//! rolls a row over only once its `budget_reset_at` has passed, while `/key/update` can move it to
//! any later or earlier time before that, so another time named before the kept one is near is an
//! edit, kept with the copy, and one named from then on, or a copy with none kept with it, drops the
//! copy and its floor and seeds the counter from the row again (`SpendCounters::follow_period`).
//! The shared Redis counter is left to the reset job, since deleting it again here would drop
//! charges other pods made in the new period that the row does not hold yet.
//!
//! The caller's row comes from the auth cache, so it can name the period before the reset for as
//! long as that cache keeps it. A counter about to refuse reads its row's period straight from the
//! database once the period this process keeps for it is about to end, since Python's reset job
//! rolls a row over only after that. It reads at most once per [`FLOOR_TTL`] per counter, and at most
//! [`PERIOD_READS_AT_ONCE`](litellm_redis_store::spend_counters::PERIOD_READS_AT_ONCE) reads run at
//! a time in this process. When the row names a period taken for a reset it rolls the copy over as above and
//! seeds it from the spend that read found. A read that is not due, finds every slot taken, fails
//! or finds nothing leaves the refusal as it was, and a counter under its budget reads nothing more.

use std::sync::Arc;

use futures_util::future::BoxFuture;
use litellm_python_compat::datetime::IsoDateTime;
use litellm_redis_store::{
    Error, Number,
    spend_counters::{FLOOR_TTL, Followed, LostSeed, SpendCounter, SpendCounters},
};

/// The spend a counter's row holds, `None` when it has no row or the read failed.
pub trait RowSpend: Send + Sync {
    fn find_spend<'a>(&'a self, counter: &'a SpendCounter) -> BoxFuture<'a, Option<f64>>;

    /// The spend and `budget_reset_at` of `counter`'s row, `None` for a counter whose budget
    /// period is not read, without a row or when the read failed.
    fn find_period<'a>(&'a self, counter: &'a SpendCounter) -> BoxFuture<'a, Option<RowPeriod>>;

    /// The spend a cold counter is seeded from, with the `budget_reset_at` the same read of its row
    /// found, none for a counter whose budget period is not read. `None` without a row or when the
    /// read failed.
    fn find_spend_and_period<'a>(
        &'a self,
        counter: &'a SpendCounter,
    ) -> BoxFuture<'a, Option<RowPeriod>> {
        Box::pin(async move {
            self.find_spend(counter).await.map(|spend| RowPeriod {
                spend,
                budget_reset_at: None,
            })
        })
    }
}

/// A counter's row as a budget period check reads it straight from the database.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RowPeriod {
    pub spend: f64,
    pub budget_reset_at: Option<IsoDateTime>,
}

/// Reads a counter's current spend from the store the spend log charges, seeding and repairing it
/// from its row. `rows` is the proxy's database, since without one a counter can be
/// neither seeded nor floored.
pub struct SpendReader {
    store: Arc<SpendCounters>,
    rows: Arc<dyn RowSpend>,
}

/// What a cold counter's seed under its lock found.
enum Seed {
    /// Another task in this process seeded it while this one waited for the lock.
    Warm(f64),
    FromRow {
        spend: f64,
        seeded: Result<Number, Error>,
    },
    NoRow,
}

impl Seed {
    /// The spend a read answers from what the seed found, `fallback_spend` when there is no row.
    fn answer(self, fallback_spend: f64) -> f64 {
        match self {
            Self::Warm(current) => current,
            Self::FromRow { spend, seeded } => seeded.map_or(spend, Number::as_f64),
            Self::NoRow => fallback_spend,
        }
    }
}

impl SpendReader {
    pub fn new(store: Arc<SpendCounters>, rows: Arc<dyn RowSpend>) -> Self {
        Self { store, rows }
    }

    /// What `counter` holds, a cold one first seeded, and one under `max_budget` held to its row's
    /// spend when it reads below `fallback_spend`, the spend its caller's row was read with.
    /// `budget_reset_at` is that row's, and a copy kept from an earlier budget period is read again.
    pub async fn current(
        &self,
        counter: &SpendCounter,
        fallback_spend: f64,
        max_budget: Option<f64>,
        budget_reset_at: Option<IsoDateTime>,
    ) -> f64 {
        let (kept, reseeded) = match budget_reset_at {
            Some(reset_at) => {
                let (kept, reseeded) = self.follow(counter, reset_at).await;
                (Some(kept), reseeded)
            }
            None => (None, None),
        };
        let current = match reseeded {
            Some(seeded) => seeded,
            None => self.cached_or_seeded(counter, kept).await,
        }
        .answer(fallback_spend);
        let current = match (kept, max_budget) {
            (Some(kept), Some(max_budget)) if current >= max_budget => {
                self.roll_over(counter, kept).await.unwrap_or(current)
            }
            _ => current,
        };
        if max_budget.is_none_or(|max_budget| current >= max_budget) || fallback_spend <= current {
            return current;
        }
        match self.floor(counter, current).await {
            Some(floor) if floor > current => {
                self.repair(counter, floor).await;
                floor
            }
            Some(_) => current,
            None => fallback_spend,
        }
    }

    /// The spend of a counter about to refuse once its row names a budget period that
    /// [`SpendCounters::follow_period`] takes for a reset, seeded from the spend the same row read
    /// found. The copy is dropped and seeded under the counter's seed lock, which a memory-only
    /// charge also takes, so a charge landing meanwhile adds to the seeded copy instead of starting
    /// a new copy without the row's spend. The answer is never below that spend, which the row
    /// holds for the period it names, since another pod's charge can recreate the Redis counter the
    /// reset job deleted holding only that charge. `None` leaves the refusal: `kept` is more than
    /// [`SKEW_MARGIN`](litellm_redis_store::spend_counters::SKEW_MARGIN) away, the row was read for
    /// this counter within [`FLOOR_TTL`], every read slot is taken, the read failed, or the period
    /// is not a reset.
    async fn roll_over(&self, counter: &SpendCounter, kept: IsoDateTime) -> Option<f64> {
        let _reading = self.store.claim_period_read(counter, kept)?;
        let row = self.rows.find_period(counter).await?;
        let named = row.budget_reset_at?;
        let _seeding = self.store.lock_seeds(std::slice::from_ref(counter)).await;
        let Followed::Rolled(_) = self
            .store
            .follow_period(counter, named)
            .and_then(|followed| {
                if let Followed::Rolled(_) = followed {
                    self.store
                        .set_floor(counter, Number::Float(row.spend), Some(FLOOR_TTL))?;
                }
                Ok(followed)
            })
            .inspect_err(|error| tracing::debug!(%error, "rolling a spend counter over to its row's budget period failed"))
            .ok()?
        else {
            return None;
        };
        let current = match self.read_cached_spend(counter).await {
            Some(current) => current,
            None => self
                .store
                .seed(counter, Number::Float(row.spend), LostSeed::ReturnSeed)
                .await
                .map_or(row.spend, Number::as_f64),
        };
        Some(current.max(row.spend))
    }

    async fn read_cached_spend(&self, counter: &SpendCounter) -> Option<f64> {
        let read = self.store.read(counter).await.ok()?;
        read.value().map(Number::as_f64)
    }

    /// Follows the `budget_reset_at` the caller's row names, answering the period kept and, when
    /// the copy was dropped for a reset, what the counter holds after. The drop and the reseed run
    /// under the counter's seed lock, which a memory-only charge also takes, so a charge landing
    /// meanwhile adds to the reseeded copy instead of starting one without the row's spend.
    async fn follow(
        &self,
        counter: &SpendCounter,
        reset_at: IsoDateTime,
    ) -> (IsoDateTime, Option<Seed>) {
        let seeding = match self.store.rolls_over(counter, reset_at) {
            Ok(true) => Some(self.store.lock_seeds(std::slice::from_ref(counter)).await),
            _ => None,
        };
        match self.store.follow_period(counter, reset_at) {
            Ok(Followed::Rolled(period)) if seeding.is_some() => (
                period,
                Some(self.cached_or_seeded_locked(counter, Some(period)).await),
            ),
            Ok(followed) => (followed.period(), None),
            Err(error) => {
                tracing::debug!(%error, "following a spend counter's budget period in memory failed");
                (reset_at, None)
            }
        }
    }

    /// What `counter` holds, a cold one seeded from its row with `period`, the budget period the
    /// caller's row names, kept beside the seeded copy.
    async fn cached_or_seeded(&self, counter: &SpendCounter, period: Option<IsoDateTime>) -> Seed {
        match self.read_cached_spend(counter).await {
            Some(current) => Seed::Warm(current),
            None => self.seed(counter, period).await,
        }
    }

    /// [`Self::cached_or_seeded`] for a caller already holding the counter's seed lock.
    async fn cached_or_seeded_locked(
        &self,
        counter: &SpendCounter,
        period: Option<IsoDateTime>,
    ) -> Seed {
        match self.read_cached_spend(counter).await {
            Some(current) => Seed::Warm(current),
            None => self.seed_from_row(counter, period).await,
        }
    }

    /// `SpendCounterReseed.coalesced`: seeds a cold counter from its row under the counter's seed
    /// lock, so concurrent seeds in this process read the row once.
    async fn seed(&self, counter: &SpendCounter, period: Option<IsoDateTime>) -> Seed {
        let locks = self.store.lock_seeds(std::slice::from_ref(counter)).await;
        if locks.has_waited()
            && let Some(current) = self.read_cached_spend(counter).await
        {
            return Seed::Warm(current);
        }
        self.seed_from_row(counter, period).await
    }

    /// Seeds `counter` from its row, keeping with the copy the `budget_reset_at` the same row read
    /// found in place of `period`, which may come from a cached row read before a reset, so a
    /// copy of the new period's spend is never kept under the old period.
    async fn seed_from_row(&self, counter: &SpendCounter, period: Option<IsoDateTime>) -> Seed {
        let stored = match counter {
            SpendCounter::EndUser(_) => None,
            _ => self.rows.find_spend_and_period(counter).await,
        };
        match stored {
            Some(row) => Seed::FromRow {
                spend: row.spend,
                seeded: self
                    .store
                    .seed_in_period(
                        counter,
                        Number::Float(row.spend),
                        LostSeed::ReturnSeed,
                        row.budget_reset_at.or(period),
                    )
                    .await,
            },
            None => Seed::NoRow,
        }
    }

    /// `_authoritative_floor_spend`: the row's spend, read at most once per [`FLOOR_TTL`] while the
    /// counter reads at or above it. A reset announced while the row was read wins over what the
    /// read found.
    async fn floor(&self, counter: &SpendCounter, current: f64) -> Option<f64> {
        let kept = || self.store.floor(counter).ok().flatten().map(Number::as_f64);
        match kept() {
            Some(floor) if floor <= current => return Some(floor),
            Some(_) => {
                if let Err(error) = self.store.delete_floor(counter) {
                    tracing::debug!(%error, "dropping a spend counter's kept floor failed");
                }
            }
            None => {}
        }
        let spend = self.rows.find_spend(counter).await?;
        if let Some(floor) = kept() {
            return Some(floor);
        }
        if let Err(error) = self
            .store
            .set_floor(counter, Number::Float(spend), Some(FLOOR_TTL))
        {
            tracing::debug!(%error, "keeping a spend counter's floor in memory failed");
        }
        Some(spend)
    }

    /// `_repair_stale_spend_counter`: raises the counter to its row's spend, never lowering it.
    async fn repair(&self, counter: &SpendCounter, spend: f64) {
        if let Err(error) = self.store.set_max(counter, Number::Float(spend)).await {
            tracing::debug!(%error, "raising a stale spend counter to its row's spend failed");
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{
        collections::HashMap,
        sync::{
            Mutex,
            atomic::{AtomicU64, AtomicUsize, Ordering},
        },
        time::Duration,
    };

    use litellm_redis_client::{
        Credentials, Namespace, RedisClient, RedisConfig, RedisUrl, Target, Timeouts,
    };
    use litellm_redis_store::{
        Clock, Remote,
        spend_counters::{PERIOD_READS_AT_ONCE, SKEW_MARGIN},
    };
    use litellm_redis_testing::RedisServer;
    use litellm_secret_value::SecretValue;
    use rstest::{fixture, rstest};
    use tokio::sync::Semaphore;

    use super::*;

    /// The spend and budget period each counter's row holds, by key, counting the reads of each.
    /// A spend read moves `clock` on by a second when there is one.
    #[derive(Default)]
    struct Rows {
        spend: Mutex<HashMap<String, f64>>,
        periods: Mutex<HashMap<String, IsoDateTime>>,
        reads: AtomicUsize,
        period_reads: AtomicUsize,
        clock: Option<Arc<AtomicU64>>,
        stalled: Option<Arc<Semaphore>>,
        charged_elsewhere: Option<(Arc<SpendCounters>, f64)>,
    }

    impl Rows {
        fn holding(counter: &SpendCounter, spend: Option<f64>) -> Arc<Self> {
            Arc::new(Self {
                spend: Mutex::new(
                    spend
                        .map(|spend| (counter.key(), spend))
                        .into_iter()
                        .collect(),
                ),
                ..Self::default()
            })
        }

        /// `holding`, with every read taking a second of `seconds`.
        fn taking_a_second(
            counter: &SpendCounter,
            spend: f64,
            seconds: Arc<AtomicU64>,
        ) -> Arc<Self> {
            Arc::new(Self {
                spend: Mutex::new([(counter.key(), spend)].into_iter().collect()),
                clock: Some(seconds),
                ..Self::default()
            })
        }

        /// What a budget reset leaves in the row: its spend zeroed, or the spend it carries over.
        fn reset(&self, counter: &SpendCounter, carried: f64) {
            self.spend.lock().unwrap().insert(counter.key(), carried);
        }

        /// What Python's budget reset job writes to the row: `carried` spend and `next` period.
        fn roll(&self, counter: &SpendCounter, carried: f64, next: IsoDateTime) {
            self.reset(counter, carried);
            self.periods.lock().unwrap().insert(counter.key(), next);
        }

        /// Rows of `counters`, each over a budget of 10 with 12.5 spent in the period ending on day
        /// 0, whose period reads wait for `release`.
        fn exhausted_stalling(counters: &[SpendCounter], release: Arc<Semaphore>) -> Arc<Self> {
            Arc::new(Self {
                spend: Mutex::new(counters.iter().map(|c| (c.key(), 12.5)).collect()),
                periods: Mutex::new(counters.iter().map(|c| (c.key(), day(0))).collect()),
                stalled: Some(release),
                ..Self::default()
            })
        }

        async fn until_period_reads(&self, count: usize) {
            while self.period_reads() < count {
                tokio::task::yield_now().await;
            }
        }

        fn reads(&self) -> usize {
            self.reads.load(Ordering::SeqCst)
        }

        fn period_reads(&self) -> usize {
            self.period_reads.load(Ordering::SeqCst)
        }
    }

    impl RowSpend for Rows {
        fn find_spend<'a>(&'a self, counter: &'a SpendCounter) -> BoxFuture<'a, Option<f64>> {
            Box::pin(async move {
                self.reads.fetch_add(1, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(20)).await;
                if let Some(seconds) = &self.clock {
                    seconds.fetch_add(1, Ordering::SeqCst);
                }
                self.spend.lock().unwrap().get(&counter.key()).copied()
            })
        }

        /// A spend read, as a seed makes it, that also finds the row's period.
        fn find_spend_and_period<'a>(
            &'a self,
            counter: &'a SpendCounter,
        ) -> BoxFuture<'a, Option<RowPeriod>> {
            Box::pin(async move {
                let spend = self.find_spend(counter).await?;
                Some(RowPeriod {
                    spend,
                    budget_reset_at: self.periods.lock().unwrap().get(&counter.key()).copied(),
                })
            })
        }

        fn find_period<'a>(
            &'a self,
            counter: &'a SpendCounter,
        ) -> BoxFuture<'a, Option<RowPeriod>> {
            Box::pin(async move {
                self.period_reads.fetch_add(1, Ordering::SeqCst);
                if let Some(release) = &self.stalled {
                    drop(release.acquire().await);
                }
                if let Some((other_pod, charge)) = &self.charged_elsewhere {
                    other_pod
                        .set(counter, Number::Float(*charge), None)
                        .await
                        .unwrap();
                }
                let spend = self.spend.lock().unwrap().get(&counter.key()).copied()?;
                Some(RowPeriod {
                    spend,
                    budget_reset_at: self.periods.lock().unwrap().get(&counter.key()).copied(),
                })
            })
        }
    }

    fn team() -> SpendCounter {
        SpendCounter::Team {
            team_id: "t".to_owned(),
            window: None,
        }
    }

    fn end_user() -> SpendCounter {
        SpendCounter::EndUser("e".to_owned())
    }

    fn key() -> SpendCounter {
        SpendCounter::Key {
            token: "k".to_owned(),
            window: None,
        }
    }

    /// The `budget_reset_at` `day` days after 1970-01-01.
    fn day(day: i64) -> IsoDateTime {
        IsoDateTime::utc(day * 86_400_000_000)
    }

    /// A reader with no Redis over a key whose row holds 12.5 against a budget of 10.
    fn over_budget_without_redis() -> (SpendReader, Arc<SpendCounters>, Arc<Rows>) {
        let store = Arc::new(SpendCounters::new(None));
        let rows = Rows::holding(&key(), Some(12.5));
        (SpendReader::new(store.clone(), rows.clone()), store, rows)
    }

    /// A memory clock at zero seconds that a test moves through the counter.
    fn clock() -> (Clock, Arc<AtomicU64>) {
        let seconds = Arc::new(AtomicU64::new(0));
        let read = seconds.clone();
        let clock: Clock = Arc::new(move || Duration::from_secs(read.load(Ordering::SeqCst)));
        (clock, seconds)
    }

    #[fixture]
    async fn server() -> RedisServer {
        RedisServer::start().await.unwrap()
    }

    fn store(server: &RedisServer) -> Arc<SpendCounters> {
        let client = RedisClient::new(RedisConfig {
            target: Target::Url(RedisUrl {
                url: SecretValue::new(server.url().to_owned()),
                tls: None,
                db: None,
                username: None,
                password: None,
            }),
            credentials: Credentials::NONE,
            namespace: Namespace::default(),
            timeouts: Timeouts::new(Duration::from_millis(500), None),
            breaker: None,
            events: None,
            health_check: None,
            keepalive: true,
        })
        .unwrap();
        Arc::new(SpendCounters::new(Some(Remote {
            client,
            default_ttl: Duration::from_secs(60),
        })))
    }

    /// What Redis holds for `counter`, as another pod reads it.
    async fn in_redis(server: &RedisServer, counter: &SpendCounter) -> Option<f64> {
        store(server)
            .read(counter)
            .await
            .unwrap()
            .value()
            .map(Number::as_f64)
    }

    async fn held(store: &SpendCounters, counter: &SpendCounter, spend: f64) {
        store
            .set(counter, Number::Float(spend), None)
            .await
            .unwrap();
    }

    #[rstest]
    #[tokio::test]
    async fn a_warm_counter_answers_from_redis_without_reading_its_row(
        #[future] server: RedisServer,
    ) {
        let server = server.await;
        let store = store(&server);
        held(&store, &team(), 2.0).await;
        let rows = Rows::holding(&team(), Some(9.0));
        let reader = SpendReader::new(store, rows.clone());

        let current = reader.current(&team(), 0.0, Some(10.0), None).await;

        assert_eq!((current, rows.reads()), (2.0, 0));
    }

    #[rstest]
    #[tokio::test]
    async fn a_cold_counter_is_seeded_from_its_row_for_every_pod(#[future] server: RedisServer) {
        let server = server.await;
        let reader = SpendReader::new(store(&server), Rows::holding(&team(), Some(4.0)));

        let read = reader.current(&team(), 1.0, None, None).await;

        assert_eq!((read, in_redis(&server, &team()).await), (4.0, Some(4.0)));
    }

    /// `get_current_spend` answers the caller's spend for a counter with no row and writes
    /// nothing, as only `ensure_spend_counter_initialized` seeds a counter from it.
    #[rstest]
    #[case::a_team_without_a_row(team(), None, 3.0)]
    #[case::a_team_with_nothing_spent(team(), None, 0.0)]
    #[case::an_end_user_whatever_its_row_holds(end_user(), Some(4.0), 1.0)]
    #[tokio::test]
    async fn a_cold_counter_without_a_row_answers_the_plans_spend_and_writes_nothing(
        #[future] server: RedisServer,
        #[case] counter: SpendCounter,
        #[case] row: Option<f64>,
        #[case] fallback_spend: f64,
    ) {
        let server = server.await;
        let store = store(&server);
        let reader = SpendReader::new(store.clone(), Rows::holding(&counter, row));

        let read = reader.current(&counter, fallback_spend, None, None).await;

        assert_eq!(
            (
                read,
                in_redis(&server, &counter).await,
                store.get_local(&counter).unwrap()
            ),
            (fallback_spend, None, None)
        );
    }

    #[rstest]
    #[tokio::test]
    async fn concurrent_reads_of_a_cold_counter_read_its_row_once(#[future] server: RedisServer) {
        let server = server.await;
        let rows = Rows::holding(&team(), Some(4.0));
        let reader = SpendReader::new(store(&server), rows.clone());

        let counter = team();
        let (first, second) = tokio::join!(
            reader.current(&counter, 0.0, None, None),
            reader.current(&counter, 0.0, None, None)
        );

        assert_eq!((first, second, rows.reads()), (4.0, 4.0, 1));
    }

    #[rstest]
    #[case::below_its_row_is_raised_to_it(1.0, 3.0, Some(10.0), Some(5.0), 5.0, 5.0)]
    #[case::at_its_budget_is_left(12.0, 13.0, Some(10.0), Some(15.0), 12.0, 12.0)]
    #[case::without_a_budget_is_left(1.0, 3.0, None, Some(5.0), 1.0, 1.0)]
    #[case::at_its_plans_spend_is_left(3.0, 3.0, Some(10.0), Some(5.0), 3.0, 3.0)]
    #[case::without_a_row_answers_the_plans_spend(1.0, 3.0, Some(10.0), None, 3.0, 1.0)]
    #[case::above_its_row_is_left(1.0, 3.0, Some(10.0), Some(0.5), 1.0, 1.0)]
    #[tokio::test]
    async fn a_counter_that_reads_below_its_plans_spend_is_held_to_its_row(
        #[future] server: RedisServer,
        #[case] counter: f64,
        #[case] fallback_spend: f64,
        #[case] max_budget: Option<f64>,
        #[case] row: Option<f64>,
        #[case] current: f64,
        #[case] left: f64,
    ) {
        let server = server.await;
        let store = store(&server);
        held(&store, &team(), counter).await;
        let reader = SpendReader::new(store, Rows::holding(&team(), row));

        let read = reader
            .current(&team(), fallback_spend, max_budget, None)
            .await;

        assert_eq!(
            (read, in_redis(&server, &team()).await),
            (current, Some(left))
        );
    }

    #[rstest]
    #[tokio::test]
    async fn a_stale_counter_reads_its_row_once_per_floor_window(#[future] server: RedisServer) {
        let server = server.await;
        let store = store(&server);
        held(&store, &team(), 1.0).await;
        let rows = Rows::holding(&team(), Some(2.0));
        let reader = SpendReader::new(store, rows.clone());

        let first = reader.current(&team(), 3.0, Some(10.0), None).await;
        let second = reader.current(&team(), 3.0, Some(10.0), None).await;

        assert_eq!((first, second, rows.reads()), (2.0, 2.0, 1));
    }

    #[rstest]
    #[tokio::test]
    async fn a_reset_floor_keeps_a_just_reset_counter_from_being_raised_back(
        #[future] server: RedisServer,
    ) {
        let server = server.await;
        let store = store(&server);
        held(&store, &team(), 0.0).await;
        store
            .set_floor(&team(), Number::Float(0.0), Some(FLOOR_TTL))
            .unwrap();
        let reader = SpendReader::new(store, Rows::holding(&team(), Some(5.0)));

        let read = reader.current(&team(), 3.0, Some(10.0), None).await;

        assert_eq!((read, in_redis(&server, &team()).await), (0.0, Some(0.0)));
    }

    /// Python's budget reset job zeroes the row and deletes the counter without announcing a
    /// floor, and another pod may reseed the counter from the zeroed row before this one reads
    /// it. The caller's plan still carries the spend from before the reset, so the floor this
    /// process kept from before it must not raise the counter back.
    #[rstest]
    #[case::deleted(None)]
    #[case::reseeded_by_another_pod(Some(0.0))]
    #[tokio::test]
    async fn a_budget_reset_is_not_undone_by_the_floor_kept_from_before_it(
        #[future] server: RedisServer,
        #[case] after_reset: Option<f64>,
    ) {
        let server = server.await;
        let store = store(&server);
        held(&store, &team(), 1.0).await;
        let rows = Rows::holding(&team(), Some(5.0));
        let reader = SpendReader::new(store.clone(), rows.clone());
        let before = reader.current(&team(), 5.0, Some(10.0), None).await;
        rows.reset(&team(), 0.0);
        store.delete(std::slice::from_ref(&team())).await.unwrap();
        if let Some(spend) = after_reset {
            held(&store, &team(), spend).await;
        }

        let after = reader.current(&team(), 5.0, Some(10.0), None).await;

        assert_eq!(
            (before, after, in_redis(&server, &team()).await),
            (5.0, 0.0, Some(0.0))
        );
    }

    #[rstest]
    #[tokio::test]
    async fn an_unreachable_redis_answers_from_this_processs_memory(#[future] server: RedisServer) {
        let server = server.await;
        let store = store(&server);
        store.set_local(&team(), Number::Float(3.0), None).unwrap();
        server.stop().await.unwrap();
        let reader = SpendReader::new(store, Rows::holding(&team(), Some(1.0)));

        assert_eq!(reader.current(&team(), 0.0, None, None).await, 3.0);
    }

    /// Without Redis, Python's budget reset job reaches only the key's row: it leaves the row a
    /// zeroed or carried spend and a later `budget_reset_at`. This process's copy, read over the
    /// budget before the reset, is read again from the row once the caller's row names the later
    /// period, and kept while it names the same, an earlier or no period.
    #[rstest]
    #[case::a_later_period_reads_the_zeroed_row(Some(day(1)), Some(day(31)), 0.0, 0.0)]
    #[case::a_later_period_reads_a_carried_spend_over_the_budget(
        Some(day(1)),
        Some(day(31)),
        11.0,
        11.0
    )]
    #[case::a_later_period_reads_a_carried_spend_under_the_budget(
        Some(day(1)),
        Some(day(31)),
        4.0,
        4.0
    )]
    #[case::the_same_period_keeps_the_copy(Some(day(1)), Some(day(1)), 0.0, 12.5)]
    #[case::an_earlier_period_keeps_the_copy(Some(day(31)), Some(day(1)), 0.0, 12.5)]
    #[case::a_row_with_no_reset_time_keeps_the_copy(None, None, 0.0, 12.5)]
    #[case::a_reset_time_dropped_from_the_row_keeps_the_copy(Some(day(1)), None, 0.0, 12.5)]
    #[tokio::test]
    async fn without_redis_a_copy_from_an_earlier_budget_period_is_read_from_the_row_again(
        #[case] read_under: Option<IsoDateTime>,
        #[case] reset_to: Option<IsoDateTime>,
        #[case] carried: f64,
        #[case] after: f64,
    ) {
        let (reader, _, rows) = over_budget_without_redis();
        let before = reader.current(&key(), 12.5, Some(10.0), read_under).await;
        rows.reset(&key(), carried);

        let read = reader.current(&key(), carried, Some(10.0), reset_to).await;

        assert_eq!((before, read), (12.5, after));
    }

    /// A copy this process made without a read that named its period, as a charge makes one, may
    /// hold spend from before a reset, so the first read that names a period reads the row.
    #[rstest]
    #[tokio::test]
    async fn without_redis_a_copy_kept_with_no_period_is_read_from_the_row() {
        let (reader, store, rows) = over_budget_without_redis();
        store.set_local(&key(), Number::Float(12.5), None).unwrap();
        rows.reset(&key(), 0.0);

        let read = reader.current(&key(), 0.0, Some(10.0), Some(day(31))).await;

        assert_eq!(read, 0.0);
    }

    /// A read under an older period, from an auth copy read before the reset, does not make the
    /// next read under the latest period drop the spend charged since.
    #[rstest]
    #[tokio::test]
    async fn without_redis_the_latest_period_seen_is_kept() {
        let (reader, store, rows) = over_budget_without_redis();
        reader.current(&key(), 12.5, Some(10.0), Some(day(1))).await;
        rows.reset(&key(), 0.0);
        reader.current(&key(), 0.0, Some(10.0), Some(day(31))).await;
        store.increment_local(&key(), Number::Float(3.0)).unwrap();

        let stale = reader.current(&key(), 0.0, Some(10.0), Some(day(1))).await;
        let latest = reader.current(&key(), 0.0, Some(10.0), Some(day(31))).await;

        assert_eq!((stale, latest), (3.0, 3.0));
    }

    /// A cold counter's copy is seeded once its row read returns, after the read named its period,
    /// so the copy outlives a read that kept the period apart from it. A charge on the copy that the
    /// row does not hold yet is still read once the period's 600 seconds from that read have passed.
    #[rstest]
    #[tokio::test]
    async fn without_redis_a_charge_on_a_copy_seeded_after_its_period_was_kept_is_not_dropped() {
        let (clock, seconds) = clock();
        let store = Arc::new(SpendCounters::with_clock(None, clock));
        let rows = Rows::taking_a_second(&key(), 1.0, seconds.clone());
        let reader = SpendReader::new(store.clone(), rows);
        let seeded = reader.current(&key(), 1.0, Some(10.0), Some(day(1))).await;
        store.increment_local(&key(), Number::Float(3.0)).unwrap();
        seconds.store(600, Ordering::SeqCst);

        let read = reader.current(&key(), 1.0, Some(10.0), Some(day(1))).await;

        assert_eq!((seeded, read), (1.0, 4.0));
    }

    /// Python's invalidation drops this process's copy but not the period kept with it, so a read
    /// under an older period, from an auth copy read before the reset, still keeps a charge made
    /// since from the next read under the latest period.
    #[rstest]
    #[tokio::test]
    async fn without_redis_a_dropped_copy_keeps_the_latest_period_seen() {
        let (reader, store, rows) = over_budget_without_redis();
        rows.reset(&key(), 0.0);
        reader.current(&key(), 0.0, Some(10.0), Some(day(31))).await;
        store.delete_local(&key()).unwrap();
        reader.current(&key(), 12.5, Some(10.0), Some(day(1))).await;
        store.increment_local(&key(), Number::Float(3.0)).unwrap();

        let read = reader.current(&key(), 0.0, Some(10.0), Some(day(31))).await;

        assert_eq!(read, 3.0);
    }

    /// A reader with no Redis on the clock `seconds` moves, starting on day 2, over a key whose row
    /// holds 12.5 against a budget of 10 in the period ending on day 1.
    fn refusing_without_redis() -> (SpendReader, Arc<AtomicU64>, Arc<Rows>) {
        let (reader, seconds, rows, _) = refusing_without_redis_with_store();
        (reader, seconds, rows)
    }

    /// `refusing_without_redis`, with the store it reads.
    fn refusing_without_redis_with_store()
    -> (SpendReader, Arc<AtomicU64>, Arc<Rows>, Arc<SpendCounters>) {
        let (clock, seconds) = clock();
        let rows = Rows::holding(&key(), Some(12.5));
        seconds.store(2 * 86_400, Ordering::SeqCst);
        let store = Arc::new(SpendCounters::with_clock(None, clock));
        rows.roll(&key(), 12.5, day(1));
        (
            SpendReader::new(store.clone(), rows.clone()),
            seconds,
            rows,
            store,
        )
    }

    /// The auth cache keeps the key's row from before Python's budget reset job rolled it over, so
    /// the caller still names the old period. A counter about to refuse reads its row's period from
    /// the database once the last such read is [`FLOOR_TTL`] old, and rolls over to what it finds.
    #[rstest]
    #[case::a_zeroed_row_admits(Some((0.0, day(31))), 0.0)]
    #[case::a_carried_spend_over_the_budget_still_refuses(Some((11.0, day(31))), 11.0)]
    #[case::a_carried_spend_under_the_budget_admits(Some((4.0, day(31))), 4.0)]
    #[case::the_same_period_keeps_the_refusal(None, 12.5)]
    #[tokio::test]
    async fn without_redis_a_refusal_follows_a_period_its_callers_cached_row_has_not_seen(
        #[case] rolled: Option<(f64, IsoDateTime)>,
        #[case] after: f64,
    ) {
        let (reader, seconds, rows) = refusing_without_redis();
        let before = reader.current(&key(), 12.5, Some(10.0), Some(day(1))).await;
        if let Some((carried, next)) = rolled {
            rows.roll(&key(), carried, next);
        }
        seconds.fetch_add(FLOOR_TTL.as_secs() + 1, Ordering::SeqCst);

        let read = reader.current(&key(), 12.5, Some(10.0), Some(day(1))).await;

        assert_eq!((before, read), (12.5, after));
    }

    /// A charge from a call admitted before the reset can land while a refusal rolls the copy over.
    /// It waits on the seed lock the rollover holds, so the copy is seeded from the row's spend and
    /// the rollover answers that spend, never a copy holding the charge alone.
    #[rstest]
    #[tokio::test]
    async fn without_redis_a_charge_landing_during_a_rollover_keeps_the_rows_spend() {
        let (reader, seconds, rows, store) = refusing_without_redis_with_store();
        reader.current(&key(), 12.5, Some(10.0), Some(day(1))).await;
        rows.roll(&key(), 11.0, day(31));
        seconds.fetch_add(FLOOR_TTL.as_secs() + 1, Ordering::SeqCst);
        let charging = store.lock_seeds(&[key()]).await;
        let reader = Arc::new(reader);
        let rolling = tokio::spawn({
            let reader = reader.clone();
            async move { reader.current(&key(), 0.5, Some(10.0), Some(day(1))).await }
        });
        rows.until_period_reads(2).await;
        tokio::task::yield_now().await;
        store.increment_local(&key(), Number::Float(1.0)).unwrap();
        drop(charging);

        let read = rolling.await.unwrap();

        assert_eq!(read, 11.0);
    }

    /// `/key/{key}/reset_spend` lowers the row's spend and leaves its period, and nothing reaches
    /// this process's copy without Redis. Refused reads do not keep the copy alive, so it expires
    /// 600 seconds after it was seeded and the next read seeds it from the row.
    #[rstest]
    #[tokio::test]
    async fn without_redis_refused_reads_do_not_keep_a_copy_past_its_ttl() {
        let (reader, seconds, rows) = refusing_without_redis();
        let before = reader.current(&key(), 12.5, Some(10.0), Some(day(1))).await;
        rows.reset(&key(), 0.0);
        seconds.fetch_add(300, Ordering::SeqCst);
        let refused = reader.current(&key(), 12.5, Some(10.0), Some(day(1))).await;
        seconds.fetch_add(301, Ordering::SeqCst);

        let read = reader.current(&key(), 12.5, Some(10.0), Some(day(1))).await;

        assert_eq!((before, refused, read), (12.5, 12.5, 0.0));
    }

    #[rstest]
    #[tokio::test]
    async fn without_redis_a_refusal_whose_row_read_fails_still_refuses() {
        let (clock, _) = clock();
        let store = Arc::new(SpendCounters::with_clock(None, clock));
        store.set_local(&key(), Number::Float(12.5), None).unwrap();
        let rows = Rows::holding(&key(), None);
        let reader = SpendReader::new(store, rows.clone());

        let read = reader.current(&key(), 12.5, Some(10.0), Some(day(0))).await;

        assert_eq!((read, rows.period_reads()), (12.5, 1));
    }

    #[rstest]
    #[tokio::test]
    async fn a_counter_under_its_budget_never_reads_its_rows_period() {
        let (reader, _, rows) = refusing_without_redis();
        rows.roll(&key(), 1.0, day(31));

        reader.current(&key(), 1.0, Some(10.0), Some(day(1))).await;
        reader.current(&key(), 1.0, Some(10.0), Some(day(1))).await;

        assert_eq!(rows.period_reads(), 0);
    }

    #[rstest]
    #[tokio::test]
    async fn refusals_read_their_rows_period_once_per_floor_window() {
        let (reader, seconds, rows) = refusing_without_redis();
        reader.current(&key(), 12.5, Some(10.0), Some(day(1))).await;
        reader.current(&key(), 12.5, Some(10.0), Some(day(1))).await;
        seconds.fetch_add(FLOOR_TTL.as_secs() - 1, Ordering::SeqCst);
        reader.current(&key(), 12.5, Some(10.0), Some(day(1))).await;
        let within = rows.period_reads();
        seconds.fetch_add(1, Ordering::SeqCst);

        reader.current(&key(), 12.5, Some(10.0), Some(day(1))).await;

        assert_eq!((within, rows.period_reads()), (1, 2));
    }

    /// Python's budget reset job rolls a row over only once its `budget_reset_at` has passed, so a
    /// counter refusing before the end of the period this process keeps for it reads nothing from
    /// the database, whatever its row says. From [`SKEW_MARGIN`] before that end on, as a clock
    /// running behind the job's reads it, it is answered by its row.
    #[rstest]
    #[case::before_the_skew_margin(86_400 - SKEW_MARGIN.as_secs() - 1, (12.5, 0))]
    #[case::within_the_skew_margin(86_400 - SKEW_MARGIN.as_secs(), (0.0, 1))]
    #[case::once_the_period_ends(86_400, (0.0, 1))]
    #[tokio::test]
    async fn a_refusal_reads_its_rows_period_only_once_its_kept_period_has_ended(
        #[case] refused_at: u64,
        #[case] expected: (f64, usize),
    ) {
        let (reader, seconds, rows) = refusing_without_redis();
        seconds.store(86_400 - 60, Ordering::SeqCst);
        reader.current(&key(), 12.5, Some(10.0), Some(day(1))).await;
        rows.roll(&key(), 0.0, day(31));
        seconds.store(refused_at, Ordering::SeqCst);

        let read = reader.current(&key(), 12.5, Some(10.0), Some(day(1))).await;

        assert_eq!((read, rows.period_reads()), expected);
    }

    /// The `budget_reset_at` `seconds` after 1970-01-01.
    fn at(seconds: i64) -> IsoDateTime {
        IsoDateTime::utc(seconds * 1_000_000)
    }

    /// `/key/update` moves a key's `budget_reset_at` to a later or earlier time and leaves its
    /// spend, so a time named well before the kept one is reached keeps this process's copy with a
    /// charge the row does not hold yet. One named within [`SKEW_MARGIN`] of it is taken for a
    /// reset, which drops that charge until the spend log writes it to the row.
    #[rstest]
    #[case::moved_later(3_000, at(86_400), 7.0)]
    #[case::moved_earlier(3_000, at(3_300), 7.0)]
    #[case::moved_within_the_skew_margin(3_600 - SKEW_MARGIN.as_secs(), at(86_400), 4.0)]
    #[tokio::test]
    async fn without_redis_an_edit_of_the_reset_time_keeps_an_unflushed_charge(
        #[case] edited_at: u64,
        #[case] edited_to: IsoDateTime,
        #[case] expected: f64,
    ) {
        let (clock, seconds) = clock();
        seconds.store(3_000, Ordering::SeqCst);
        let store = Arc::new(SpendCounters::with_clock(None, clock));
        let reader = SpendReader::new(store.clone(), Rows::holding(&key(), Some(4.0)));
        reader
            .current(&key(), 4.0, Some(10.0), Some(at(3_600)))
            .await;
        store.increment_local(&key(), Number::Float(3.0)).unwrap();
        seconds.store(edited_at, Ordering::SeqCst);

        let read = reader
            .current(&key(), 4.0, Some(10.0), Some(edited_to))
            .await;

        assert_eq!(read, expected);
    }

    /// The first read after a reset can seed a cold key while its caller's cached row still names
    /// the period before it. The copy keeps the period the seed's own row read found, so charges
    /// made in the new period are not dropped as old ones when a refusal rereads the row.
    #[rstest]
    #[tokio::test]
    async fn without_redis_a_cold_seed_after_a_reset_keeps_the_rows_period_over_the_callers() {
        let (clock, seconds) = clock();
        seconds.store(310, Ordering::SeqCst);
        let store = Arc::new(SpendCounters::with_clock(None, clock));
        let rows = Rows::holding(&key(), None);
        rows.roll(&key(), 0.0, at(600));
        let reader = SpendReader::new(store.clone(), rows);
        let seeded = reader
            .current(&key(), 12.5, Some(10.0), Some(at(300)))
            .await;
        store.increment_local(&key(), Number::Float(11.0)).unwrap();

        let read = reader
            .current(&key(), 12.5, Some(10.0), Some(at(300)))
            .await;

        assert_eq!((seeded, read), (0.0, 11.0));
    }

    /// A key refused under a long period whose `budget_duration` is shortened, so `/key/update`
    /// moves its `budget_reset_at` earlier, is rolled over when the reset job resets it at that
    /// earlier time, instead of staying refused under the period it had before the edit.
    #[rstest]
    #[tokio::test]
    async fn without_redis_a_reset_at_an_edited_earlier_time_rolls_the_copy_over() {
        let (clock, seconds) = clock();
        let store = Arc::new(SpendCounters::with_clock(None, clock));
        let rows = Rows::holding(&key(), Some(12.5));
        let reader = SpendReader::new(store, rows.clone());
        reader
            .current(&key(), 12.5, Some(10.0), Some(at(3_000)))
            .await;
        let edited = reader
            .current(&key(), 12.5, Some(10.0), Some(at(300)))
            .await;
        rows.roll(&key(), 0.0, at(600));
        seconds.store(310, Ordering::SeqCst);

        let read = reader.current(&key(), 0.0, Some(10.0), Some(at(600))).await;

        assert_eq!((edited, read), (12.5, 0.0));
    }

    /// A charge landing while a read whose caller's row names a reset drops the copy waits on the
    /// seed lock the drop holds, so the copy is seeded from the row's spend and the read answers it,
    /// never a copy holding the charge alone.
    #[rstest]
    #[tokio::test]
    async fn without_redis_a_charge_landing_during_a_reset_the_callers_row_names_keeps_the_rows_spend()
     {
        let (reader, _, rows, store) = refusing_without_redis_with_store();
        reader.current(&key(), 12.5, Some(10.0), Some(day(1))).await;
        rows.roll(&key(), 11.0, day(31));
        let charging = store.lock_seeds(&[key()]).await;
        let reader = Arc::new(reader);
        let reading = tokio::spawn({
            let reader = reader.clone();
            async move { reader.current(&key(), 0.5, Some(10.0), Some(day(31))).await }
        });
        tokio::task::yield_now().await;
        store.increment_local(&key(), Number::Float(1.0)).unwrap();
        drop(charging);

        let read = reading.await.unwrap();

        assert_eq!(read, 11.0);
    }

    fn numbered_key(number: usize) -> SpendCounter {
        SpendCounter::Key {
            token: format!("key-{number}"),
            window: None,
        }
    }

    /// Starts a refusal for each of `count` counters, each held in its period read.
    fn refusing_in_their_period_reads(reader: &Arc<SpendReader>, count: usize) {
        (0..count).for_each(|number| {
            let reader = reader.clone();
            tokio::spawn(async move {
                reader
                    .current(&numbered_key(number), 12.5, Some(10.0), Some(day(0)))
                    .await
            });
        });
    }

    /// Refusals of different counters read their rows' periods at most [`PERIOD_READS_AT_ONCE`] at
    /// a time in this process. One that finds every read taken does not wait for the database and
    /// keeps its refusal.
    #[rstest]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_refusal_beyond_the_period_reads_at_once_refuses_without_reading() {
        let (clock, _) = clock();
        let store = Arc::new(SpendCounters::with_clock(None, clock));
        let counters: Vec<SpendCounter> = (0..=PERIOD_READS_AT_ONCE).map(numbered_key).collect();
        let rows = Rows::exhausted_stalling(&counters, Arc::new(Semaphore::new(0)));
        let reader = Arc::new(SpendReader::new(store, rows.clone()));
        refusing_in_their_period_reads(&reader, PERIOD_READS_AT_ONCE);
        rows.until_period_reads(PERIOD_READS_AT_ONCE).await;

        let read = tokio::time::timeout(
            Duration::from_secs(5),
            reader.current(
                &numbered_key(PERIOD_READS_AT_ONCE),
                12.5,
                Some(10.0),
                Some(day(0)),
            ),
        )
        .await
        .ok();

        assert_eq!(
            (read, rows.period_reads()),
            (Some(12.5), PERIOD_READS_AT_ONCE)
        );
    }

    fn other_key() -> SpendCounter {
        SpendCounter::Key {
            token: "other".to_owned(),
            window: None,
        }
    }

    /// Fills `entries` of the store's 200 memory entries with other counters' copies.
    fn fill_memory(store: &SpendCounters, entries: usize) {
        (0..entries).for_each(|token| {
            let filler = SpendCounter::Key {
                token: format!("filler-{token}"),
                window: None,
            };
            store.set_local(&filler, Number::Float(1.0), None).unwrap();
        });
    }

    /// Spend copies written into a full memory evict its entries soonest to expire, and none of them
    /// may let a refusing counter read its row twice within one window.
    #[rstest]
    #[tokio::test]
    async fn refusals_alternating_over_a_full_memory_read_each_rows_period_once_per_window() {
        let (clock, _) = clock();
        let store = Arc::new(SpendCounters::with_clock(None, clock));
        fill_memory(&store, 200);
        let rows = Rows::holding(&key(), Some(12.5));
        rows.roll(&key(), 12.5, day(0));
        rows.roll(&other_key(), 12.5, day(0));
        let reader = SpendReader::new(store, rows.clone());

        reader.current(&key(), 12.5, Some(10.0), Some(day(0))).await;
        reader
            .current(&other_key(), 12.5, Some(10.0), Some(day(0)))
            .await;
        reader.current(&key(), 12.5, Some(10.0), Some(day(0))).await;
        reader
            .current(&other_key(), 12.5, Some(10.0), Some(day(0)))
            .await;

        assert_eq!(rows.period_reads(), 2);
    }

    /// With Redis the reset job deletes the shared counter itself, so a later period leaves what
    /// Redis holds to it and drops only this process's copy, which answers once Redis cannot.
    #[rstest]
    #[tokio::test]
    async fn with_redis_a_later_period_leaves_the_shared_counter(#[future] server: RedisServer) {
        let server = server.await;
        let store = store(&server);
        held(&store, &key(), 12.5).await;
        let reader = SpendReader::new(store, Rows::holding(&key(), Some(0.0)));
        reader.current(&key(), 12.5, Some(10.0), Some(day(1))).await;

        let read = reader.current(&key(), 0.0, Some(10.0), Some(day(31))).await;

        assert_eq!((read, in_redis(&server, &key()).await), (12.5, Some(12.5)));
    }

    /// The reset job deletes the shared counter, and another pod's charge recreates it holding only
    /// that charge, while a refusal here reads the rolled row. The rollover answers no less than the
    /// spend the row carried into its new period, even when the caller's cached spend is lower.
    #[rstest]
    #[tokio::test]
    async fn with_redis_a_rollover_answers_no_less_than_the_rows_carried_spend(
        #[future] server: RedisServer,
    ) {
        let server = server.await;
        let rows = Arc::new(Rows {
            charged_elsewhere: Some((store(&server), 1.0)),
            ..Rows::default()
        });
        rows.roll(&key(), 11.0, day(31));
        let store = store(&server);
        held(&store, &key(), 12.5).await;
        let reader = SpendReader::new(store, rows);

        let read = reader.current(&key(), 0.5, Some(10.0), Some(day(1))).await;

        assert_eq!(read, 11.0);
    }

    /// With Redis, memory answers only when Redis cannot, so a read naming the budget period of a
    /// counter this process holds no copy of writes nothing there. Such reads leave another
    /// counter's floor in a full memory, and that counter does not read its row again within its
    /// window.
    #[rstest]
    #[tokio::test]
    async fn with_redis_reads_naming_a_period_leave_a_full_memorys_floors(
        #[future] server: RedisServer,
    ) {
        let server = server.await;
        let other_pod = store(&server);
        held(&other_pod, &team(), 2.0).await;
        held(&other_pod, &key(), 1.0).await;
        let store = store(&server);
        fill_memory(&store, 199);
        let rows = Rows::holding(&team(), Some(1.5));
        let reader = SpendReader::new(store, rows.clone());
        reader.current(&team(), 3.0, Some(10.0), None).await;
        reader.current(&key(), 0.0, Some(10.0), Some(day(1))).await;

        let read = reader.current(&team(), 3.0, Some(10.0), None).await;

        assert_eq!((read, rows.reads()), (2.0, 1));
    }

    /// A cold counter seeded with Redis keeps the budget period its caller's row named beside the
    /// copy, so a charge mirrored into that copy and not yet in the row is still answered once
    /// Redis cannot answer the next read, as on main.
    #[rstest]
    #[tokio::test]
    async fn with_redis_down_a_charge_on_a_copy_seeded_under_a_period_is_kept(
        #[future] server: RedisServer,
    ) {
        let server = server.await;
        let store = store(&server);
        let reader = SpendReader::new(store.clone(), Rows::holding(&key(), Some(4.0)));
        reader.current(&key(), 4.0, Some(10.0), Some(day(1))).await;
        store.increment(&key(), Number::Float(3.0)).await.unwrap();
        server.stop().await.unwrap();

        let read = reader.current(&key(), 4.0, Some(10.0), Some(day(1))).await;

        assert_eq!(read, 7.0);
    }

    #[rstest]
    #[tokio::test]
    async fn with_redis_unreachable_a_copy_from_an_earlier_period_is_not_answered(
        #[future] server: RedisServer,
    ) {
        let server = server.await;
        let rows = Rows::holding(&key(), Some(12.5));
        let reader = SpendReader::new(store(&server), rows.clone());
        let before = reader.current(&key(), 12.5, Some(10.0), Some(day(1))).await;
        server.stop().await.unwrap();
        rows.reset(&key(), 0.0);

        let read = reader.current(&key(), 0.0, Some(10.0), Some(day(31))).await;

        assert_eq!((before, read), (12.5, 0.0));
    }
}
