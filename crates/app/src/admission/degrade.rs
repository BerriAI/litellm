//! Degraded rate limiting while Redis is unavailable (design §8.2, plan D34).
//!
//! A scope configured `fail_open` keeps being limited by counters in this process: each instance
//! allows `ceil(limit / live instances)` through the domain rules (`rotate`/`check`, the daily
//! and priority-share checks), an approximation of the shared limit. Concurrency permits never
//! degrade: they stay fail-closed and only gate admission, so this limiter never grants one and
//! rejects every scope that asks for one (`LimitKind::Concurrency`; the caller answers 503
//! `concurrency_unavailable`). The limiter itself never logs: the admission service raises the
//! `ratelimit_degraded` alert when it falls back to it, paced by [`DegradedAlarm`].

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use jiff::civil::Date;
use jiff::tz::TimeZone;
use litellm_domain::admission::priority::{class_limit, saturation};
use litellm_domain::limits::LimitScope;
use litellm_domain::ratelimit::{self, SlidingCounts, WindowSpec, WindowState};
use litellm_ports::limits::{
    AdmitOutcome, AdmitRequest, GrantedClass, LimitKind, Rejection, ScopeGrant, ScopeRequest,
    window_usage,
};
use tokio::sync::watch;

const MINUTE: WindowSpec = WindowSpec::MINUTE;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Counter {
    Rpm,
    Tpm,
    ClassRpm(String),
    ClassTpm(String),
}

type CounterKey = (LimitScope, Counter);

/// The instant one admission is judged at.
#[derive(Debug, Clone, Copy)]
struct Now {
    ms: u64,
    window: u64,
    today: Date,
    elapsed_in_day: u64,
}

impl Now {
    fn current() -> Now {
        let at = jiff::Timestamp::now();
        let ms = u64::try_from(at.as_millisecond()).unwrap_or(0);
        Now {
            ms,
            window: ms / MINUTE.length_ms,
            today: at.to_zoned(TimeZone::UTC).date(),
            elapsed_in_day: ms % WindowSpec::DAY.length_ms,
        }
    }
}

/// What admitting one scope writes.
struct Plan {
    grant: ScopeGrant,
    windows: Vec<(CounterKey, WindowState)>,
    used_today: u64,
}

#[derive(Debug, Default)]
struct Counters {
    windows: HashMap<CounterKey, WindowState>,
    days: HashMap<LimitScope, (Date, u64)>,
    /// The minute window of the last sweep of counters `rotate` has forgotten.
    swept: u64,
}

fn counted(state: WindowState, cost: u64) -> WindowState {
    WindowState {
        current: state.current.saturating_add(cost),
        ..state
    }
}

fn counted_now(counts: SlidingCounts, cost: u64) -> SlidingCounts {
    SlidingCounts {
        current: counts.current.saturating_add(cost),
        ..counts
    }
}

fn rejected(kind: LimitKind, check: ratelimit::LimitCheck) -> Result<(), Rejection> {
    Rejection::from_check(kind, check).map_or(Ok(()), Err)
}

impl Counters {
    fn sweep(&mut self, now: Now) {
        if self.swept == now.window {
            return;
        }
        self.swept = now.window;
        self.windows
            .retain(|_, state| state.window_index.saturating_add(1) >= now.window);
        self.days.retain(|_, (day, _)| *day == now.today);
    }

    fn window(
        &self,
        scope: &LimitScope,
        counter: Counter,
        now: Now,
    ) -> (CounterKey, WindowState, SlidingCounts) {
        let key = (scope.clone(), counter);
        let stored = self.windows.get(&key).copied().unwrap_or(WindowState {
            window_index: now.window,
            current: 0,
            previous: 0,
        });
        let (state, counts) = ratelimit::rotate(MINUTE, stored, now.ms);
        (key, state, counts)
    }

    /// Judges one scope against its per-instance share of every limit.
    fn judge(
        &self,
        s: &ScopeRequest,
        now: Now,
        instances: u64,
        upstream_pressure: bool,
    ) -> Result<Plan, Rejection> {
        let share = |limit: u64| limit.div_ceil(instances);
        let limits = &s.limits;
        if let (true, Some(max)) = (s.take_permit, limits.max_concurrency) {
            return Err(Rejection {
                kind: LimitKind::Concurrency,
                retry_after: None,
                limit_is_zero: max == 0,
            });
        }
        let (rpm_key, rpm_state, rpm) = self.window(&s.scope, Counter::Rpm, now);
        let (tpm_key, tpm_state, tpm) = self.window(&s.scope, Counter::Tpm, now);
        if limits.enforce.applies(upstream_pressure) {
            if let Some(limit) = limits.rpm {
                let check = ratelimit::check(share(limit), s.rpm_cost, MINUTE, rpm);
                rejected(LimitKind::Requests, check)?;
            }
            if let Some(limit) = limits.tpm {
                let check = ratelimit::check(share(limit), s.tpm_cost, MINUTE, tpm);
                rejected(LimitKind::Tokens, check)?;
            }
        }
        let used_today = self
            .days
            .get(&s.scope)
            .filter(|(day, _)| *day == now.today)
            .map_or(0, |(_, used)| *used);
        if let Some(limit) = limits.tpd {
            let check =
                ratelimit::check_daily(share(limit), s.tpm_cost, used_today, now.elapsed_in_day);
            rejected(LimitKind::DailyTokens, check)?;
        }
        let mut windows = vec![
            (rpm_key, counted(rpm_state, s.rpm_cost)),
            (tpm_key, counted(tpm_state, s.tpm_cost)),
        ];
        let mut granted_class = None;
        if let Some(priority) = &s.priority {
            let dimensions = [
                (
                    Counter::ClassRpm(priority.class.clone()),
                    priority.capacity_rpm,
                    s.rpm_cost,
                    rpm,
                ),
                (
                    Counter::ClassTpm(priority.class.clone()),
                    priority.capacity_tpm,
                    s.tpm_cost,
                    tpm,
                ),
            ];
            let [class_rpm, class_tpm] = dimensions.map(|(counter, capacity, cost, group)| {
                let (key, state, class) = self.window(&s.scope, counter, now);
                if let Some(capacity) = capacity.map(share) {
                    let saturated = ratelimit::estimate_scaled(MINUTE, group).is_none_or(|used| {
                        saturation(used, capacity, MINUTE) >= priority.saturation_threshold
                    });
                    if saturated {
                        let limit = class_limit(capacity, priority.share);
                        rejected(
                            LimitKind::PriorityShare,
                            ratelimit::check(limit, cost, MINUTE, class),
                        )?;
                    }
                }
                Ok((key, counted(state, cost)))
            });
            let (class_rpm, class_tpm) = (class_rpm?, class_tpm?);
            granted_class = Some(GrantedClass {
                class: priority.class.clone(),
                rpm_window: class_rpm.1.window_index,
                tpm_window: class_tpm.1.window_index,
            });
            windows.extend([class_rpm, class_tpm]);
        }
        let grant = ScopeGrant {
            scope: s.scope.clone(),
            window_index: tpm_state.window_index,
            rpm_window: rpm_state.window_index,
            day: now.today,
            rpm_cost: s.rpm_cost,
            reserved_tokens: s.tpm_cost,
            permit: false,
            priority: granted_class,
            usage: window_usage(
                s.scope.clone(),
                limits.rpm.map(share),
                counted_now(rpm, s.rpm_cost),
                limits.tpm.map(share),
                counted_now(tpm, s.tpm_cost),
            ),
        };
        Ok(Plan {
            grant,
            windows,
            used_today: used_today.saturating_add(s.tpm_cost),
        })
    }

    fn apply(&mut self, plan: &Plan) {
        for (key, state) in &plan.windows {
            self.windows.insert(key.clone(), *state);
        }
        self.days
            .insert(plan.grant.scope.clone(), (plan.grant.day, plan.used_today));
    }

    fn uncount(&mut self, scope: &LimitScope, counter: Counter, window: u64, amount: u64) {
        if let Some(state) = self.windows.get_mut(&(scope.clone(), counter)) {
            *state = ratelimit::uncount(*state, window, amount);
        }
    }

    fn compensate(&mut self, grant: &ScopeGrant) {
        let scope = &grant.scope;
        self.uncount(scope, Counter::Rpm, grant.rpm_window, grant.rpm_cost);
        self.uncount(
            scope,
            Counter::Tpm,
            grant.window_index,
            grant.reserved_tokens,
        );
        if let Some(class) = &grant.priority {
            let (rpm, tpm) = (class.rpm_window, class.tpm_window);
            self.uncount(
                scope,
                Counter::ClassRpm(class.class.clone()),
                rpm,
                grant.rpm_cost,
            );
            self.uncount(
                scope,
                Counter::ClassTpm(class.class.clone()),
                tpm,
                grant.reserved_tokens,
            );
        }
        if let Some((day, used)) = self.days.get_mut(scope)
            && *day == grant.day
        {
            *used = used.saturating_sub(grant.reserved_tokens);
        }
    }
}

/// In-process per-instance counters used in place of Redis for `fail_open` scopes (D34).
#[derive(Debug)]
pub struct LocalLimiter {
    live_instances: watch::Receiver<u32>,
    counters: Mutex<Counters>,
}

impl LocalLimiter {
    /// `live_instances` is the number of live instances (refreshed by the caller); 0 counts as 1.
    pub fn new(live_instances: watch::Receiver<u32>) -> LocalLimiter {
        LocalLimiter {
            live_instances,
            counters: Mutex::new(Counters::default()),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Counters> {
        self.counters.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Admits every scope of `r` or none; a rejection has written nothing (`compensated`). A scope that
    /// asks for a concurrency permit is rejected (`Concurrency`): permits are always fail-closed.
    pub fn admit(&self, r: &AdmitRequest) -> AdmitOutcome {
        let now = Now::current();
        let instances = u64::from((*self.live_instances.borrow()).max(1));
        let mut counters = self.lock();
        counters.sweep(now);
        let mut plans = Vec::with_capacity(r.scopes.len());
        for s in &r.scopes {
            match counters.judge(s, now, instances, r.upstream_pressure) {
                Ok(plan) => plans.push(plan),
                Err(rejection) => return rejection.into_outcome(s.scope.clone(), true),
            }
        }
        if !r.precheck_only {
            for plan in &plans {
                counters.apply(plan);
            }
        }
        AdmitOutcome::Admitted(plans.into_iter().map(|plan| plan.grant).collect())
    }

    /// Rolls back grants this limiter admitted (appendix A.3.3.1 D-C2): their costs leave the
    /// windows and the day they were counted in.
    pub fn compensate(&self, grants: &[ScopeGrant]) {
        let mut counters = self.lock();
        for grant in grants {
            counters.compensate(grant);
        }
    }
}

/// The shortest time between two `ratelimit_degraded` alerts of one admission service (D34); the
/// outbox further keeps one `ops` event per instance and UTC hour.
const DEGRADED_ALERT_EVERY_MS: u64 = 60_000;

/// Paces the `ratelimit_degraded` alert: the first degraded admission raises it, then at most one
/// per [`DEGRADED_ALERT_EVERY_MS`].
#[derive(Debug, Default)]
pub(crate) struct DegradedAlarm {
    next_ms: AtomicU64,
}

impl DegradedAlarm {
    /// Whether an alert is due at `now_ms` (business-clock milliseconds); claims it when it is.
    pub(crate) fn due(&self, now_ms: u64) -> bool {
        let next = self.next_ms.load(Ordering::Acquire);
        now_ms >= next
            && self
                .next_ms
                .compare_exchange(
                    next,
                    now_ms.saturating_add(DEGRADED_ALERT_EVERY_MS),
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_ok()
    }
}
