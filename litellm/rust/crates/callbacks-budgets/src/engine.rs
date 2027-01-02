use std::{
    collections::HashMap,
    sync::atomic::{AtomicUsize, Ordering},
};

use litellm_callbacks::{BudgetReservation, ReservationEntry};
use litellm_python_compat::repr::float_repr;
use litellm_redis_store::{
    Number,
    spend_counters::{NotASpendCounter, SpendCounter, SpendCounters},
};
use serde::{Deserialize, Serialize};

use crate::{
    plan::{Counter, Plan, entity_type_value},
    window::{self, Moment, ReservationError},
};

#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BudgetCounterSpend {
    pub counter_key: Option<String>,
    pub spend: Option<f64>,
}

const EPSILON: f64 = 1e-12;

static ENTRY_IDS: AtomicUsize = AtomicUsize::new(0);

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Entry {
    pub counter_key: String,
    pub entity_type: String,
    pub entity_id: String,
    pub reserved_cost: f64,
    pub applied_adjustment: f64,
    /// The id the counter's store records this hold under, so it expires with its owner.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hold_id: Option<String>,
    #[serde(skip)]
    id: usize,
    #[serde(skip)]
    counter: SpendCounter,
}

impl Entry {
    pub fn counter(&self) -> &SpendCounter {
        &self.counter
    }

    fn new(counter: &Counter, reserved_cost: f64, hold_id: Option<String>) -> Self {
        Self {
            counter_key: counter.planned.counter_key.clone(),
            entity_type: counter.planned.entity_type.clone(),
            entity_id: counter.planned.entity_id.clone(),
            reserved_cost,
            applied_adjustment: 0.0,
            hold_id,
            id: ENTRY_IDS.fetch_add(1, Ordering::Relaxed),
            counter: counter.counter.clone(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Reservation {
    pub reserved_cost: f64,
    pub entries: Vec<Entry>,
    pub input_cost: f64,
    pub input_tokens: Option<i64>,
}

/// Public denial fields and the exact counter observation that caused admission to refuse.
#[derive(Clone, Debug, PartialEq)]
pub struct Exceeded {
    pub counter_key: String,
    pub observed_spend: f64,
    pub estimate_only: bool,
    pub current_cost: f64,
    pub max_budget: f64,
    pub message: String,
    pub entity_type: Option<&'static str>,
    pub entity_id: String,
}

#[derive(Debug)]
pub enum EngineError {
    Exceeded(Exceeded),
    Unavailable,
    Inconsistent(String),
    Store(litellm_redis_store::Error),
    Plan(NotASpendCounter),
    Reservation(ReservationError),
}

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Exceeded(exceeded) => f.write_str(&exceeded.message),
            Self::Unavailable => f.write_str(UNAVAILABLE),
            Self::Inconsistent(message) => f.write_str(message),
            Self::Store(error) => write!(f, "{error}"),
            Self::Plan(error) => write!(f, "{error}"),
            Self::Reservation(error) => write!(f, "{error}"),
        }
    }
}

impl From<ReservationError> for EngineError {
    fn from(error: ReservationError) -> Self {
        Self::Reservation(error)
    }
}

impl From<litellm_redis_store::Error> for EngineError {
    fn from(error: litellm_redis_store::Error) -> Self {
        Self::Store(error)
    }
}

pub const UNAVAILABLE: &str = "Budget enforcement unavailable: the budget reservation could not be written to the spend counter backend, and fail_closed_budget_enforcement is enabled, so the request was rejected to avoid exceeding the configured budget. Retry shortly.";

fn budget_exceeded_error(
    counter: &Counter,
    observed_spend: f64,
    current_cost: f64,
    estimated_cost: Option<f64>,
) -> EngineError {
    let planned = &counter.planned;
    let estimate = estimated_cost
        .map(|cost| format!("Estimated request cost: {}, ", float_repr(cost)))
        .unwrap_or_default();
    EngineError::Exceeded(Exceeded {
        counter_key: counter.key().to_owned(),
        observed_spend,
        estimate_only: estimated_cost.is_some(),
        current_cost,
        max_budget: planned.max_budget,
        message: format!(
            "Budget has been exceeded! {}={} Current cost: {}, {}Max budget: {}",
            planned.entity_type,
            planned.entity_id,
            float_repr(current_cost),
            estimate,
            float_repr(planned.max_budget),
        ),
        entity_type: entity_type_value(&planned.entity_type),
        entity_id: planned
            .spend_log_entity_id
            .clone()
            .unwrap_or_else(|| planned.entity_id.clone()),
    })
}

fn observed_spend(observed: &[BudgetCounterSpend], counter: &Counter) -> f64 {
    observed
        .iter()
        .find(|spend| spend.counter_key.as_deref() == Some(counter.key()))
        .and_then(|spend| spend.spend)
        .unwrap_or(counter.planned.fallback_spend)
}

fn applies_to(value: Option<f64>, adjustment: f64) -> bool {
    match value {
        None => false,
        Some(value) => !(adjustment < 0.0 && value + adjustment < -EPSILON),
    }
}

async fn can_apply(
    store: &SpendCounters,
    counter: &SpendCounter,
    adjustment: f64,
) -> Result<bool, EngineError> {
    Ok(applies_to(
        store.read(counter).await?.value().map(Number::as_f64),
        adjustment,
    ))
}

async fn increment_or_invalidate(
    store: &SpendCounters,
    applicable: Vec<(SpendCounter, Number)>,
) -> Result<(), EngineError> {
    if applicable.is_empty() {
        return Ok(());
    }
    if let Err(error) = store.increment_many(&applicable).await {
        let counters: Vec<SpendCounter> = applicable.into_iter().map(|(c, _)| c).collect();
        store.invalidate(&counters).await;
        return Err(error.into());
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Inconsistent {
    Drop,
    Refuse,
}

struct Adjustment {
    index: usize,
    counter: SpendCounter,
    counter_key: String,
    target: f64,
    adjustment: f64,
}

async fn apply(
    store: &SpendCounters,
    adjustments: &[Adjustment],
    inconsistent: Inconsistent,
) -> Result<Vec<bool>, EngineError> {
    let mut consistent = Vec::with_capacity(adjustments.len());
    for adjustment in adjustments {
        consistent.push(can_apply(store, &adjustment.counter, adjustment.adjustment).await?);
    }
    if inconsistent == Inconsistent::Refuse
        && let Some((adjustment, _)) = adjustments
            .iter()
            .zip(&consistent)
            .find(|(_, consistent)| !**consistent)
    {
        return Err(EngineError::Inconsistent(format!(
            "Cannot resize budget reservation against inconsistent counter {}",
            adjustment.counter_key
        )));
    }
    let applicable: Vec<(SpendCounter, Number)> = adjustments
        .iter()
        .zip(&consistent)
        .filter(|(_, consistent)| **consistent)
        .map(|(adjustment, _)| {
            (
                adjustment.counter.clone(),
                Number::Float(adjustment.adjustment),
            )
        })
        .collect();
    increment_or_invalidate(store, applicable).await?;
    if inconsistent == Inconsistent::Drop {
        for (adjustment, _) in adjustments
            .iter()
            .zip(&consistent)
            .filter(|(_, consistent)| !**consistent)
        {
            store
                .invalidate(std::slice::from_ref(&adjustment.counter))
                .await;
        }
    }
    Ok(consistent)
}

pub(crate) async fn apply_actual(
    store: &SpendCounters,
    entries: &mut [Entry],
    actual: f64,
    inconsistent: Inconsistent,
) -> Result<(), EngineError> {
    let adjustments: Vec<Adjustment> = entries
        .iter()
        .enumerate()
        .filter_map(|(index, entry)| {
            let target = actual - entry.reserved_cost;
            let adjustment = target - entry.applied_adjustment;
            (adjustment != 0.0).then(|| Adjustment {
                index,
                counter: entry.counter.clone(),
                counter_key: entry.counter_key.clone(),
                target,
                adjustment,
            })
        })
        .collect();
    apply(store, &adjustments, inconsistent).await?;
    for adjustment in adjustments {
        entries[adjustment.index].applied_adjustment = adjustment.target;
    }
    Ok(())
}

/// Forgets a hold its own admission gives back, which is never old enough to have expired.
async fn end_hold(store: &SpendCounters, entry: &Entry) {
    if let Some(id) = &entry.hold_id
        && let Err(error) = store
            .claim_holds(id, std::slice::from_ref(&entry.counter))
            .await
    {
        tracing::debug!(%error, "dropping the record of a budget hold failed");
    }
}

pub(crate) async fn release_best_effort(store: &SpendCounters, entries: &mut [Entry]) {
    for entry in entries {
        end_hold(store, entry).await;
        if apply_actual(store, std::slice::from_mut(entry), 0.0, Inconsistent::Drop)
            .await
            .is_err()
        {
            tracing::error!(
                counter = entry.counter_key,
                "Failed to release partial budget reservation during exception cleanup"
            );
            store.invalidate(std::slice::from_ref(&entry.counter)).await;
        }
    }
}

struct Admission<'a> {
    store: &'a SpendCounters,
    observed: &'a [BudgetCounterSpend],
    plan: &'a Plan,
    applied: Vec<Entry>,
    cost: f64,
}

impl Admission<'_> {
    async fn charge(&mut self, counters: &[Counter]) -> Result<(), EngineError> {
        let fits = counters.iter().all(|counter| {
            observed_spend(self.observed, counter) + self.cost <= counter.planned.max_budget
        });
        let groups: Vec<&[Counter]> = if fits {
            vec![counters]
        } else {
            counters.chunks(1).collect()
        };
        for group in groups {
            self.charge_group(group).await?;
        }
        Ok(())
    }

    fn hold_id(&self) -> Option<String> {
        self.plan
            .reservation_id
            .clone()
            .filter(|_| self.store.has_redis())
    }

    async fn charge_group(&mut self, group: &[Counter]) -> Result<(), EngineError> {
        let charged = self.cost;
        let entries: Vec<Entry> = group
            .iter()
            .map(|c| Entry::new(c, charged, self.hold_id()))
            .collect();
        let ids: Vec<usize> = entries.iter().map(|entry| entry.id).collect();
        self.applied.extend(entries);
        let increments: Vec<(SpendCounter, Number)> = group
            .iter()
            .map(|counter| (counter.counter.clone(), Number::Float(charged)))
            .collect();
        let held = match &self.plan.reservation_id {
            Some(id) => self.store.hold_many(id, &increments).await,
            None => self.store.increment_many(&increments).await,
        };
        let totals = match held {
            Ok(totals) => totals,
            Err(error) => {
                tracing::warn!(%error, "Skipping budget reservation because spend counter reservation failed");
                let counters: Vec<SpendCounter> = increments.into_iter().map(|(c, _)| c).collect();
                self.store.invalidate(&counters).await;
                self.applied.retain(|entry| !ids.contains(&entry.id));
                if self.plan.fail_closed {
                    return Err(EngineError::Unavailable);
                }
                return Ok(());
            }
        };
        for ((counter, id), total) in group.iter().zip(ids).zip(totals) {
            if !self.applied.iter().any(|entry| entry.id == id) {
                continue;
            }
            let current = total.as_f64() - (charged - self.cost);
            if current > counter.planned.max_budget {
                self.over_budget(counter, id, current).await?;
            }
        }
        Ok(())
    }

    async fn over_budget(
        &mut self,
        counter: &Counter,
        id: usize,
        current: f64,
    ) -> Result<(), EngineError> {
        if self.plan.throttle_counter.as_deref() == Some(counter.key()) {
            if let Some(position) = self.applied.iter().position(|entry| entry.id == id) {
                let mut entry = self.applied.remove(position);
                release_best_effort(self.store, std::slice::from_mut(&mut entry)).await;
            }
            return Ok(());
        }
        let observed_spend = current - self.cost;
        let remaining = counter.planned.max_budget - observed_spend;
        if remaining <= EPSILON {
            return Err(budget_exceeded_error(
                counter,
                observed_spend,
                current,
                None,
            ));
        }
        if self.plan.fail_closed && current - counter.planned.max_budget > EPSILON {
            return Err(budget_exceeded_error(
                counter,
                observed_spend,
                observed_spend,
                Some(self.cost),
            ));
        }
        apply_actual(
            self.store,
            &mut self.applied,
            remaining,
            Inconsistent::Refuse,
        )
        .await?;
        if let Some(id) = self.hold_id() {
            let counters: Vec<SpendCounter> = self
                .applied
                .iter()
                .map(|entry| entry.counter.clone())
                .collect();
            self.store.resize_holds(&id, &counters, remaining).await?;
        }
        for entry in &mut self.applied {
            entry.reserved_cost = remaining;
            entry.applied_adjustment = 0.0;
        }
        self.cost = remaining;
        Ok(())
    }
}

pub async fn reserve(
    store: &SpendCounters,
    plan: &Plan,
    observed: &[BudgetCounterSpend],
) -> Result<Option<Reservation>, EngineError> {
    let counters = plan.counters().map_err(EngineError::Plan)?;
    let mut admission = Admission {
        store,
        observed,
        plan,
        applied: Vec::new(),
        cost: plan.reservation_cost,
    };
    if let Err(error) = admission.charge(&counters).await {
        release_best_effort(store, &mut admission.applied).await;
        return Err(error);
    }
    if admission.applied.is_empty() {
        return Ok(None);
    }
    Ok(Some(Reservation {
        reserved_cost: admission.cost,
        input_cost: plan.input_cost.min(admission.cost),
        input_tokens: plan.input_tokens,
        entries: admission.applied,
    }))
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Reseed {
    pub counter_key: String,
    pub actual_cost: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PendingIncrement {
    pub counter_key: String,
    pub increment: f64,
}

/// `adjustments` holds what each entry's counter has been adjusted by since the entry was reserved,
/// `None` where that is unchanged. For a `pending` entry that is only what its expired hold already
/// lost, so settling the entry again still gives it back.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Settlement {
    pub adjustments: Vec<Option<f64>>,
    pub reseed: Vec<Reseed>,
    pub pending: Vec<PendingIncrement>,
}

pub struct Settle<'a> {
    pub reservation: &'a BudgetReservation,
    pub window_resets: &'a [Option<String>],
    pub observed: &'a [Option<f64>],
    pub actual: f64,
    pub apply_consistent: bool,
}

fn is_rejected(rejected: Option<&[String]>, member: &str) -> bool {
    rejected.is_some_and(|names| names.iter().any(|name| name == member))
}

/// What a held entry settles at: nothing when its window reset by `now`, the actual cost otherwise.
pub(crate) fn settled_cost(reset_at: Option<Moment>, now: &Moment, actual: f64) -> f64 {
    match reset_at {
        Some(reset_at) if reset_at <= *now => 0.0,
        _ => actual,
    }
}

fn held_adjustment(
    index: usize,
    entry: &ReservationEntry,
    window_reset: Option<&str>,
    actual: f64,
    default_reserved_cost: f64,
    expired: f64,
    now: &Moment,
) -> Result<Option<(Adjustment, f64)>, EngineError> {
    let names = entry.rejected.as_deref();
    if is_rejected(names, "counter_key") {
        return Err(ReservationError::type_error(
            "str() of a reservation entry counter_key raises",
        )
        .into());
    }
    let Some(counter_key) = &entry.counter_key else {
        return Ok(None);
    };
    let settled_cost = settled_cost(
        window_reset.map(window::parse_reset).transpose()?.flatten(),
        now,
        actual,
    );
    let reserved_cost = match entry.reserved_cost {
        Some(cost) if !is_rejected(names, "reserved_cost") => cost,
        _ => default_reserved_cost,
    };
    if is_rejected(names, "applied_adjustment") {
        return Err(ReservationError::value_error(
            "could not convert the reservation entry applied_adjustment to float",
        )
        .into());
    }
    let target = settled_cost - reserved_cost;
    let unapplied = target - entry.applied_adjustment.unwrap_or(0.0);
    if unapplied == 0.0 && expired == 0.0 {
        return Ok(None);
    }
    let adjustment = unapplied + expired;
    Ok(Some((
        Adjustment {
            index,
            counter: SpendCounter::parse(counter_key).map_err(EngineError::Plan)?,
            counter_key: counter_key.clone(),
            target,
            adjustment,
        },
        settled_cost,
    )))
}

/// Ends every hold the entries record, answering by entry what was already taken out of its counter
/// because the hold expired before its request settled. A settlement gives that much back, so the
/// counter ends at the actual cost and never loses another request's hold. When Redis does not say
/// what was taken out, the counters are dropped and read again from the stored spend.
async fn claim_expired(
    store: &SpendCounters,
    entries: &[Option<ReservationEntry>],
) -> Result<HashMap<usize, f64>, EngineError> {
    let held: Vec<(usize, &str, SpendCounter)> = entries
        .iter()
        .enumerate()
        .filter_map(|(index, entry)| {
            let entry = entry.as_ref()?;
            let counter = SpendCounter::parse(entry.counter_key.as_deref()?).ok()?;
            Some((index, entry.hold_id.as_deref()?, counter))
        })
        .collect();
    let Some((_, id, _)) = held.first() else {
        return Ok(HashMap::new());
    };
    let counters: Vec<SpendCounter> = held.iter().map(|(_, _, c)| c.clone()).collect();
    match store.claim_holds(id, &counters).await {
        Ok(expired) => Ok(held.iter().map(|(index, ..)| *index).zip(expired).collect()),
        Err(error) => {
            store.invalidate(&counters).await;
            Err(error.into())
        }
    }
}

pub async fn settle(
    store: &SpendCounters,
    request: &Settle<'_>,
    now: &Moment,
) -> Result<Settlement, EngineError> {
    let entries = request.reservation.entries.as_deref().unwrap_or_default();
    if entries.iter().any(Option::is_none) {
        return Err(
            ReservationError::type_error("a budget reservation entry is not a mapping").into(),
        );
    }
    let default_reserved_cost = request.reservation.reserved_cost.unwrap_or(0.0);
    let expired = claim_expired(store, entries).await?;
    let mut adjustments = Vec::new();
    let mut settled_costs = Vec::new();
    for (index, entry) in entries.iter().enumerate() {
        let Some(entry) = entry else { continue };
        let window_reset = request.window_resets.get(index).and_then(Option::as_deref);
        if let Some((adjustment, settled_cost)) = held_adjustment(
            index,
            entry,
            window_reset,
            request.actual,
            default_reserved_cost,
            expired.get(&index).copied().unwrap_or(0.0),
            now,
        )? {
            adjustments.push(adjustment);
            settled_costs.push(settled_cost);
        }
    }
    let consistent: Vec<bool> = adjustments
        .iter()
        .map(|adjustment| {
            applies_to(
                request.observed.get(adjustment.index).copied().flatten(),
                adjustment.adjustment,
            )
        })
        .collect();
    if request.apply_consistent {
        let applicable = adjustments
            .iter()
            .zip(&consistent)
            .filter(|(_, consistent)| **consistent)
            .map(|(adjustment, _)| {
                (
                    adjustment.counter.clone(),
                    Number::Float(adjustment.adjustment),
                )
            })
            .collect();
        increment_or_invalidate(store, applicable).await?;
    }
    let mut settlement = Settlement {
        adjustments: vec![None; entries.len()],
        reseed: Vec::new(),
        pending: Vec::new(),
    };
    for ((adjustment, settled_cost), consistent) in
        adjustments.iter().zip(settled_costs).zip(consistent)
    {
        if !consistent {
            settlement.reseed.push(Reseed {
                counter_key: adjustment.counter_key.clone(),
                actual_cost: settled_cost,
            });
        } else if !request.apply_consistent {
            settlement.pending.push(PendingIncrement {
                counter_key: adjustment.counter_key.clone(),
                increment: adjustment.adjustment,
            });
            if expired
                .get(&adjustment.index)
                .is_some_and(|taken| *taken != 0.0)
            {
                settlement.adjustments[adjustment.index] =
                    Some(adjustment.target - adjustment.adjustment);
            }
            continue;
        }
        settlement.adjustments[adjustment.index] = Some(adjustment.target);
    }
    Ok(settlement)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use litellm_redis_store::{
        Number,
        spend_counters::{SpendCounter, SpendCounters},
    };
    use rstest::rstest;
    use serde_json::json;

    use super::*;
    use crate::{
        plan::{Plan, PlannedCounter},
        window::ErrorKind,
    };

    fn counter(key: &str, max_budget: f64, entity_type: &str, entity_id: &str) -> PlannedCounter {
        PlannedCounter {
            counter_key: key.to_owned(),
            max_budget,
            fallback_spend: 0.0,
            entity_type: entity_type.to_owned(),
            entity_id: entity_id.to_owned(),
            spend_log_entity_id: None,
        }
    }

    fn plan(counters: Vec<PlannedCounter>, cost: f64) -> Plan {
        Plan {
            counters,
            reservation_cost: cost,
            input_cost: cost / 4.0,
            input_tokens: Some(12),
            throttle_counter: None,
            fail_closed: false,
            status_code: 400,
            reservation_id: None,
        }
    }

    fn store(seed: &[(&str, f64)]) -> Arc<SpendCounters> {
        let store = Arc::new(SpendCounters::new(None));
        for (key, value) in seed {
            store
                .set_local(
                    &SpendCounter::parse(key).unwrap(),
                    Number::Float(*value),
                    None,
                )
                .unwrap();
        }
        store
    }

    fn value(store: &SpendCounters, key: &str) -> Option<f64> {
        store
            .get_local(&SpendCounter::parse(key).unwrap())
            .unwrap()
            .map(Number::as_f64)
    }

    const KEY: &str = "spend:key:hashed";
    const TEAM: &str = "spend:team:t1";

    #[rstest]
    #[tokio::test]
    async fn counters_that_fit_are_charged_the_whole_estimate() {
        let store = store(&[(KEY, 1.0), (TEAM, 2.0)]);
        let plan = plan(
            vec![
                counter(KEY, 10.0, "Key", "hashed"),
                counter(TEAM, 10.0, "Team", "t1"),
            ],
            3.0,
        );
        let reservation = reserve(&store, &plan, &[]).await.unwrap().unwrap();
        assert_eq!(reservation.reserved_cost, 3.0);
        assert_eq!(reservation.input_cost, 0.75);
        assert_eq!(value(&store, KEY), Some(4.0));
        assert_eq!(value(&store, TEAM), Some(5.0));
        assert_eq!(
            serde_json::to_value(&reservation).unwrap()["entries"][1],
            json!({"counter_key": TEAM, "entity_type": "Team", "entity_id": "t1", "reserved_cost": 3.0, "applied_adjustment": 0.0})
        );
    }

    #[rstest]
    #[tokio::test]
    async fn a_partial_fit_shrinks_every_applied_entry_to_what_is_left() {
        let store = store(&[(KEY, 1.0), (TEAM, 9.0)]);
        let plan = plan(
            vec![
                counter(KEY, 10.0, "Key", "hashed"),
                counter(TEAM, 10.0, "Team", "t1"),
            ],
            3.0,
        );
        let reservation = reserve(&store, &plan, &[]).await.unwrap().unwrap();
        assert_eq!(reservation.reserved_cost, 1.0);
        assert_eq!(value(&store, KEY), Some(2.0));
        assert_eq!(value(&store, TEAM), Some(10.0));
    }

    #[rstest]
    #[case::spent(
        1.0,
        10.0,
        1.0,
        false,
        "Budget has been exceeded! Team=t1 Current cost: 11.0, Max budget: 10.0",
        11.0
    )]
    #[case::fail_closed(
        1.0,
        9.5,
        1.0,
        true,
        "Budget has been exceeded! Team=t1 Current cost: 9.5, Estimated request cost: 1.0, Max budget: 10.0",
        9.5
    )]
    #[case::after_shrinking_the_hold(
        9.0,
        10.0,
        3.0,
        false,
        "Budget has been exceeded! Team=t1 Current cost: 11.0, Max budget: 10.0",
        11.0
    )]
    #[tokio::test]
    async fn an_over_budget_counter_refuses_and_releases_what_was_charged(
        #[case] key_spend: f64,
        #[case] team_spend: f64,
        #[case] cost: f64,
        #[case] fail_closed: bool,
        #[case] message: &str,
        #[case] current_cost: f64,
    ) {
        let store = store(&[(KEY, key_spend), (TEAM, team_spend)]);
        let plan = Plan {
            fail_closed,
            ..plan(
                vec![
                    counter(KEY, 10.0, "Key", "hashed"),
                    counter(TEAM, 10.0, "Team", "t1"),
                ],
                cost,
            )
        };
        let Err(EngineError::Exceeded(exceeded)) = reserve(&store, &plan, &[]).await else {
            panic!("expected a refusal");
        };
        assert_eq!(exceeded.message, message);
        assert_eq!(exceeded.current_cost, current_cost);
        assert_eq!(exceeded.entity_type, Some("team"));
        assert_eq!(exceeded.counter_key, TEAM);
        assert_eq!(exceeded.observed_spend, team_spend);
        assert_eq!(exceeded.estimate_only, fail_closed);
        assert_eq!(value(&store, KEY), Some(key_spend));
        assert_eq!(value(&store, TEAM), Some(team_spend));
    }

    #[rstest]
    #[tokio::test]
    async fn a_throttled_key_releases_its_own_entry_and_keeps_the_rest() {
        let store = store(&[(KEY, 10.0), (TEAM, 0.0)]);
        let plan = Plan {
            throttle_counter: Some(KEY.to_owned()),
            ..plan(
                vec![
                    counter(KEY, 10.0, "Key", "hashed"),
                    counter(TEAM, 10.0, "Team", "t1"),
                ],
                1.0,
            )
        };
        let reservation = reserve(&store, &plan, &[]).await.unwrap().unwrap();
        assert_eq!(reservation.entries.len(), 1);
        assert_eq!(reservation.entries[0].counter_key, TEAM);
        assert_eq!(value(&store, KEY), Some(10.0));
        assert_eq!(value(&store, TEAM), Some(1.0));
    }

    fn record(reservation: &Reservation) -> BudgetReservation {
        serde_json::from_value(serde_json::to_value(reservation).unwrap()).unwrap()
    }

    fn stamp(record: &mut BudgetReservation, settlement: &Settlement) {
        for (entry, target) in record
            .entries
            .iter_mut()
            .flatten()
            .zip(&settlement.adjustments)
        {
            if let (Some(entry), Some(target)) = (entry, target) {
                entry.applied_adjustment = Some(*target);
            }
        }
    }

    async fn observed(store: &SpendCounters, record: &BudgetReservation) -> Vec<Option<f64>> {
        let mut observed = Vec::new();
        for entry in record.entries.iter().flatten() {
            let counter = entry
                .as_ref()
                .and_then(|entry| entry.counter_key.as_deref())
                .and_then(|key| SpendCounter::parse(key).ok());
            observed.push(match counter {
                Some(counter) => store
                    .read(&counter)
                    .await
                    .unwrap()
                    .value()
                    .map(Number::as_f64),
                None => None,
            });
        }
        observed
    }

    async fn settle_as(
        store: &SpendCounters,
        record: &BudgetReservation,
        resets: &[Option<String>],
        actual: f64,
        apply_consistent: bool,
    ) -> Result<Settlement, EngineError> {
        let observed = observed(store, record).await;
        settle(
            store,
            &Settle {
                reservation: record,
                window_resets: resets,
                observed: &observed,
                actual,
                apply_consistent,
            },
            &Moment::from_unix_micros(NOW),
        )
        .await
    }

    async fn settle_now(
        store: &SpendCounters,
        record: &BudgetReservation,
        resets: &[Option<String>],
        actual: f64,
    ) -> Result<Settlement, EngineError> {
        settle_as(store, record, resets, actual, true).await
    }

    #[rstest]
    #[tokio::test]
    async fn a_settlement_that_leaves_writes_to_the_caller_hands_back_the_consistent_increments() {
        let store = store(&[(KEY, 1.0), (TEAM, 0.0)]);
        let plan = plan(
            vec![
                counter(KEY, 10.0, "Key", "hashed"),
                counter(TEAM, 10.0, "Team", "t1"),
            ],
            2.0,
        );
        let record = record(&reserve(&store, &plan, &[]).await.unwrap().unwrap());
        store
            .invalidate(&[SpendCounter::parse(TEAM).unwrap()])
            .await;
        let settlement = settle_as(&store, &record, &[], 0.5, false).await.unwrap();
        assert_eq!(value(&store, KEY), Some(3.0));
        assert_eq!(
            settlement.pending,
            vec![PendingIncrement {
                counter_key: KEY.to_owned(),
                increment: -1.5
            }]
        );
        assert_eq!(
            settlement.reseed,
            vec![Reseed {
                counter_key: TEAM.to_owned(),
                actual_cost: 0.5
            }]
        );
        assert_eq!(settlement.adjustments, vec![None, Some(-1.5)]);
    }

    #[rstest]
    #[tokio::test]
    async fn a_counter_the_caller_saw_missing_is_reseeded_whatever_the_store_holds_now() {
        let store = store(&[(KEY, 1.0)]);
        let plan = plan(vec![counter(KEY, 10.0, "Key", "hashed")], 2.0);
        let record = record(&reserve(&store, &plan, &[]).await.unwrap().unwrap());
        let settlement = settle(
            &store,
            &Settle {
                reservation: &record,
                window_resets: &[],
                observed: &[None],
                actual: 0.5,
                apply_consistent: true,
            },
            &Moment::from_unix_micros(NOW),
        )
        .await
        .unwrap();
        assert_eq!(value(&store, KEY), Some(3.0));
        assert_eq!(
            settlement.reseed,
            vec![Reseed {
                counter_key: KEY.to_owned(),
                actual_cost: 0.5
            }]
        );
    }

    const NOW: i128 = 1_763_035_200_000_000;

    #[rstest]
    #[case::success(0.4, 1.4)]
    #[case::refund(0.0, 1.0)]
    #[tokio::test]
    async fn settling_moves_each_counter_from_the_hold_to_the_actual_cost(
        #[case] actual: f64,
        #[case] after: f64,
    ) {
        let store = store(&[(KEY, 1.0)]);
        let plan = plan(vec![counter(KEY, 10.0, "Key", "hashed")], 2.0);
        let mut record = record(&reserve(&store, &plan, &[]).await.unwrap().unwrap());
        let settlement = settle_now(&store, &record, &[], actual).await.unwrap();
        assert_eq!(settlement.adjustments, vec![Some(actual - 2.0)]);
        stamp(&mut record, &settlement);
        let again = settle_now(&store, &record, &[], actual).await.unwrap();
        assert_eq!(again.adjustments, vec![None]);
        assert_eq!(value(&store, KEY), Some(after));
    }

    #[rstest]
    #[case::missing(None, 0.4, None)]
    #[case::would_go_negative(Some(0.5), 0.0, Some(0.5))]
    #[tokio::test]
    async fn settling_an_inconsistent_counter_reports_it_and_leaves_it_alone(
        #[case] before_settle: Option<f64>,
        #[case] actual: f64,
        #[case] after: Option<f64>,
    ) {
        let store = store(&[(KEY, 1.0), (TEAM, 0.0)]);
        let plan = plan(
            vec![
                counter(KEY, 10.0, "Key", "hashed"),
                counter(TEAM, 10.0, "Team", "t1"),
            ],
            2.0,
        );
        let record = record(&reserve(&store, &plan, &[]).await.unwrap().unwrap());
        let key = SpendCounter::parse(KEY).unwrap();
        match before_settle {
            Some(spend) => store.set_local(&key, Number::Float(spend), None).unwrap(),
            None => store.invalidate(std::slice::from_ref(&key)).await,
        }
        let settlement = settle_now(&store, &record, &[], actual).await.unwrap();
        assert_eq!(
            settlement.reseed,
            vec![Reseed {
                counter_key: KEY.to_owned(),
                actual_cost: actual
            }]
        );
        assert_eq!(value(&store, KEY), after);
        assert_eq!(value(&store, TEAM), Some(2.0 + (actual - 2.0)));
        assert_eq!(settlement.adjustments, vec![Some(actual - 2.0); 2]);
    }

    #[rstest]
    #[case::reset_before_settlement("2025-11-13T11:59:59+00:00", 0.0)]
    #[case::reset_at_settlement("2025-11-13T12:00:00Z", 0.0)]
    #[case::still_open("2025-11-13T12:00:00.000001+00:00", 0.4)]
    #[case::unparsable("next month", 0.4)]
    #[tokio::test]
    async fn an_entry_whose_window_reset_before_settlement_settles_at_no_cost(
        #[case] reset: &str,
        #[case] settled: f64,
    ) {
        let store = store(&[(KEY, 1.0), (TEAM, 0.0)]);
        let plan = plan(
            vec![
                counter(KEY, 10.0, "Key", "hashed"),
                counter(TEAM, 10.0, "Team", "t1"),
            ],
            2.0,
        );
        let record = record(&reserve(&store, &plan, &[]).await.unwrap().unwrap());
        store
            .invalidate(&[SpendCounter::parse(TEAM).unwrap()])
            .await;
        let settlement = settle_now(&store, &record, &[Some(reset.to_owned()), None], 0.4)
            .await
            .unwrap();
        assert_eq!(value(&store, KEY), Some(1.0 + settled));
        assert_eq!(
            settlement.adjustments,
            vec![Some(settled - 2.0), Some(0.4 - 2.0)]
        );
        assert_eq!(
            settlement.reseed,
            vec![Reseed {
                counter_key: TEAM.to_owned(),
                actual_cost: 0.4
            }]
        );
    }

    fn held(entries: serde_json::Value) -> BudgetReservation {
        serde_json::from_value(json!({"reserved_cost": 2.0, "entries": entries})).unwrap()
    }

    #[rstest]
    #[case::not_a_mapping(json!([{"counter_key": KEY, "reserved_cost": 2.0}, null]), None, ErrorKind::Type)]
    #[case::naive_reset(json!([{"counter_key": KEY, "reserved_cost": 2.0}]), Some("2025-11-13T12:00:00"), ErrorKind::Type)]
    #[case::applied_adjustment_float_refuses(json!([{"counter_key": KEY, "rejected": ["applied_adjustment"]}]), None, ErrorKind::Value)]
    #[tokio::test]
    async fn an_entry_python_raises_on_fails_the_settlement_before_any_counter_moves(
        #[case] entries: serde_json::Value,
        #[case] reset: Option<&str>,
        #[case] kind: ErrorKind,
    ) {
        let store = store(&[(KEY, 3.0)]);
        let Err(EngineError::Reservation(error)) =
            settle_now(&store, &held(entries), &[reset.map(str::to_owned)], 0.5).await
        else {
            panic!("expected a reservation error");
        };
        assert_eq!(error.kind, kind);
        assert_eq!(value(&store, KEY), Some(3.0));
    }

    #[rstest]
    #[case::no_counter_key(json!([{"reserved_cost": 2.0}]), 3.0, vec![None])]
    #[case::reserved_cost_float_refuses(json!([{"counter_key": KEY, "rejected": ["reserved_cost"]}]), 1.5, vec![Some(-1.5)])]
    #[case::reserved_cost_missing(json!([{"counter_key": KEY}]), 1.5, vec![Some(-1.5)])]
    #[case::own_reserved_cost(json!([{"counter_key": KEY, "reserved_cost": 1.0, "applied_adjustment": 0.25}]), 2.25, vec![Some(-0.5)])]
    #[tokio::test]
    async fn each_entry_member_is_read_as_budgets_reads_it(
        #[case] entries: serde_json::Value,
        #[case] after: f64,
        #[case] adjustments: Vec<Option<f64>>,
    ) {
        let store = store(&[(KEY, 3.0)]);
        let settlement = settle_now(&store, &held(entries), &[], 0.5).await.unwrap();
        assert_eq!(settlement.adjustments, adjustments);
        assert_eq!(value(&store, KEY), Some(after));
    }
}
