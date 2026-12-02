//! The budget reservation the proxy takes while it authenticates a call
//! (`reserve_budget_for_request`, `litellm/proxy/spend_tracking/budget_reservation.py`), for a
//! Rust call. The call's hold, as [`HoldPrices`] estimates it, is reserved on each budget counter
//! `budgets::counters` plans with a budget above zero, by the engine Python reserves through
//! (`Budgets::admit`). A caller the hold would take over a budget is refused with Python's
//! `BudgetExceededError`, and a counter store that cannot be read with Python's 503 or 401.
//!
//! The reservation is written to the call's record, where the spend log settles it once the call
//! is charged or released when it fails. A call dropped before either, a stream the client left,
//! is released off the request as `release_cancelled_budget_reservation` releases it: at its input
//! cost once it went to its provider, and to nothing before. While the call runs, the reserved
//! counters' Redis TTL is renewed every half TTL (`start_reservation_lease_renewal`), up to
//! `litellm_settings.request_timeout`.
//!
//! It is registered unless `general_settings.disable_budget_reservation` turns it off. A call to a
//! free model reserves nothing, as `request_skips_budget_checks` skips it. No
//! `budget_limits` window, tag, model access group or throttle counter is planned, since the key
//! column, request or setting that asks for one sends the call to Python first, and neither does
//! `fail_closed_budget_enforcement`, `apply_user_budget_to_team_keys` or
//! `budget_exceeded_status_code`, which a config that sets goes to Python.

use std::{sync::Arc, time::Duration};

use axum::http::StatusCode;
use futures_util::future::{BoxFuture, join_all};
use litellm_call_scope::{spawn_detached, spawn_in_call};
use litellm_callbacks::{
    Abort, AbortError, BudgetPlan, BudgetPlanCounter, BudgetReservation, Callback, Field, FieldSet,
    Hook, HookInput, HookOutput, Manifest, Selection, Subscription, Verdict, typed,
};
use litellm_callbacks_budgets::{
    Admission, BudgetCounterSpend, Budgets, PlannedCounter, SpendReader, post_call,
};
use litellm_gateway_auth::Authenticated;
use litellm_gateway_inference::{
    Refusal,
    record::{self, HeldReservation},
};
use litellm_redis_store::spend_counters::SpendCounter;
use parking_lot::Mutex;
use serde_json::{Map, Value, json};
use tokio::task::AbortHandle;

use super::{Registered, budget_check, budgets, hosted};
use crate::host::{FreeModels, Hold, HoldPrices, RustRows, RustSpendLogHost};

pub(crate) const NAME: &str = "budget_reservation";
/// `litellm.budget_exceeded_status_code`. A config that sets it goes to Python.
const BUDGET_EXCEEDED_STATUS: u16 = 422;
const BUDGET_UNAVAILABLE: &str = "budget_unavailable";
const BUDGET_RESERVATION_FAILED: &str = "budget_reservation_failed";
/// `ProxyErrorTypes.auth_error`, which Python raises a counter store it cannot read as.
const AUTH_ERROR: &str = "auth_error";
/// `litellm.request_timeout` when unset.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(6000);

/// Reserves a Rust call's hold on its caller's budgets.
pub struct BudgetReservations {
    manifest: Manifest,
    budgets: Arc<Budgets>,
    spend: SpendReader,
    host: Arc<RustSpendLogHost>,
    free: Arc<FreeModels>,
    prices: Arc<HoldPrices>,
    /// How long a reservation's counters are kept alive while its call runs.
    lease_deadline: Duration,
}

/// The pieces a [`BudgetReservations`] reserves with.
pub(crate) struct Parts {
    pub(crate) budgets: Arc<Budgets>,
    pub(crate) spend: SpendReader,
    pub(crate) host: Arc<RustSpendLogHost>,
    pub(crate) free: Arc<FreeModels>,
    pub(crate) prices: Arc<HoldPrices>,
    pub(crate) request_timeout: Option<f64>,
}

/// One request's reservation: the counters its caller holds, the reservation the call's record
/// shares once one is held, and the lease renewal that keeps it alive. A request dropped while
/// it still holds one releases it.
pub struct Reserved {
    owner: Arc<BudgetReservations>,
    counters: Vec<PlannedCounter>,
    held: HeldReservation,
    lease: Mutex<Option<AbortHandle>>,
}

fn manifest() -> Manifest {
    Manifest {
        selection: Selection::with_name(NAME),
        subscriptions: vec![Subscription {
            reads: FieldSet::of(&[Field::Model, Field::RequestBody]),
            may_abort: true,
            ..Subscription::on(Hook::PreCall)
        }],
        has_request_state: true,
    }
}

/// An abort of `kind` with `fields`, at `status`.
fn refused(status: u16, kind: &str, message: String, fields: Map<String, Value>) -> Abort {
    Abort {
        code: Some(status.to_string()),
        error: Some(AbortError {
            kind: kind.to_owned(),
            fields,
        }),
        ..Abort::new(status, message)
    }
}

/// `_refusal`: what Python raises for each refusal the engine makes.
fn refusal_abort(kind: &str, fields: Map<String, Value>) -> Abort {
    let text = |name: &str| {
        fields
            .get(name)
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned()
    };
    match kind {
        BUDGET_UNAVAILABLE => refused(
            StatusCode::SERVICE_UNAVAILABLE.as_u16(),
            BUDGET_UNAVAILABLE,
            text("detail"),
            fields,
        ),
        BUDGET_RESERVATION_FAILED => refused(
            StatusCode::UNAUTHORIZED.as_u16(),
            BUDGET_RESERVATION_FAILED,
            format!("Authentication Error, {}", text("message")),
            fields,
        ),
        _ => budget_check::over_budget(fields),
    }
}

/// The `ProxyException` Python answers a counter store it cannot read with, for an abort this
/// callback made.
pub(crate) fn refusal(abort: &Abort) -> Option<Refusal> {
    abort.error.as_ref().filter(|error| {
        [BUDGET_UNAVAILABLE, BUDGET_RESERVATION_FAILED].contains(&error.kind.as_str())
    })?;
    Some(Refusal {
        kind: Some(AUTH_ERROR.to_owned()),
        code: abort.code.clone(),
        at_authentication: true,
        ..Refusal::new(
            StatusCode::from_u16(abort.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
            abort.message.clone(),
        )
    })
}

fn plan_counter(counter: &PlannedCounter) -> BudgetPlanCounter {
    BudgetPlanCounter {
        counter_key: Some(counter.counter_key.clone()),
        max_budget: Some(counter.max_budget),
        fallback_spend: Some(counter.fallback_spend),
        entity_type: Some(counter.entity_type.clone()),
        entity_id: Some(counter.entity_id.clone()),
        spend_log_entity_id: counter.spend_log_entity_id.clone(),
    }
}

fn reserved_counters(reservation: &BudgetReservation) -> Vec<SpendCounter> {
    reservation
        .entries
        .iter()
        .flatten()
        .flatten()
        .filter_map(|entry| SpendCounter::parse(entry.counter_key.as_deref()?).ok())
        .collect()
}

impl BudgetReservations {
    pub(crate) fn new(parts: Parts) -> Arc<Self> {
        let lease_deadline = parts
            .request_timeout
            .and_then(|seconds| Duration::try_from_secs_f64(seconds).ok())
            .unwrap_or(REQUEST_TIMEOUT);
        Arc::new(Self {
            manifest: manifest(),
            budgets: parts.budgets,
            spend: parts.spend,
            host: parts.host,
            free: parts.free,
            prices: parts.prices,
            lease_deadline,
        })
    }

    pub(crate) fn to_registered(self: &Arc<Self>) -> Registered {
        let owner = self.clone();
        Registered::for_caller(self.clone(), move |identity| owner.reserved(identity))
    }

    /// `_get_budget_counters`: the counters the caller holds a budget above zero on.
    fn reserved(self: &Arc<Self>, identity: &Authenticated<RustRows>) -> Reserved {
        Reserved {
            owner: self.clone(),
            counters: budgets::counters(identity, budgets::Settings::default())
                .into_iter()
                .filter(|counter| counter.max_budget > 0.0)
                .collect(),
            held: HeldReservation::default(),
            lease: Mutex::new(None),
        }
    }

    /// `observed_counter_spend`: each counter's spend as `get_current_spend` reads it, a cold
    /// counter seeded from its row.
    async fn observed(&self, counters: &[PlannedCounter]) -> Vec<BudgetCounterSpend> {
        join_all(counters.iter().map(async |planned| {
            let spend = match SpendCounter::parse(&planned.counter_key) {
                Ok(counter) => Some(
                    self.spend
                        .current(&counter, planned.fallback_spend, None)
                        .await,
                ),
                Err(_) => None,
            };
            BudgetCounterSpend {
                counter_key: Some(planned.counter_key.clone()),
                spend,
            }
        }))
        .await
    }

    async fn pre_call(&self, input: &HookInput, reserved: &Reserved) -> HookOutput {
        if reserved.counters.is_empty() {
            return Ok(None);
        }
        let Some(model) = input.fields.get::<typed::Model>()? else {
            return Ok(None);
        };
        if self.free.is_free(&model) {
            return Ok(None);
        }
        let Some(Value::Object(body)) = input.fields.raw(Field::RequestBody)? else {
            return Ok(None);
        };
        let Some(hold) = self.prices.hold(&model, body).await else {
            return Ok(None);
        };
        if hold.reservation_cost <= 0.0 {
            return Ok(None);
        }
        let observed = self.observed(&reserved.counters).await;
        let admitted = self
            .budgets
            .admit(plan(&reserved.counters, hold), &observed)
            .await;
        match admitted {
            Ok(Admission::Skipped) => Ok(None),
            Ok(Admission::Held { reservation }) => {
                let counters = reserved_counters(&reservation);
                reserved.held.set(BudgetReservation {
                    finalized: Some(false),
                    callback_bound: Some(false),
                    ..reservation
                });
                record::write(|entries| entries.budget_reservation = Some(reserved.held.clone()));
                *reserved.lease.lock() = self.renew_lease(&reserved.held, counters);
                Ok(None)
            }
            Ok(Admission::Refused { kind, fields }) => {
                Ok(Some(Verdict::Abort(refusal_abort(kind, fields))))
            }
            Err(message) => Ok(Some(Verdict::Abort(refusal_abort(
                BUDGET_RESERVATION_FAILED,
                Map::from_iter([("message".to_owned(), json!(message))]),
            )))),
        }
    }

    /// `_renew_reservation_lease`: the reserved counters' TTL renewed every half TTL until the
    /// reservation is finalized or the deadline passes. `None` when the counters live in this
    /// process alone.
    fn renew_lease(
        &self,
        held: &HeldReservation,
        counters: Vec<SpendCounter>,
    ) -> Option<AbortHandle> {
        let store = self.budgets.store().clone();
        let interval = store.redis_ttl()? / 2;
        if counters.is_empty() || interval.is_zero() {
            return None;
        }
        let held = held.clone();
        let deadline = tokio::time::Instant::now() + self.lease_deadline;
        let renewal = spawn_detached(async move {
            while tokio::time::Instant::now() < deadline {
                tokio::time::sleep(interval).await;
                if held.get().finalized == Some(true) {
                    return;
                }
                for counter in &counters {
                    if let Err(error) = store.refresh_ttl(counter).await {
                        tracing::debug!(%error, key = counter.key(), "a reserved counter's TTL was not renewed");
                    }
                }
            }
        });
        Some(renewal.abort_handle())
    }

    /// `release_cancelled_budget_reservation`: a reservation the call bound to its provider is
    /// settled at its input cost, since the provider billed the prompt, and any other is
    /// released to nothing, its counters dropped when that fails.
    async fn release_cancelled(self: Arc<Self>, mut reservation: BudgetReservation) {
        let host = self.host.clone();
        let released = hosted::answered(host.as_ref(), move |host| async move {
            if reservation.callback_bound == Some(true) {
                let input_cost = reservation.input_cost.unwrap_or(0.0);
                if let Err(error) =
                    post_call::reconcile(&self.budgets, &host, &mut reservation, &[], input_cost)
                        .await
                {
                    tracing::debug!(%error, "a cancelled call's reservation was not reconciled");
                }
            } else {
                post_call::release_or_invalidate(&self.budgets, &host, &mut reservation, &[]).await;
            }
        })
        .await;
        if let Err(error) = released {
            tracing::error!(%error, "Failed to release budget reservation");
        }
    }
}

/// The plan `_native_budget_plan` hands the engine.
fn plan(counters: &[PlannedCounter], hold: Hold) -> BudgetPlan {
    BudgetPlan {
        counters: Some(counters.iter().map(plan_counter).collect()),
        reservation_cost: Some(hold.reservation_cost),
        input_cost: Some(hold.input_cost),
        input_tokens: hold.input_tokens,
        fail_closed: Some(false),
        status_code: Some(BUDGET_EXCEEDED_STATUS),
        ..BudgetPlan::default()
    }
}

impl Drop for Reserved {
    fn drop(&mut self) {
        if let Some(lease) = self.lease.lock().take() {
            lease.abort();
        }
        let reservation = self.held.get();
        if reservation.entries.is_none() || reservation.finalized == Some(true) {
            return;
        }
        if tokio::runtime::Handle::try_current().is_err() {
            return;
        }
        let owner = self.owner.clone();
        spawn_in_call(owner.release_cancelled(reservation));
    }
}

impl Callback for BudgetReservations {
    type State = Reserved;

    fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    fn handle<'a>(
        &'a self,
        input: &'a HookInput,
        state: Option<&'a Reserved>,
    ) -> BoxFuture<'a, HookOutput> {
        Box::pin(async move {
            match (input.hook, state) {
                (Hook::PreCall, Some(reserved)) => self.pre_call(input, reserved).await,
                _ => Ok(None),
            }
        })
    }
}
