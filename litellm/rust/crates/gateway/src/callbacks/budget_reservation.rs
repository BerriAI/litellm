//! The budget reservation the proxy takes while it authenticates a call
//! (`reserve_budget_for_request`, `litellm/proxy/spend_tracking/budget_reservation.py`), for a
//! Rust call. The call's hold, as [`HoldPrices`] estimates it, is reserved on each budget counter
//! `budgets::counters` plans with a budget above zero, by the engine Python reserves through
//! (`Budgets::admit`). A caller the hold would take over a budget is refused with Python's
//! `BudgetExceededError`, and a counter store that cannot be read with Python's 503 or 401.
//!
//! The reservation is written to the call's record, where the spend log settles it once the call
//! is charged. A call that fails is released to nothing here, on the failure hook, as
//! `release_or_invalidate_budget_reservation` releases it, since the spend log has no input for
//! a failed Rust call. A call that ends without telling either, as at a shutdown, is released off
//! the request as `release_cancelled_budget_reservation` releases it: at its input cost once it
//! went to its provider, and to nothing before. While the call runs, the reserved counters' Redis
//! TTL is renewed every half TTL (`start_reservation_lease_renewal`), up to
//! `litellm_settings.request_timeout`.
//!
//! It is registered after the budget check and before the spend log, which reads the
//! reservation it writes, unless `general_settings.disable_budget_reservation` turns it off. A call to a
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
    Abort, AbortError, BudgetPlan, BudgetReservation, Callback, Field, FieldSet, Hook, HookInput,
    HookOutput, Manifest, Selection, Subscription, Verdict, typed,
};
use litellm_callbacks_budgets::{
    Admission, BudgetCounterSpend, Budgets, PlannedCounter, SpendReader, post_call,
};
use litellm_gateway_auth::Authenticated;
use litellm_gateway_inference::{
    Refusal,
    record::{self, SharedReservation},
};
use litellm_redis_store::spend_counters::SpendCounter;
use parking_lot::Mutex;
use serde_json::{Map, Value, json};
use tokio::task::AbortHandle;

use super::{Registered, budget_check, budgets, hosted};
use crate::host::{FreeModels, Hold, HoldPrices, RustRows, RustSpendLogHost};

pub(crate) const NAME: &str = "budget_reservation";
const BUDGET_UNAVAILABLE: &str = "budget_unavailable";
const BUDGET_RESERVATION_FAILED: &str = "budget_reservation_failed";
/// `ProxyErrorTypes.auth_error`, which Python raises a counter store it cannot read as.
const AUTH_ERROR: &str = "auth_error";
/// `DEFAULT_REQUEST_TIMEOUT_SECONDS`, `litellm.request_timeout` when unset.
const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(6000);

/// Reserves a Rust call's hold on its caller's budgets.
pub struct BudgetReserver {
    manifest: Manifest,
    /// The engine that reserves, settles and releases.
    budgets: Arc<Budgets>,
    /// Reads each counter's spend before the hold is reserved on it.
    spend: SpendReader,
    /// Handles the host calls a release makes, the reseed of a counter it finds cold.
    host: Arc<RustSpendLogHost>,
    /// The models a call to reserves nothing.
    free: Arc<FreeModels>,
    /// What a call holds on each model group.
    prices: Arc<HoldPrices>,
    /// How long a reservation's counters are kept alive while its call runs.
    request_timeout: Duration,
}

/// The pieces a [`BudgetReserver`] reserves with.
pub(crate) struct BudgetReserverParts {
    pub(crate) budgets: Arc<Budgets>,
    pub(crate) spend: SpendReader,
    pub(crate) host: Arc<RustSpendLogHost>,
    pub(crate) free: Arc<FreeModels>,
    pub(crate) prices: Arc<HoldPrices>,
    /// `litellm_settings.request_timeout`, in seconds.
    pub(crate) request_timeout: Option<f64>,
}

/// One request's reservation. A request dropped while it still holds one releases it.
pub struct RequestReservation {
    /// The callback that took it, which releases it.
    callback: Arc<BudgetReserver>,
    /// The counters the caller holds a budget above zero on.
    counters: Vec<PlannedCounter>,
    /// The reservation, shared with the call's record once one is held.
    shared: SharedReservation,
    /// The task renewing the reserved counters' TTL while the call runs.
    lease_renewal: Mutex<Option<AbortHandle>>,
    /// Whether the request is gone, so a hold taken since then is released by the task taking it.
    is_dropped: Arc<Mutex<bool>>,
}

/// The pre-call hook reserves and the failure hook releases. The reservation is written to the
/// record by the pre-call hook itself, not as a patch, so the record and this callback share one
/// cell that the spend log's settle reaches.
fn manifest() -> Manifest {
    Manifest {
        selection: Selection::with_name(NAME),
        subscriptions: vec![
            Subscription {
                reads: FieldSet::of(&[Field::Model, Field::RequestBody]),
                may_abort: true,
                ..Subscription::on(Hook::PreCall)
            },
            Subscription::on(Hook::PostCallFailure),
        ],
        has_request_state: true,
    }
}

/// An abort of `kind` with `fields`, at `status`.
fn abort_with(status: u16, kind: &str, message: String, fields: Map<String, Value>) -> Abort {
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
        BUDGET_UNAVAILABLE => abort_with(
            StatusCode::SERVICE_UNAVAILABLE.as_u16(),
            BUDGET_UNAVAILABLE,
            text("detail"),
            fields,
        ),
        BUDGET_RESERVATION_FAILED => abort_with(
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

/// The plan `_native_budget_plan` hands the engine.
fn plan(counters: &[PlannedCounter], hold: Hold) -> BudgetPlan {
    BudgetPlan {
        counters: Some(counters.iter().map(Into::into).collect()),
        reservation_cost: Some(hold.reservation_cost),
        input_cost: Some(hold.input_cost),
        input_tokens: hold.input_tokens,
        fail_closed: Some(false),
        status_code: Some(budgets::BUDGET_EXCEEDED_STATUS),
        ..BudgetPlan::default()
    }
}

impl BudgetReserver {
    pub(crate) fn new(parts: BudgetReserverParts) -> Arc<Self> {
        let request_timeout = parts
            .request_timeout
            .and_then(|seconds| Duration::try_from_secs_f64(seconds).ok())
            .unwrap_or(DEFAULT_REQUEST_TIMEOUT);
        Arc::new(Self {
            manifest: manifest(),
            budgets: parts.budgets,
            spend: parts.spend,
            host: parts.host,
            free: parts.free,
            prices: parts.prices,
            request_timeout,
        })
    }

    pub(crate) fn to_registered(self: &Arc<Self>) -> Registered {
        let callback = self.clone();
        Registered::for_caller(self.clone(), move |identity| callback.begin(identity))
    }

    /// `_get_budget_counters`: the counters the caller holds a budget above zero on.
    fn begin(self: &Arc<Self>, identity: &Authenticated<RustRows>) -> RequestReservation {
        RequestReservation {
            callback: self.clone(),
            counters: budgets::counters(identity, budgets::Settings::default())
                .into_iter()
                .filter(|counter| counter.max_budget > 0.0)
                .collect(),
            shared: SharedReservation::default(),
            lease_renewal: Mutex::new(None),
            is_dropped: Arc::default(),
        }
    }

    /// `observed_counter_spend`: each counter's spend as `get_current_spend` reads it, a cold
    /// counter seeded from its row.
    async fn read_counter_spends(&self, counters: &[PlannedCounter]) -> Vec<BudgetCounterSpend> {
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

    async fn pre_call(&self, input: &HookInput, request: &RequestReservation) -> HookOutput {
        if request.counters.is_empty() {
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
        let observed = self.read_counter_spends(&request.counters).await;
        match request.admit(plan(&request.counters, hold), observed).await {
            Ok(Admission::Skipped) => Ok(None),
            Ok(Admission::Held { reservation }) => {
                let counters = post_call::reserved_counters(&reservation);
                let recorded = record::write(|entries| {
                    entries.budget_reservation = Some(request.shared.clone());
                });
                if recorded.is_none() {
                    tracing::error!("a budget reservation was held outside a call's record");
                }
                *request.lease_renewal.lock() = self.start_lease_renewal(&request.shared, counters);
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
    fn start_lease_renewal(
        &self,
        shared: &SharedReservation,
        counters: Vec<SpendCounter>,
    ) -> Option<AbortHandle> {
        let store = self.budgets.store().clone();
        let interval = store.redis_ttl()? / 2;
        if counters.is_empty() || interval.is_zero() {
            return None;
        }
        let shared = shared.clone();
        let deadline = tokio::time::Instant::now() + self.request_timeout;
        let renewal = spawn_detached(async move {
            while tokio::time::Instant::now() < deadline {
                tokio::time::sleep(interval).await;
                if shared.snapshot().finalized == Some(true) {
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
        let handler = self.host.clone();
        let released = hosted::run_with_host_calls(handler.as_ref(), move |host| async move {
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

    /// `release_or_invalidate_budget_reservation` on the failure hook: a call that failed is
    /// released to nothing, its counters dropped when that fails, and the finalized reservation
    /// is shared back so the spend log and the drop leave it alone. It is finalized before the
    /// release and released in a task of its own, so a client that leaves meanwhile neither stops
    /// the release nor has the drop release it again.
    async fn post_call_failure(&self, request: &RequestReservation) -> HookOutput {
        let mut reservation = request.shared.snapshot();
        if reservation.entries.is_none() || reservation.finalized == Some(true) {
            return Ok(None);
        }
        request.shared.replace(BudgetReservation {
            finalized: Some(true),
            ..reservation.clone()
        });
        let (budgets, handler) = (self.budgets.clone(), self.host.clone());
        let shared = request.shared.clone();
        let release = spawn_in_call(async move {
            let released = hosted::run_with_host_calls(handler.as_ref(), move |host| async move {
                post_call::release_or_invalidate(&budgets, &host, &mut reservation, &[]).await;
                reservation
            })
            .await;
            match released {
                Ok(reservation) => shared.replace(reservation),
                Err(error) => tracing::error!(%error, "Failed to release budget reservation"),
            }
        });
        if let Err(error) = release.await {
            tracing::error!(%error, "Failed to release budget reservation");
        }
        Ok(None)
    }
}

impl RequestReservation {
    /// Reserves `plan` and shares what it held. It runs in a task of its own, so a client that
    /// leaves while the counters are written cannot leave a hold on them that nothing releases.
    async fn admit(
        &self,
        plan: BudgetPlan,
        observed: Vec<BudgetCounterSpend>,
    ) -> Result<Admission, String> {
        let callback = self.callback.clone();
        let (shared, is_dropped) = (self.shared.clone(), self.is_dropped.clone());
        spawn_in_call(async move {
            let admitted = callback.budgets.admit(plan, &observed).await;
            if let Ok(Admission::Held { reservation }) = &admitted {
                let held = BudgetReservation {
                    finalized: Some(false),
                    callback_bound: Some(false),
                    ..reservation.clone()
                };
                let is_abandoned = {
                    let is_dropped = is_dropped.lock();
                    if !*is_dropped {
                        shared.replace(held.clone());
                    }
                    *is_dropped
                };
                if is_abandoned {
                    callback.release_cancelled(held).await;
                }
            }
            admitted
        })
        .await
        .unwrap_or_else(|error| Err(error.to_string()))
    }
}

impl Drop for RequestReservation {
    fn drop(&mut self) {
        if let Some(lease_renewal) = self.lease_renewal.lock().take() {
            lease_renewal.abort();
        }
        let reservation = {
            let mut is_dropped = self.is_dropped.lock();
            *is_dropped = true;
            self.shared.snapshot()
        };
        if reservation.entries.is_none() || reservation.finalized == Some(true) {
            return;
        }
        if tokio::runtime::Handle::try_current().is_err() {
            return;
        }
        let callback = self.callback.clone();
        spawn_in_call(callback.release_cancelled(reservation));
    }
}

impl Callback for BudgetReserver {
    type State = RequestReservation;

    fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    fn handle<'a>(
        &'a self,
        input: &'a HookInput,
        state: Option<&'a RequestReservation>,
    ) -> BoxFuture<'a, HookOutput> {
        Box::pin(async move {
            match (input.hook, state) {
                (Hook::PreCall, Some(request)) => self.pre_call(input, request).await,
                (Hook::PostCallFailure, Some(request)) => self.post_call_failure(request).await,
                _ => Ok(None),
            }
        })
    }
}
