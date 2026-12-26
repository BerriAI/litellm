use std::{
    collections::BTreeSet,
    sync::{Mutex, MutexGuard, PoisonError},
};

use litellm_redis_store::RequestRedis;
use serde::{Deserialize, Serialize};

use crate::{
    engine::{Op, SlotAcquisition},
    enqueued::EnqueuedReservation,
    limiter::PreCallFacts,
    ptu::Ceiling,
    status::{Response, WindowIdentity},
};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RateLimitedModel {
    pub requested: String,
    pub group: String,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CapDecision {
    pub explicit: bool,
    pub exempt: bool,
    pub responses: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Stash {
    pub pre_call: Option<PreCallFacts>,
    pub cap: CapDecision,
    pub owned: bool,
    pub first_pass_admitted: bool,
    pub owner_call_id: Option<String>,
    pub identity: Option<String>,
    pub rate_limit_response: Option<Response>,
    pub parallel_slot: Option<SlotAcquisition>,
    pub reserved_tokens: i64,
    pub reservation_counts_unpriced_media: bool,
    pub reserved_model: Option<RateLimitedModel>,
    pub reserved_scopes: BTreeSet<(String, String)>,
    /// The team model scopes that count cache-read prompt tokens against their TPM limit.
    pub cached_counting_scopes: BTreeSet<(String, String)>,
    pub fallback_models: BTreeSet<String>,
    pub reservation_released: bool,
    pub tpm_limited_tags: BTreeSet<String>,
    pub ptu_ceiling: Option<Ceiling>,
    pub ptu_reserved_tokens: i64,
    pub ptu_windows: Vec<WindowIdentity>,
    pub reserved_windows: Vec<WindowIdentity>,
    pub itpm: IoReservation,
    pub otpm: IoReservation,
    pub io_reservation_released: bool,
    pub batch_tpd_refunds: Vec<Op>,
    pub batch_enqueued: Option<EnqueuedReservation>,
    pub settles_at_close: bool,
}

#[derive(Clone, Debug, Default)]
pub struct IoReservation {
    pub tokens: i64,
    pub scopes: BTreeSet<(String, String)>,
    pub windows: Vec<WindowIdentity>,
}

impl Stash {
    pub fn discard_released_tpm_reservation(&mut self) {
        if self.reservation_released {
            self.reserved_tokens = 0;
            self.ptu_reserved_tokens = 0;
            self.reservation_released = false;
        }
    }

    pub fn discard_released_io_reservation(&mut self) {
        if self.io_reservation_released {
            self.itpm.tokens = 0;
            self.otpm.tokens = 0;
            self.io_reservation_released = false;
        }
    }

    pub fn clear_reserved_tokens(&mut self) {
        self.reserved_tokens = 0;
        self.ptu_reserved_tokens = 0;
        self.itpm.tokens = 0;
        self.otpm.tokens = 0;
    }

    pub fn mark_reservation_released(&mut self) {
        self.reservation_released = true;
        self.io_reservation_released = true;
    }

    pub fn for_call(&self, call_id: Option<&str>) -> bool {
        match (&self.owner_call_id, call_id) {
            (Some(owner), Some(call_id)) => owner == call_id,
            _ => true,
        }
    }
}

#[derive(Default)]
pub struct LimiterState {
    stash: Mutex<Stash>,
    request: Mutex<Option<RequestRedis>>,
    pub(crate) release: tokio::sync::Mutex<()>,
    lending: Mutex<Lending>,
}

/// Calls running on this request's parallel slot, and whether the slot's release waits for them.
#[derive(Default)]
struct Lending {
    borrowers: usize,
    release_deferred: bool,
    owner_released: bool,
}

impl LimiterState {
    pub fn stash(&self) -> MutexGuard<'_, Stash> {
        self.stash.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn lending(&self) -> MutexGuard<'_, Lending> {
        self.lending.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Counts one more call running on this request's slot, while the request itself still holds it.
    pub fn lend_slot(&self) -> bool {
        let mut lending = self.lending();
        let lendable = !lending.owner_released && self.stash().parallel_slot.is_some();
        if lendable {
            lending.borrowers += 1;
        }
        lendable
    }

    /// Lets a slot this request just took be lent again.
    pub(crate) fn reopens_lending(&self) {
        self.lending().owner_released = false;
    }

    /// Whether the slot stays held because a borrower is still running on it. The request is letting go of
    /// its slot either way, so no new borrower joins it from here on.
    pub(crate) fn defers_release_to_borrowers(&self) -> bool {
        let mut lending = self.lending();
        lending.owner_released = true;
        let deferred = lending.borrowers > 0 && self.stash().parallel_slot.is_some();
        lending.release_deferred |= deferred;
        deferred
    }

    /// Whether the last borrower just left a slot whose release was waiting for it.
    pub(crate) fn last_borrower_returns_released_slot(&self) -> bool {
        let mut lending = self.lending();
        lending.borrowers = lending.borrowers.saturating_sub(1);
        let due = lending.borrowers == 0 && lending.release_deferred;
        if due {
            lending.release_deferred = false;
        }
        due
    }

    pub fn snapshot(&self) -> Stash {
        self.stash().clone()
    }

    pub fn bind_request(&self, request: Option<RequestRedis>) {
        *self.request.lock().unwrap_or_else(PoisonError::into_inner) = request;
    }

    pub fn request(&self) -> Option<RequestRedis> {
        self.request
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    fn state_holding_a_slot() -> LimiterState {
        let state = LimiterState::default();
        state.stash().parallel_slot = Some(SlotAcquisition {
            slot_id: "slot".to_owned(),
            gauges: Vec::new(),
            force_grouping: false,
        });
        state
    }

    #[rstest]
    #[case::one_borrower(1)]
    #[case::three_borrowers(3)]
    fn a_lent_slot_is_released_only_when_its_last_borrower_returns(#[case] borrowers: usize) {
        let state = state_holding_a_slot();
        let lent: Vec<bool> = (0..borrowers).map(|_| state.lend_slot()).collect();
        let deferred = state.defers_release_to_borrowers();
        let returns: Vec<bool> = (0..borrowers)
            .map(|_| state.last_borrower_returns_released_slot())
            .collect();

        let mut last_only = vec![false; borrowers];
        last_only[borrowers - 1] = true;
        assert_eq!(
            (lent, deferred, returns, state.defers_release_to_borrowers()),
            (vec![true; borrowers], true, last_only, false)
        );
    }

    #[test]
    fn a_borrower_that_returns_before_the_owner_lets_go_leaves_the_release_to_the_owner() {
        let state = state_holding_a_slot();
        let lent = state.lend_slot();
        let due_on_return = state.last_borrower_returns_released_slot();

        assert_eq!(
            (lent, due_on_return, state.defers_release_to_borrowers()),
            (true, false, false)
        );
    }

    #[rstest]
    #[case::while_a_borrower_still_runs(true)]
    #[case::with_no_borrower(false)]
    fn a_slot_its_owner_let_go_of_takes_no_new_borrowers(#[case] borrowed: bool) {
        let state = state_holding_a_slot();
        let lent_while_owned = borrowed && state.lend_slot();
        let deferred = state.defers_release_to_borrowers();

        assert_eq!(
            (lent_while_owned, deferred, state.lend_slot()),
            (borrowed, borrowed, false)
        );
    }

    #[rstest]
    fn a_slot_taken_after_the_last_one_was_let_go_is_lent_again() {
        let state = state_holding_a_slot();
        let deferred = state.defers_release_to_borrowers();
        state.reopens_lending();

        assert_eq!((deferred, state.lend_slot()), (false, true));
    }

    #[test]
    fn a_request_without_a_slot_lends_nothing() {
        let state = LimiterState::default();

        assert_eq!(
            (state.lend_slot(), state.defers_release_to_borrowers()),
            (false, false)
        );
    }
}
