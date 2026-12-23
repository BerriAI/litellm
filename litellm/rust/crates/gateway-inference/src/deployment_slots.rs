//! A deployment's `max_parallel_requests` slots, as Python's `MaxParallelRequestsLimit`
//! (`litellm/router_utils/client_initalization_utils.py`) counts them: in this process only, each
//! attempt holding one while it waits for the provider's answer. An attempt that finds every slot
//! taken fails at once instead of waiting for one.

use std::{
    collections::HashMap,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use litellm_router_core::Deployment;
use litellm_router_types::Spelled;
use parking_lot::Mutex;

/// Requests a minute Azure allows for each 1000 tokens a minute, which Python reads a deployment's
/// parallel requests from when it sets only `tpm`.
const RPM_PER_1000_TPM: f64 = 6.0;

/// The attempts in flight on each deployment, by its id.
#[derive(Default)]
pub(crate) struct DeploymentSlots(Mutex<HashMap<String, Arc<AtomicU64>>>);

/// One taken slot, given back when dropped.
#[derive(Debug)]
pub(crate) struct Slot(Arc<AtomicU64>);

/// The `RateLimitError` Python raises on a deployment whose slots are all taken.
#[derive(Debug, PartialEq, thiserror::Error)]
#[error(
    "Deployment has all max_parallel_requests slots in use. Deployment model_group={model_group}, id={id} already has max_parallel_requests={limit} requests in flight. Raise max_parallel_requests (or the rpm/tpm it is derived from) for this deployment"
)]
pub struct SlotsTaken {
    pub model_group: String,
    pub id: String,
    pub limit: u64,
}

impl DeploymentSlots {
    /// A slot of `deployment` for one attempt. A deployment with no limit is counted too, so a
    /// limit a config reload sets counts the attempts already running.
    pub(crate) fn enter(&self, deployment: &Deployment) -> Result<Slot, SlotsTaken> {
        let in_flight = self
            .0
            .lock()
            .entry(deployment.id.clone())
            .or_default()
            .clone();
        let limit = limit(deployment);
        in_flight
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |taken| {
                limit.is_none_or(|limit| taken < limit).then_some(taken + 1)
            })
            .map_err(|_| SlotsTaken {
                model_group: deployment.model_name.clone(),
                id: deployment.id.clone(),
                limit: limit.unwrap_or_default(),
            })?;
        Ok(Slot(in_flight))
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// `calculate_max_parallel_requests`: the deployment's own `max_parallel_requests`, else its `rpm`,
/// else what its `tpm` allows. 0 is no limit, and still wins over the settings after it.
fn limit(deployment: &Deployment) -> Option<u64> {
    let params = &deployment.params;
    let number = |written: &Option<Spelled<f64>>| written.as_ref().and_then(Spelled::lax);
    params
        .max_parallel_requests
        .or_else(|| number(&params.rpm).map(|rpm| rpm as u64))
        .or_else(|| {
            number(&params.tpm).map(|tpm| ((tpm / 1000.0 * RPM_PER_1000_TPM) as u64).max(1))
        })
        .filter(|limit| *limit > 0)
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::{Value, json};

    use super::*;
    use crate::test_support;

    fn deployment(mut params: Value) -> Arc<Deployment> {
        params["model"] = json!("anthropic/claude-haiku-5-5");
        test_support::deployment(params, json!({"id": "claude-a"}))
    }

    #[rstest]
    #[case::unset(json!({}), None)]
    #[case::its_own(json!({"max_parallel_requests": 2, "rpm": 9, "tpm": 9000}), Some(2))]
    #[case::its_own_zero(json!({"max_parallel_requests": 0, "rpm": 9}), None)]
    #[case::rpm(json!({"rpm": 9, "tpm": 9000}), Some(9))]
    #[case::rpm_as_text(json!({"rpm": "9"}), Some(9))]
    #[case::rpm_zero(json!({"rpm": 0, "tpm": 9000}), None)]
    #[case::tpm(json!({"tpm": 2500}), Some(15))]
    #[case::tpm_for_less_than_one(json!({"tpm": 100}), Some(1))]
    #[case::tpm_zero(json!({"tpm": 0}), Some(1))]
    fn a_deployment_takes_the_first_limit_it_sets(
        #[case] limits: Value,
        #[case] read: Option<u64>,
    ) {
        assert_eq!(limit(&deployment(limits)), read);
    }

    #[rstest]
    fn a_full_deployment_refuses_until_a_slot_is_given_back() {
        let slots = DeploymentSlots::default();
        let deployment = deployment(json!({"max_parallel_requests": 1}));

        let held = slots.enter(&deployment).unwrap();
        let refused = slots.enter(&deployment).unwrap_err();
        drop(held);

        assert_eq!(
            (refused, slots.enter(&deployment).is_ok()),
            (
                SlotsTaken {
                    model_group: "public-model".to_owned(),
                    id: "claude-a".to_owned(),
                    limit: 1,
                },
                true,
            )
        );
    }

    #[rstest]
    fn a_limit_set_later_counts_the_attempts_already_running() {
        let slots = DeploymentSlots::default();
        let _held = slots.enter(&deployment(json!({}))).unwrap();

        assert!(
            slots
                .enter(&deployment(json!({"max_parallel_requests": 1})))
                .is_err()
        );
    }
}
