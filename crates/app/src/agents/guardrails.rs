//! The guardrails of an agent (design §8.23.7, §8.20): the guardrails an agent names check the
//! text of the message a call sends to it. Everything that cannot be checked refuses the call: a
//! name the caller's organization cannot see, a guardrail that is not active or is not mounted for
//! `pre_call`, a driver that costs money or restores what it masked (a call to an agent has no
//! operation to settle such a check into), a verdict that asks for a route, and a failed check.
//! A guardrail that would rewrite the message refuses it, because the message of an agent call is
//! forwarded as the client built it. A check of the agent's answer is not made, so an agent that
//! names a guardrail with no `pre_call` mode is refused as unavailable, never served unchecked.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::input::RequestFacts;
use litellm_domain::guardrails::mounts::{
    FrozenGuardrailSet, FrozenMember, InstanceStatus, MountSource,
};
use litellm_domain::guardrails::verdict::Verdict;
use litellm_ports::guardrail::PiiVault;

use crate::auth::Principal;
use crate::config::SnapshotHandle;
use crate::guardrails::admin::trial_input;
use crate::guardrails::binder::{RefusingModels, instance_of, params_of};
use crate::guardrails::runner::{GuardrailRunner, RequestModels, RunCtx};
use crate::policy::source::guardrail;

/// What the guardrails of an agent say about a message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GuardrailAnswer {
    Allow,
    /// A guardrail refused the message; the reason is the guardrail's own.
    Blocked(String),
    /// The guardrails cannot be applied, so the call must not be served.
    Unavailable,
}

pub trait AgentGuardrails: Send + Sync {
    fn check_input<'a>(
        &'a self,
        principal: &'a Principal,
        names: &'a [String],
        text: &'a str,
    ) -> BoxFuture<'a, GuardrailAnswer>;
}

const MASKED_REASON: &str =
    "the message matches a masking rule of a guardrail of this agent and cannot be rewritten";

pub struct SnapshotAgentGuardrails {
    snapshot: SnapshotHandle,
    runner: Arc<GuardrailRunner>,
    default_timeout: Duration,
}

impl SnapshotAgentGuardrails {
    pub fn new(
        snapshot: SnapshotHandle,
        runner: Arc<GuardrailRunner>,
        default_timeout: Duration,
    ) -> SnapshotAgentGuardrails {
        SnapshotAgentGuardrails {
            snapshot,
            runner,
            default_timeout,
        }
    }

    async fn check_one(&self, principal: &Principal, name: &str, text: &str) -> GuardrailAnswer {
        let snapshot = self.snapshot.load();
        let Some(row) = guardrail(&snapshot, principal.org, name) else {
            tracing::error!(event = "agent_guardrail_missing", guardrail = name);
            return GuardrailAnswer::Unavailable;
        };
        if row.status != InstanceStatus::Active || !row.modes.contains(&Mode::PreCall) {
            tracing::error!(
                event = "agent_guardrail_not_pre_call",
                guardrail = name,
                "an agent guardrail is inactive or not mounted for pre_call"
            );
            return GuardrailAnswer::Unavailable;
        }
        let facts = RequestFacts {
            key: principal.key,
            org: Some(principal.org),
            team: Some(principal.team),
            user: principal.user,
            ..RequestFacts::default()
        };
        let instance = match instance_of(
            row,
            params_of(row, None),
            (
                RequestModels(Arc::new(RefusingModels)),
                facts,
                PiiVault::default(),
            ),
            self.default_timeout,
        ) {
            Ok(instance) => instance,
            Err(error) => {
                tracing::error!(event = "agent_guardrail_instance_invalid", %error, guardrail = name);
                return GuardrailAnswer::Unavailable;
            }
        };
        if self.runner.metering(&instance).is_some() || self.runner.restores(&instance) {
            tracing::error!(
                event = "agent_guardrail_driver_unsupported",
                guardrail = name,
                "a metered or restoring guardrail cannot check an agent call"
            );
            return GuardrailAnswer::Unavailable;
        }
        let set = FrozenGuardrailSet::single(FrozenMember {
            guardrail: row.id,
            sources: vec![MountSource::Request],
            priority: row.priority,
            run_in_parallel: false,
            scan_raw_request: false,
        });
        let instances = BTreeMap::from([(row.id, instance)]);
        let input = trial_input(&[text.to_owned()], Mode::PreCall, row.id);
        let outcome = self
            .runner
            .run(
                &set,
                Mode::PreCall,
                &input,
                &RunCtx {
                    instances: &instances,
                    streaming: false,
                },
            )
            .await;
        match outcome.verdict {
            Err(_) | Ok(Verdict::Route(_)) => GuardrailAnswer::Unavailable,
            Ok(Verdict::Block(blocked)) => GuardrailAnswer::Blocked(blocked.reason),
            Ok(_) if outcome.edits.is_some() => GuardrailAnswer::Blocked(MASKED_REASON.to_owned()),
            Ok(_) => GuardrailAnswer::Allow,
        }
    }
}

impl AgentGuardrails for SnapshotAgentGuardrails {
    fn check_input<'a>(
        &'a self,
        principal: &'a Principal,
        names: &'a [String],
        text: &'a str,
    ) -> BoxFuture<'a, GuardrailAnswer> {
        Box::pin(async move {
            for name in names {
                match self.check_one(principal, name, text).await {
                    GuardrailAnswer::Allow => {}
                    refused => return refused,
                }
            }
            GuardrailAnswer::Allow
        })
    }
}
