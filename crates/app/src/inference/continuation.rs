//! Continuing a stream that broke after the client had seen plain text (design §8.3, D46): the
//! seam that joins the new stream to the written text, and the choice of the deployment that
//! takes over. The rules of whether to continue are the domain's `continuation::eligible`.

use std::collections::BTreeSet;
use std::time::Instant;

use bytes::Bytes;

use litellm_domain::admission::models::ResolvedModel;
use litellm_domain::ids::{DeploymentId, ModelGroupId};
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::continuation::{
    ContinuationContext, Emitted, NotContinued, continued_text, eligible, reduced_cap,
};
use litellm_domain::usage::Usage;
use litellm_ports::provider::{DeploymentView, FrozenRequest, ProviderId, upstream_model_of};
use litellm_ports::telemetry::{RoutingEvent, TokenDirections};
use rust_decimal::Decimal;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use super::CallEndpoint;
use super::attempt::{AttemptEnd, Served, Stop, attempt_span};
use super::pipeline::{CallPipeline, Frozen, deployment_url, frozen_request};
use super::settle::extra_tokens;
use super::stream::StreamSuccess;
use crate::catalog::lookup;
use crate::config::Snapshot;
use crate::identity::api_auth::ApiAuthentication;
use crate::plugins::PluginMode;
use crate::router::group_deployments;
use tracing::Instrument;

/// What of a continuation's first text is the prefill coming back, held until it is known.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SeamOutput {
    Hold,
    Emit(String),
}

/// Joins the text of a continuation to the text already written: the prefill some upstreams echo
/// and the whitespace some write again are dropped (domain `continued_text`).
#[derive(Debug, Clone)]
pub struct Seam {
    prefill: String,
    held: String,
    joined: bool,
}

impl Seam {
    pub fn new(prefill: &str) -> Seam {
        Seam {
            prefill: prefill.to_owned(),
            held: String::new(),
            joined: false,
        }
    }

    /// The text of the client's stream that `delta_text` adds.
    pub fn accept(&mut self, delta_text: &str) -> SeamOutput {
        if self.joined {
            return SeamOutput::Emit(delta_text.to_owned());
        }
        self.held.push_str(delta_text);
        match continued_text(&self.prefill, &self.held) {
            None => SeamOutput::Hold,
            Some(text) => {
                self.joined = true;
                self.held.clear();
                SeamOutput::Emit(text)
            }
        }
    }

    /// What a stream that finished still holds: text that never became more than the start of an
    /// echo, which a finished answer is taken to have meant.
    pub fn flush(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

/// The id, creation time and model the client's stream opened with; the chunks of a continuation
/// and a closing usage chunk carry them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Identity {
    pub id: String,
    pub created: u64,
    pub model: Option<String>,
}

/// The tokens the attempts before a continuation were settled at, which its usage chunk adds up
/// with its own (the ledger counts the prompt once per attempt).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Carried {
    pub prompt: u64,
    pub output: u64,
    pub cost: Decimal,
    pub extra_tokens: TokenDirections,
}

impl Carried {
    pub fn plus(self, usage: &Usage) -> Carried {
        Carried {
            prompt: self
                .prompt
                .saturating_add(usage.prompt_total().unwrap_or(0)),
            output: self
                .output
                .saturating_add(usage.output_text)
                .saturating_add(usage.output_reasoning),
            cost: self.cost,
            extra_tokens: self.extra_tokens.plus(extra_tokens(usage)),
        }
    }

    /// The cost of the attempts before this one, with `cost` of the attempt just settled.
    pub fn plus_cost(self, cost: Decimal) -> Carried {
        Carried {
            cost: self.cost.checked_add(cost).unwrap_or(Decimal::MAX),
            ..self
        }
    }
}

/// How a continuation's chunks are joined to the client's stream.
#[derive(Debug, Clone)]
pub struct Join {
    pub seam: Seam,
    pub identity: Option<Identity>,
    pub prior: Carried,
}

/// What one pass over a target's deployments works with.
struct Scope<'a, 'b> {
    cut: &'a Cutoff<'b>,
    path: &'a [ModelGroupId],
    excluded: &'a mut BTreeSet<DeploymentId>,
    attempt: &'a mut u16,
}

/// The attempt that was cut and the text it had written.
pub(super) struct Cutoff<'a> {
    pub(super) emitted: &'a Emitted,
    pub(super) target: &'a ResolvedModel,
    pub(super) failed: DeploymentId,
    pub(super) class: UpstreamErrorClass,
    pub(super) path: &'a [ModelGroupId],
    pub(super) next_attempt: u16,
    /// The continuations the stream has had before this one.
    pub(super) continuations: u8,
    /// The deployments the stream has been cut on or refused by so far.
    pub(super) excluded: BTreeSet<DeploymentId>,
    pub(super) client: &'a mpsc::Sender<Bytes>,
}

/// The request of a continuation for one target: the prefilled request with the output cap less
/// what was written, and the bound facts derived from it.
pub(super) struct Resume<E: CallEndpoint> {
    pub(super) req: E::Req,
    pub(super) frozen: FrozenRequest,
    pub(super) cap: u64,
    pub(super) input: u64,
}

/// A continuation whose stream is open, with the prefill its seam drops.
pub(super) struct Continued<E: CallEndpoint> {
    pub(super) success: StreamSuccess<E>,
    pub(super) prefill: String,
    pub(super) excluded: BTreeSet<DeploymentId>,
}

/// How far opening a continuation on one target got.
enum Opening<E: CallEndpoint> {
    Open(Box<StreamSuccess<E>>),
    /// Nothing more can be tried for this stream.
    Stop,
    /// The target is spent; the class of the last failure picks the next one.
    Spent(UpstreamErrorClass),
}

/// Cancels the request when the client's end of the stream is dropped, so that a continuation
/// being opened for a client that left is stopped where an attempt can be (before the upstream
/// answers) and its settlement then runs as for any cancelled attempt.
struct ClientWatch(tokio::task::JoinHandle<()>);

impl ClientWatch {
    fn start(client: &mpsc::Sender<Bytes>, cancel: &CancellationToken) -> ClientWatch {
        let (client, cancel) = (client.clone(), cancel.clone());
        ClientWatch(tokio::spawn(async move {
            client.closed().await;
            cancel.cancel();
        }))
    }
}

impl Drop for ClientWatch {
    fn drop(&mut self) {
        self.0.abort();
    }
}

impl<E: CallEndpoint, A: ApiAuthentication + 'static> CallPipeline<E, A> {
    /// Opens the continuation of a stream cut at `cut`, or `None` when it must end as it was cut:
    /// the call is not eligible, or no deployment can take over. Candidates are the group's other
    /// deployments, then its fallback chain re-authorized for the caller (§8.3); each continuation
    /// attempt is a new operation admitted and settled on its own, counted as a fallback attempt.
    pub(super) async fn continue_stream(
        &self,
        f: &Frozen<E>,
        cut: Cutoff<'_>,
    ) -> Option<Continued<E>> {
        let emitted = Emitted {
            output_tokens: self.count_text(cut.emitted.text.clone()).await,
            ..cut.emitted.clone()
        };
        if let Err(NotContinued { reason }) = self.eligibility(f, &cut, &emitted) {
            tracing::debug!(event = "continuation_not_attempted", reason);
            return None;
        }
        let Some((prefilled, prefill)) = E::with_prefill(&f.req, &emitted.text) else {
            tracing::debug!(
                event = "continuation_not_attempted",
                reason = "unsupported_request"
            );
            return None;
        };
        let _watch = ClientWatch::start(cut.client, &f.cancel);
        let mut excluded = cut.excluded.clone();
        excluded.insert(cut.failed);
        let mut path = cut.path.to_vec();
        let mut target = cut.target.clone();
        let mut attempt = cut.next_attempt;
        let mut class = cut.class;
        loop {
            let snapshot = self.svc.snapshot.load();
            excluded.extend(self.without_prefill(&snapshot, f, &target));
            if let Some(resume) = self.resume_for(f, &prefilled, &target, emitted.output_tokens) {
                let mut scope = Scope {
                    cut: &cut,
                    path: &path,
                    excluded: &mut excluded,
                    attempt: &mut attempt,
                };
                match self.open_on(f, &target, &resume, &mut scope).await {
                    Opening::Open(success) => {
                        return Some(Continued {
                            success: *success,
                            prefill,
                            excluded,
                        });
                    }
                    Opening::Stop => return None,
                    Opening::Spent(spent) => class = spent,
                }
            }
            let next = self.next_target(f, &path, class)?;
            path.push(next.group);
            target = next;
        }
    }

    /// Tries the deployments of `target` one after the other until one has a stream open.
    async fn open_on(
        &self,
        f: &Frozen<E>,
        target: &ResolvedModel,
        resume: &Resume<E>,
        scope: &mut Scope<'_, '_>,
    ) -> Opening<E> {
        let mut class = scope.cut.class;
        while Instant::now() < f.deadline
            && !f.cancel.is_cancelled()
            && !scope.cut.client.is_closed()
        {
            let request = self.route_request(f, target, scope.excluded);
            let Ok(decision) = self.svc.router.route_with_affinity(&request, None).await else {
                break;
            };
            let deployment = decision.deployment.id;
            if decision.bridge.is_some() {
                scope.excluded.insert(deployment);
                continue;
            }
            let ticket = match self
                .admit_attempt(
                    f,
                    target,
                    &decision.deployment,
                    *scope.attempt,
                    Some(resume),
                )
                .await
            {
                Ok(ticket) => ticket,
                Err(error) => {
                    tracing::warn!(event = "continuation_not_admitted", %error);
                    return Opening::Stop;
                }
            };
            self.svc
                .metrics
                .routing(&self.labels_for(f, "none"), RoutingEvent::Fallback);
            let this = *scope.attempt;
            *scope.attempt = this.saturating_add(1);
            let ended = self
                .run_attempt(
                    f,
                    target,
                    decision,
                    ticket,
                    this,
                    scope.path,
                    true,
                    Some(resume),
                    Stop {
                        token: &f.cancel,
                        abort_open: false,
                        upstream: None,
                    },
                )
                .instrument(attempt_span(this))
                .await;
            match ended {
                Ok(AttemptEnd::Served(Served::Stream(success))) => return Opening::Open(success),
                Ok(AttemptEnd::Served(Served::Complete(success))) => {
                    self.svc.admission.abandon(success.into_ticket()).await;
                    return Opening::Stop;
                }
                Ok(AttemptEnd::Failed { error, deployment }) => {
                    scope.excluded.insert(deployment);
                    class = error.class;
                }
                Err(error) => {
                    tracing::warn!(event = "continuation_attempt_failed", %error);
                    return Opening::Stop;
                }
            }
        }
        let stopped =
            Instant::now() >= f.deadline || f.cancel.is_cancelled() || scope.cut.client.is_closed();
        if stopped {
            return Opening::Stop;
        }
        Opening::Spent(class)
    }

    fn eligibility(
        &self,
        f: &Frozen<E>,
        cut: &Cutoff<'_>,
        emitted: &Emitted,
    ) -> Result<(), NotContinued> {
        let blocking_post_call = self.svc.plugins.iter().any(|binding| {
            binding.mode == PluginMode::Blocking && binding.plugin.hooks().post_call
        });
        let cx = ContinuationContext {
            enabled: f.policy.mid_stream_continuation,
            continuations: cut.continuations,
            error_class: cut.class,
            constrained: E::constrains_output(&f.req)
                || f.controls.response.merge_reasoning == Some(true),
            blocking_post_call,
            remaining_output_cap: self
                .output_cap_for(f, cut.target)
                .ok()
                .and_then(|cap| reduced_cap(cap, emitted.output_tokens)),
        };
        eligible(emitted, &cx)
    }

    /// The deployments of `target`'s group that cannot take a prefill: the adapter does not
    /// encode one for the protocol, or the catalog does not list the model as accepting one.
    fn without_prefill(
        &self,
        snapshot: &Snapshot,
        f: &Frozen<E>,
        target: &ResolvedModel,
    ) -> Vec<DeploymentId> {
        group_deployments(snapshot, &f.principal, target.group)
            .into_iter()
            .filter(|row| !self.takes_prefill(snapshot, row, target.captured.as_deref()))
            .map(|row| row.id)
            .collect()
    }

    fn takes_prefill(
        &self,
        snapshot: &Snapshot,
        row: &litellm_ports::config::DeploymentRow,
        captured: Option<&str>,
    ) -> bool {
        let (Some(ports), Some(base)) = (
            self.svc.providers.get(&ProviderId(row.provider.clone())),
            deployment_url(row),
        ) else {
            return false;
        };
        let adapter = ports
            .provider()
            .capabilities(&DeploymentView {
                row,
                captured_model: captured,
                base_url: &base,
                provider_params: &row.params.provider,
            })
            .assistant_prefill;
        adapter
            && snapshot.catalog.as_deref().is_some_and(|catalog| {
                lookup(catalog, &row.provider, &upstream_model_of(row, captured))
                    .is_some_and(|entry| entry.capabilities.supports.contains("assistant_prefill"))
            })
    }

    /// The prefilled request for `target`, its output cap the target's tightened cap less what
    /// was written; `None` when none is left.
    fn resume_for(
        &self,
        f: &Frozen<E>,
        prefilled: &E::Req,
        target: &ResolvedModel,
        written_tokens: u64,
    ) -> Option<Resume<E>> {
        let cap = reduced_cap(self.output_cap_for(f, target).ok()?, written_tokens)?;
        let mut req = prefilled.clone();
        let param = E::output_cap_param(&req);
        E::set_output_cap(&mut req, cap, param);
        let value = serde_json::to_value(&req).ok()?;
        let input = f.input.uncached.saturating_add(written_tokens);
        Some(Resume {
            frozen: frozen_request::<E>(&req, &value, input),
            req,
            cap,
            input,
        })
    }
}
