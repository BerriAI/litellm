//! The fan-out of a call whose request divides into parts (design §7.2, §8.7): a call whose
//! inputs outnumber what a deployment takes at once is admitted in one transaction with a root
//! operation (part 0, no upstream call) and one operation per part. Every part is called and
//! settled on its own; one failed part fails the whole request while the parts that succeeded
//! stay billed.

use std::num::NonZeroU32;
use std::ops::Range;
use std::sync::PoisonError;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use futures_util::{StreamExt, stream};
use litellm_domain::admission::models::ResolvedModel;
use litellm_domain::billing::{CallEnd, Slot};
use litellm_domain::ids::{ModelGroupId, RequestId};
use litellm_domain::usage::event::ErrorClass;
use litellm_domain::usage::{Usage, UsageSource};
use litellm_ports::billing::{OperationKey, SettleItem};
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{DeploymentView, ProviderId, UpstreamError};
use rust_decimal::Decimal;
use tokio_util::sync::CancellationToken;

use super::CallEndpoint;
use super::attempt::{AttemptEnd, Opened, Prepared, Served, Stop, Success};
use super::embeddings::malformed;
use super::pipeline::{CallPipeline, Frozen, deployment_url, frozen_request, plugin_error};
use super::settle::{Admitted, extra_tokens, failed, settle_with_retries, tokens_of};
use crate::admission::{CallPlan, PlannedOp};
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;
use crate::router::{AttemptFailure, InFlight, group_deployments};

/// The usage of a fanned-out call: what its parts used, summed. An embeddings call bills input
/// tokens and counts as one request.
fn total_usage<'a>(usages: impl Iterator<Item = &'a Usage>) -> Usage {
    usages.fold(Usage::default(), |total, usage| Usage {
        input_uncached: total.input_uncached.saturating_add(usage.input_uncached),
        requests: total.requests.saturating_add(usage.requests),
        usage_source: match (total.usage_source, usage.usage_source) {
            (UsageSource::Upstream, UsageSource::Upstream) => UsageSource::Upstream,
            _ => UsageSource::Estimated,
        },
        ..total
    })
}

/// How one part of a fanned-out call ended.
enum PartEnd<R> {
    Done(R, Usage),
    Failed(UpstreamError),
    /// Never called: an earlier part failed or the client was gone.
    Skipped,
}

/// A routed and admitted attempt that runs as parts.
pub(super) struct Routed<'a, E: CallEndpoint> {
    pub(super) target: &'a ResolvedModel,
    pub(super) deployment: DeploymentRow,
    pub(super) probe: bool,
    pub(super) prepared: Prepared<E>,
    pub(super) ticket: crate::admission::Ticket,
    pub(super) attempt: u16,
    pub(super) path: &'a [ModelGroupId],
    pub(super) fallback: bool,
    pub(super) stop: Stop<'a>,
}

/// The keys of an attempt's operations: the root (part 0) and one for each of `parts` parts.
fn keys_of(request_id: RequestId, attempt: u16, parts: usize) -> (OperationKey, Vec<OperationKey>) {
    let key = |part_index| OperationKey {
        request_id,
        attempt_index: attempt,
        part_index,
        slot: Slot::PRIMARY,
    };
    let count = u32::try_from(parts).unwrap_or(u32::MAX);
    (key(0), (1..=count).map(key).collect())
}

/// The admitted operations of an attempt: the root and the parts in order.
fn admitted_of(
    ticket: &crate::admission::Ticket,
    root: &OperationKey,
    parts: &[OperationKey],
) -> Result<(Admitted, Vec<Admitted>), AppError> {
    Ok((
        Admitted::of(ticket, root)?,
        parts
            .iter()
            .map(|key| Admitted::of(ticket, key))
            .collect::<Result<Vec<_>, _>>()?,
    ))
}

impl<E: CallEndpoint, A: ApiAuthentication + 'static> CallPipeline<E, A> {
    fn capacity_of(&self, row: &DeploymentRow, captured: Option<&str>) -> Option<NonZeroU32> {
        let ports = self.svc.providers.get(&ProviderId(row.provider.clone()))?;
        let base = deployment_url(row)?;
        let caps = ports.provider().capabilities(&DeploymentView {
            row,
            captured_model: captured,
            base_url: &base,
            provider_params: &row.params.provider,
        });
        caps.native
            .contains(E::PROTOCOL)
            .then(|| E::capacity(&caps, &row.params))
            .flatten()
    }

    /// The parts `f` is called in on `target`: its inputs divided by the smallest batch any of
    /// the group's deployments takes, so that every deployment can serve every part. Empty when
    /// one call serves the request.
    pub(super) fn parts_for(&self, f: &Frozen<E>, target: &ResolvedModel) -> Vec<Range<usize>> {
        if !E::BATCHED {
            return Vec::new();
        }
        let capacity = group_deployments(&f.snapshot, &f.principal, target.group)
            .iter()
            .filter_map(|row| self.capacity_of(row, target.captured.as_deref()))
            .min();
        let parts = E::parts(&f.req, capacity);
        if parts.len() > 1 { parts } else { Vec::new() }
    }

    /// `plan` with one operation per part (design §8.7 fan-out) when the call divides: the
    /// call's own operation becomes a root without cost and each part carries the bound of its
    /// inputs over `deployment`, or over the group's deployments before one is routed.
    pub(super) async fn with_parts(
        &self,
        f: &Frozen<E>,
        target: &ResolvedModel,
        deployment: Option<&DeploymentRow>,
        plan: CallPlan,
    ) -> Result<CallPlan, AppError> {
        let ranges = self.parts_for(f, target);
        if ranges.is_empty() {
            return Ok(plan);
        }
        let root = plan
            .ops
            .first()
            .cloned()
            .ok_or(AppError::Internal("the call has no operation"))?;
        let rows = deployment.map_or_else(
            || group_deployments(&f.snapshot, &f.principal, target.group),
            |row| vec![row.clone()],
        );
        let requests: Vec<E::Req> = ranges
            .iter()
            .map(|range| E::part(&f.req, range.clone()))
            .collect();
        let counts = self
            .count_each(requests.iter().map(E::estimate_text).collect())
            .await;
        let mut ops = vec![PlannedOp {
            bound: super::pipeline::zero_bound(f.price),
            ..root.clone()
        }];
        let mut unboundable = None;
        for ((index, request), tokens) in (1u32..).zip(&requests).zip(counts) {
            let value = serde_json::to_value(request)
                .map_err(|_| AppError::Internal("request encoding"))?;
            let frozen = frozen_request::<E>(request, &value, tokens);
            let bound = self.bound_over(
                &f.snapshot,
                &frozen,
                f.price,
                &rows,
                target.captured.as_deref(),
            );
            unboundable = unboundable.or(bound.unboundable);
            ops.push(PlannedOp {
                key: OperationKey {
                    part_index: index,
                    ..root.key
                },
                bound: bound.bound,
                ..root.clone()
            });
        }
        Ok(CallPlan {
            ops,
            unboundable,
            ..plan
        })
    }

    async fn call_part(
        &self,
        f: &Frozen<E>,
        routed: &Routed<'_, E>,
        range: Range<usize>,
        cancel: &CancellationToken,
        halted: &AtomicBool,
    ) -> PartEnd<E::Resp> {
        if halted.load(Ordering::SeqCst) || routed.stop.token.is_cancelled() {
            return PartEnd::Skipped;
        }
        let request = E::part(&routed.prepared.request, range);
        let outcome = self
            .call_upstream(
                f,
                routed.target,
                &routed.prepared,
                request,
                routed.attempt,
                cancel,
            )
            .await;
        match outcome {
            Ok(Opened::Complete(response, usage)) => PartEnd::Done(response, usage),
            Ok(Opened::Stream(_)) => {
                halted.store(true, Ordering::SeqCst);
                PartEnd::Failed(super::attempt::internal_failure())
            }
            Err(error) => {
                halted.store(true, Ordering::SeqCst);
                PartEnd::Failed(error)
            }
        }
    }

    /// The settlement item of an operation that ended without a usage of its own.
    fn zero_item(
        &self,
        f: &Frozen<E>,
        routed: &Routed<'_, E>,
        admitted: Admitted,
        end: CallEnd,
    ) -> Result<SettleItem, AppError> {
        let pricing = self.pricing(
            f,
            admitted.event_at,
            &routed.deployment,
            routed.target.captured.as_deref(),
        );
        let detail = super::settle::llm_detail(
            f.requested.group,
            routed.target.group,
            routed.deployment.id,
            &routed.deployment.provider,
            routed.target.captured.as_deref(),
            Usage::default(),
        );
        let mut item =
            crate::billing::settle_item_for_end(admitted.op, end, detail, &pricing.view())
                .map_err(|_| AppError::Internal("the part cannot be settled"))?;
        item.meta = self.event_meta(
            f,
            &routed.deployment,
            routed.target.group,
            admitted,
            routed.fallback,
        );
        Ok(item)
    }

    /// The items of every operation of the attempt: the root and each part by how it ended.
    fn part_items(
        &self,
        f: &Frozen<E>,
        routed: &Routed<'_, E>,
        root: Admitted,
        parts: &[Admitted],
        ends: &[PartEnd<E::Resp>],
        halted_by_plugin: bool,
    ) -> Result<Vec<SettleItem>, AppError> {
        let proven_zero = self.proven_zero(&routed.deployment, routed.target.captured.as_deref());
        let root_item = self.zero_item(f, routed, root, CallEnd::NotInvoked)?;
        let part_items = parts.iter().zip(ends).map(|(admitted, end)| match end {
            PartEnd::Done(_, usage) => self.completion_item(
                f,
                *admitted,
                &routed.deployment,
                routed.target.group,
                usage,
                routed.fallback,
            ),
            PartEnd::Failed(_) if halted_by_plugin => {
                self.zero_item(f, routed, *admitted, CallEnd::NoEvidence)
            }
            PartEnd::Failed(error) => self
                .zero_item(f, routed, *admitted, failed(error, &proven_zero))
                .map(|mut item| {
                    item.meta.error = Some(ErrorClass::Upstream(error.class));
                    item
                }),
            PartEnd::Skipped => self.zero_item(f, routed, *admitted, CallEnd::NotInvoked),
        });
        std::iter::once(Ok(root_item)).chain(part_items).collect()
    }

    /// Settles every operation of the attempt as unknown, for an attempt whose items cannot be
    /// built: nothing proves what the upstream did.
    async fn settle_unknown(
        &self,
        f: &Frozen<E>,
        routed: Routed<'_, E>,
        root: Admitted,
        parts: &[Admitted],
    ) {
        let items: Result<Vec<SettleItem>, AppError> = std::iter::once(&root)
            .chain(parts)
            .map(|admitted| self.zero_item(f, &routed, *admitted, CallEnd::NoEvidence))
            .collect();
        let settled = match items {
            Ok(items) => {
                settle_with_retries(
                    &*self.svc.admission,
                    self.svc.cfg.settle_retries,
                    routed.ticket,
                    items,
                    0,
                )
                .await
            }
            Err(error) => {
                self.svc.admission.abandon(routed.ticket).await;
                Err(error)
            }
        };
        if let Err(error) = settled {
            tracing::error!(event = "attempt_settlement_failed", %error);
        }
    }

    /// Writes the settlement of an attempt; a write that cannot be confirmed is logged and left
    /// to lease recovery, since the failure handling of the call must go on.
    async fn settle_parts(
        &self,
        ticket: crate::admission::Ticket,
        items: Vec<SettleItem>,
        tokens: u64,
    ) {
        if let Err(error) = settle_with_retries(
            &*self.svc.admission,
            self.svc.cfg.settle_retries,
            ticket,
            items,
            tokens,
        )
        .await
        {
            tracing::error!(event = "attempt_settlement_failed", %error);
        }
    }
    /// Runs an attempt as the parts of `ranges`: every operation is dispatched in one step, the
    /// parts are called a few at a time, and none is started once one has failed. A complete
    /// attempt is returned open, as a plain one is; a failed one is settled here. It may be
    /// tried again on another deployment only when no part of it succeeded, since a part that
    /// did would be billed twice.
    pub(super) async fn run_parts(
        &self,
        f: &Frozen<E>,
        ranges: Vec<Range<usize>>,
        routed: Routed<'_, E>,
        in_flight: InFlight,
    ) -> Result<AttemptEnd<E>, AppError> {
        let (root_key, part_keys) = keys_of(f.request_id, routed.attempt, ranges.len());
        let (root, parts) = match admitted_of(&routed.ticket, &root_key, &part_keys) {
            Ok(admitted) => admitted,
            Err(error) => {
                self.svc.admission.abandon(routed.ticket).await;
                return Err(error);
            }
        };
        let keys: Vec<OperationKey> = std::iter::once(root_key)
            .chain(part_keys.iter().copied())
            .collect();
        let mut routed = routed;
        if let Err(error) = self.svc.admission.dispatch(&mut routed.ticket, &keys).await {
            self.svc.admission.abandon(routed.ticket).await;
            return Err(error.into());
        }
        let dispatched = self.svc.clock.now();
        let root = Admitted {
            dispatched: Some(dispatched),
            ..root
        };
        let parts: Vec<Admitted> = parts
            .into_iter()
            .map(|part| Admitted {
                dispatched: Some(dispatched),
                ..part
            })
            .collect();
        let ran = self.call_parts(f, &routed, &ranges, in_flight).await;
        match self.part_items(f, &routed, root, &parts, &ran.ends, ran.plugin_halted) {
            Ok(items) => self.conclude(f, ranges, routed, root, items, ran).await,
            Err(error) => {
                self.settle_unknown(f, routed, root, &parts).await;
                Err(error)
            }
        }
    }

    /// Calls the parts and reports the attempt to the router.
    async fn call_parts(
        &self,
        f: &Frozen<E>,
        routed: &Routed<'_, E>,
        ranges: &[Range<usize>],
        in_flight: InFlight,
    ) -> Ran<E::Resp> {
        let started = Instant::now();
        let cancel = self.start_upstream(f, routed.stop);
        let halted = AtomicBool::new(false);
        let ends: Vec<PartEnd<E::Resp>> = stream::iter(
            ranges
                .iter()
                .cloned()
                .map(|range| self.call_part(f, routed, range, &cancel, &halted)),
        )
        .buffered(self.svc.cfg.part_concurrency.get())
        .collect()
        .await;
        let ran = Ran::of(ends, cancel.is_cancelled(), started.elapsed());
        self.report_attempt(
            f,
            routed.target,
            Some(in_flight),
            routed.probe,
            started.elapsed(),
            ran.tokens,
            ran.first_error.as_ref().map(|error| AttemptFailure {
                status: error.status,
                class: error.class,
            }),
        );
        ran
    }

    /// Notes what the billed parts of a call that is about to fail came to, for the request
    /// metrics.
    fn remember_spent(f: &Frozen<E>, items: &[SettleItem], usage: &Usage) {
        let cost = items.iter().fold(Decimal::ZERO, |sum, item| {
            sum.checked_add(item.cost.total.amount())
                .unwrap_or(Decimal::MAX)
        });
        let mut spent = f.spent.lock().unwrap_or_else(PoisonError::into_inner);
        spent.tokens_in = usage.input_uncached.saturating_add(usage.cache_read);
        spent.tokens_out = usage.output_text.saturating_add(usage.output_reasoning);
        spent.cost = cost;
        spent.extra_tokens = extra_tokens(usage);
    }

    /// Settles the attempt on its items and says how it ended.
    async fn conclude(
        &self,
        f: &Frozen<E>,
        ranges: Vec<Range<usize>>,
        routed: Routed<'_, E>,
        root: Admitted,
        items: Vec<SettleItem>,
        ran: Ran<E::Resp>,
    ) -> Result<AttemptEnd<E>, AppError> {
        let Some(error) = ran.first_error.clone() else {
            return self.succeeded(f, ranges, routed, root, items, ran).await;
        };
        let deployment = routed.deployment.id;
        Self::remember_spent(f, &items, &ran.usage);
        self.settle_parts(routed.ticket, items, ran.tokens).await;
        if ran.plugin_halted {
            return f.chain.await_during().await.map_or_else(
                |rejection| Err(plugin_error(rejection)),
                |()| Err(AppError::PluginAborted),
            );
        }
        if ran.any_done {
            return Err(AppError::Upstream(error));
        }
        Ok(AttemptEnd::Failed { error, deployment })
    }

    /// An attempt none of whose parts failed: the merged response, returned open, unless a part
    /// was never started (the client left) or the parts do not line up.
    async fn succeeded(
        &self,
        f: &Frozen<E>,
        ranges: Vec<Range<usize>>,
        routed: Routed<'_, E>,
        root: Admitted,
        items: Vec<SettleItem>,
        ran: Ran<E::Resp>,
    ) -> Result<AttemptEnd<E>, AppError> {
        let Ran {
            ends,
            tokens,
            usage,
            latency,
            ..
        } = ran;
        let Routed {
            target,
            deployment,
            prepared,
            ticket,
            path,
            fallback,
            ..
        } = routed;
        let done: Option<Vec<(Range<usize>, E::Resp)>> = ranges
            .into_iter()
            .zip(ends)
            .map(|(range, end)| match end {
                PartEnd::Done(response, _) => Some((range, response)),
                PartEnd::Failed(_) | PartEnd::Skipped => None,
            })
            .collect();
        let Some(parts) = done else {
            Self::remember_spent(f, &items, &usage);
            self.settle_parts(ticket, items, tokens).await;
            return Err(AppError::Cancelled);
        };
        let Some(response) = E::merge(parts) else {
            Self::remember_spent(f, &items, &usage);
            self.settle_parts(ticket, items, tokens).await;
            return Err(AppError::Upstream(malformed()));
        };
        Ok(AttemptEnd::Served(Served::Complete(Box::new(Success {
            resp: response,
            usage,
            ticket,
            admitted: root,
            served: target.group,
            deployment,
            family: prepared.family,
            path: path.to_vec(),
            fallback,
            upstream: latency,
            items: Some(items),
        }))))
    }
}

/// What the parts of one attempt came to.
struct Ran<R> {
    ends: Vec<PartEnd<R>>,
    /// A blocking plugin stopped the upstream while the parts ran.
    plugin_halted: bool,
    usage: Usage,
    tokens: u64,
    first_error: Option<UpstreamError>,
    any_done: bool,
    latency: Duration,
}

impl<R> Ran<R> {
    fn of(ends: Vec<PartEnd<R>>, plugin_halted: bool, latency: Duration) -> Ran<R> {
        let usage = total_usage(ends.iter().filter_map(|end| match end {
            PartEnd::Done(_, usage) => Some(usage),
            PartEnd::Failed(_) | PartEnd::Skipped => None,
        }));
        Ran {
            plugin_halted,
            latency,
            tokens: tokens_of(&usage),
            first_error: ends.iter().find_map(|end| match end {
                PartEnd::Failed(error) => Some(error.clone()),
                PartEnd::Done(..) | PartEnd::Skipped => None,
            }),
            any_done: ends.iter().any(|end| matches!(end, PartEnd::Done(..))),
            usage,
            ends,
        }
    }
}
