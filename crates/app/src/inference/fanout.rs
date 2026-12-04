//! The fan-out of a call whose request divides into parts (design §7.2, §8.7): a call whose
//! inputs outnumber what a deployment takes at once is admitted in one transaction with a root
//! operation (part 0, no upstream call) and one operation per part. Every part is called and
//! settled on its own; one failed part fails the whole request while the parts that succeeded
//! stay billed.

use std::collections::BTreeSet;
use std::num::NonZeroU32;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;
use futures_util::{StreamExt, stream};
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::admission::models::ResolvedModel;
use litellm_domain::billing::{CallEnd, ChargePolicy, Slot};
use litellm_domain::controls::RequestControls;
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::ids::{ModelGroupId, OperationId, RequestId};
use litellm_domain::usage::event::ErrorClass;
use litellm_domain::usage::{Usage, UsageSource};
use litellm_ports::billing::{OperationKey, SettleItem};
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    ClientHeaders, DeploymentView, ProviderId, StreamItem, UpstreamError,
};
use rust_decimal::Decimal;
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use super::CallEndpoint;
use super::attempt::{AttemptEnd, DriveState, Opened, Prepared, Served, Stop, Success};
use super::continuity::unwrap_request;
use super::embeddings::malformed;
use super::pipeline::{
    CallPipeline, Frozen, Source, charge_of_group, deployment_url, frozen_request, plugin_error,
};
use super::settle::{Admitted, extra_tokens, failed, settle_with_retries, tokens_of};
use super::stream::{LiveAttempt, PartState, PartsLive, UpstreamStream, sum_usage};
use super::{PartMerge, PartMergeFailed};
use crate::admission::{CallPlan, PlannedOp};
use crate::auth::Principal;
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;
use crate::router::{AttemptFailure, InFlight, RouteDecision, group_deployments};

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
            flags: None,
        });
        if caps.native.contains(E::PROTOCOL) {
            E::capacity(&caps, &row.params)
        } else {
            E::bridged_capacity()
        }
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
            let frozen = frozen_request::<E>(request, &value, tokens, f.frozen.priced_at);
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
        let bridge = match self.bridge_for(f, routed.target, &routed.prepared, &request) {
            Ok(bridge) => bridge,
            Err(_) => {
                halted.store(true, Ordering::SeqCst);
                return PartEnd::Failed(UpstreamError {
                    class: litellm_domain::router::UpstreamErrorClass::BadRequest,
                    status: None,
                    provider_code: None,
                    retry_after: None,
                    sent: false,
                });
            }
        };
        let outcome = self
            .call_upstream(
                f,
                routed.target,
                (&routed.prepared, bridge.as_ref()),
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

    async fn open_part(
        &self,
        f: &Frozen<E>,
        routed: &Routed<'_, E>,
        range: Range<usize>,
        cancel: &CancellationToken,
    ) -> Result<UpstreamStream<E::Chunk>, UpstreamError> {
        let request = E::part(&routed.prepared.request, range);
        let bridge = self
            .bridge_for(f, routed.target, &routed.prepared, &request)
            .map_err(|_| UpstreamError {
                class: litellm_domain::router::UpstreamErrorClass::BadRequest,
                status: None,
                provider_code: None,
                retry_after: None,
                sent: false,
            })?;
        let opened = self
            .call_upstream(
                f,
                routed.target,
                (&routed.prepared, bridge.as_ref()),
                request,
                routed.attempt,
                cancel,
            )
            .await?;
        match opened {
            Opened::Stream(stream) => Ok(stream),
            Opened::Complete(..) => Err(super::attempt::internal_failure()),
        }
    }

    /// Runs an attempt whose parts are streamed side by side (UD-36): every part is opened, the
    /// streams are merged in part order into the one the client reads, and each part settles on its
    /// own operation when the stream ends. A part that cannot be opened ends the attempt before
    /// anything is sent; it may be tried again only when no other part was opened.
    async fn stream_parts(
        &self,
        f: &Frozen<E>,
        ranges: Vec<Range<usize>>,
        routed: Routed<'_, E>,
        (root, parts): (Admitted, Vec<Admitted>),
        in_flight: InFlight,
    ) -> Result<AttemptEnd<E>, AppError> {
        let count = u32::try_from(parts.len()).unwrap_or(u32::MAX);
        let Some(merge) = E::part_merge(count, E::n(&f.req), self.svc.cfg.part_buffer.get()) else {
            return Err(AppError::Internal(
                "the endpoint cannot merge streamed parts",
            ));
        };
        let cancel = self.start_upstream(f, routed.stop);
        let started = Instant::now();
        let mut opened = Vec::with_capacity(ranges.len());
        for range in &ranges {
            match self.open_part(f, &routed, range.clone(), &cancel).await {
                Ok(stream) => opened.push(stream),
                Err(error) => {
                    cancel.cancel();
                    return self
                        .parts_not_opened(
                            f,
                            routed,
                            (root, &parts),
                            (opened.len(), error),
                            in_flight,
                        )
                        .await;
                }
            }
        }
        let state = Arc::new(Mutex::new(vec![PartState::default(); parts.len()]));
        let merged = merge_streams(opened, merge, Arc::clone(&state), E::generated_text);
        let seen = Arc::clone(&state);
        let live = LiveAttempt {
            ticket: routed.ticket,
            admitted: root,
            in_flight: Some(in_flight),
            mock: false,
            probe: routed.probe,
            deployment: routed.deployment,
            family: routed.prepared.family,
            path: routed.path.to_vec(),
            fallback: routed.fallback,
            started,
            upstream_cancel: cancel,
            parts: Some(PartsLive {
                admitted: parts,
                state,
            }),
        };
        let ended = self
            .stream_attempt(f, routed.target, merged, live, routed.stop.token)
            .await?;
        // A part that has already sent or reported something is billed: trying the attempt again on
        // another deployment would bill it twice, so the failure is the call's.
        let billed = seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .any(|part| part.usage.is_some() || !part.text.is_empty());
        match ended {
            AttemptEnd::Failed { error, .. } if billed => Err(AppError::Upstream(error)),
            other => Ok(other),
        }
    }

    /// Settles an attempt one of whose parts could not be opened: the parts opened before it have
    /// no evidence, it failed as the upstream said, the rest were never called.
    async fn parts_not_opened(
        &self,
        f: &Frozen<E>,
        routed: Routed<'_, E>,
        (root, parts): (Admitted, &[Admitted]),
        (opened, error): (usize, UpstreamError),
        in_flight: InFlight,
    ) -> Result<AttemptEnd<E>, AppError> {
        let proven_zero = self.proven_zero(&routed.deployment, routed.target.captured.as_deref());
        let items: Result<Vec<SettleItem>, AppError> =
            std::iter::once(self.zero_item(f, &routed, root, CallEnd::NotInvoked))
                .chain(parts.iter().enumerate().map(|(index, part)| {
                    match index.cmp(&opened) {
                        std::cmp::Ordering::Less => {
                            self.zero_item(f, &routed, *part, CallEnd::NoEvidence)
                        }
                        std::cmp::Ordering::Equal => self
                            .zero_item(f, &routed, *part, failed(&error, &proven_zero))
                            .map(|mut item| {
                                item.meta.error = Some(ErrorClass::Upstream(error.class));
                                item
                            }),
                        std::cmp::Ordering::Greater => {
                            self.zero_item(f, &routed, *part, CallEnd::NotInvoked)
                        }
                    }
                }))
                .collect();
        self.report_attempt(
            f,
            routed.target,
            Some(in_flight),
            routed.probe,
            Duration::ZERO,
            0,
            Some(AttemptFailure {
                status: error.status,
                class: error.class,
            }),
        );
        let deployment = routed.deployment.id;
        match items {
            Ok(items) => self.settle_parts(routed.ticket, items, 0).await,
            Err(failure) => {
                self.settle_unknown(f, routed, root, parts).await;
                return Err(failure);
            }
        }
        if opened > 0 {
            return Err(AppError::Upstream(error));
        }
        Ok(AttemptEnd::Failed { error, deployment })
    }

    /// The settlement item of an operation that ended without a usage of its own.
    fn zero_item(
        &self,
        f: &Frozen<E>,
        routed: &Routed<'_, E>,
        admitted: Admitted,
        end: CallEnd,
    ) -> Result<SettleItem, AppError> {
        self.end_item(
            f,
            routed.target,
            &routed.deployment,
            routed.fallback,
            admitted,
            end,
        )
    }

    /// The item of an operation of `target` that ended as `end` on `deployment` with no usage.
    pub(super) fn end_item(
        &self,
        f: &Frozen<E>,
        target: &ResolvedModel,
        deployment: &DeploymentRow,
        fallback: bool,
        admitted: Admitted,
        end: CallEnd,
    ) -> Result<SettleItem, AppError> {
        let pricing = self.pricing(f, admitted.event_at, deployment, target.captured.as_deref());
        let detail = super::settle::llm_detail(
            f.requested.group,
            target.group,
            deployment.id,
            &deployment.provider,
            target.captured.as_deref(),
            Usage::default(),
        );
        let mut item =
            crate::billing::settle_item_for_end(admitted.op, end, detail, &pricing.view())
                .map_err(|_| AppError::Internal("the part cannot be settled"))?;
        item.meta = self.event_meta(f, deployment, target.group, admitted, fallback);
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
        if let Err(error) = self
            .dispatch_attempt(f, &mut routed.ticket, &keys, routed.attempt)
            .await
        {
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
        if f.streaming && E::part_merge(1, 1, 1).is_some() {
            return self
                .stream_parts(f, ranges, routed, (root, parts), in_flight)
                .await;
        }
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

/// What the admission of a batch line needs of it.
#[derive(Debug, Clone)]
pub struct LineFacts {
    pub group: ModelGroupId,
    pub bound: UpperBound,
    /// The instant the line's bound was priced at; its operation records it.
    pub priced_at: jiff::Timestamp,
    pub unboundable: Option<Unboundable>,
    pub input: u64,
    pub max_output: u64,
    pub identities: RequestIdentities,
    /// How the line is charged: the line is routed after its admission, so it is metered only when
    /// every deployment of its group is covered by a subscription account (§8.23.20).
    pub charge: ChargePolicy,
}

/// The admitted operation a batch line runs under.
#[derive(Debug, Clone, Copy)]
pub struct LineOp {
    pub id: OperationId,
    pub key: OperationKey,
    pub event_at: jiff::Timestamp,
}

/// What a line answered, as the output file reports it.
#[derive(Debug, Clone)]
pub enum LineResult {
    Response { body: Value },
    Failed { status: u16, body: Value },
}

/// How a line ended: its answer, its settlement item and the tokens it used.
#[derive(Debug)]
pub struct LineEnd {
    pub result: LineResult,
    pub item: SettleItem,
    pub tokens: u64,
}

/// One request line of a batch frozen as the pipeline freezes a call: its model resolved for the
/// caller, its plugins run, its bound computed. A line either runs once or is given up once.
pub trait FrozenLine: Send + Sync {
    fn facts(&self) -> &LineFacts;

    /// Routes the line, calls the upstream once and builds the item that settles `op`. The line
    /// is carried to its end whatever the batch does meanwhile.
    fn run(self: Box<Self>, op: LineOp) -> BoxFuture<'static, Result<LineEnd, AppError>>;

    /// The item of a line that was never called.
    fn give_up(self: Box<Self>, op: LineOp) -> Result<SettleItem, AppError>;
}

/// The freezing of batch lines for one endpoint family.
pub trait BatchLinePort: Send + Sync {
    fn freeze_batch_line<'a>(
        &'a self,
        principal: Arc<Principal>,
        request_id: RequestId,
        body: Value,
    ) -> BoxFuture<'a, Result<Box<dyn FrozenLine>, AppError>>;
}

impl<E: CallEndpoint, A: ApiAuthentication + 'static> BatchLinePort for CallPipeline<E, A> {
    fn freeze_batch_line<'a>(
        &'a self,
        principal: Arc<Principal>,
        request_id: RequestId,
        body: Value,
    ) -> BoxFuture<'a, Result<Box<dyn FrozenLine>, AppError>> {
        Box::pin(async move {
            let pipeline = CallPipeline::<E, A>::with_shape(Arc::clone(&self.svc), self.shape);
            let frozen = pipeline.freeze_line(principal, request_id, body).await?;
            let facts = LineFacts {
                group: frozen.requested.group,
                bound: frozen.bound.clone(),
                priced_at: frozen.frozen.priced_at,
                unboundable: frozen.unboundable,
                input: frozen.input.uncached,
                max_output: frozen
                    .max_output
                    .saturating_mul(u64::from(E::n(&frozen.req))),
                identities: frozen.identities.clone(),
                charge: charge_of_group(&group_deployments(
                    &frozen.snapshot,
                    &frozen.principal,
                    frozen.requested.group,
                )),
            };
            Ok(Box::new(Line {
                pipeline,
                frozen,
                facts,
            }) as Box<dyn FrozenLine>)
        })
    }
}

struct Line<E: CallEndpoint, A: ApiAuthentication + 'static> {
    pipeline: CallPipeline<E, A>,
    frozen: Frozen<E>,
    facts: LineFacts,
}

fn refused(reason: &str) -> AppError {
    AppError::InvalidRequest {
        reason: reason.to_owned(),
    }
}

/// The body a client reads of a line that failed.
fn failure_body(error: &AppError) -> Value {
    serde_json::json!({
        "error": { "message": error.client_message(), "type": "gateway_error" }
    })
}

fn failure_status(error: &UpstreamError) -> u16 {
    error
        .status
        .filter(|status| (400..600).contains(status))
        .unwrap_or(502)
}

impl<E: CallEndpoint, A: ApiAuthentication + 'static> CallPipeline<E, A> {
    /// Freezes one line of a batch for `principal`. A line is judged as a call would be, and
    /// what a batch cannot run is refused here, before anything is reserved: a stream, a gateway
    /// control, a request that keeps state, and inputs that need more than one call.
    async fn freeze_line(
        &self,
        principal: Arc<Principal>,
        request_id: RequestId,
        body: Value,
    ) -> Result<Frozen<E>, AppError> {
        let mut body = body;
        if body.get("litellm").is_some() {
            return Err(refused("a batch line takes no gateway controls"));
        }
        let runs_in_background = body.get("background") == Some(&Value::Bool(true));
        let continues_state = ["conversation", "previous_response_id"]
            .iter()
            .any(|key| body.get(*key).is_some_and(|value| !value.is_null()));
        if runs_in_background || continues_state {
            return Err(refused(
                "a batch line cannot run in the background or continue stored state",
            ));
        }
        let provenance = unwrap_request(&*self.svc.sealer, principal.team, &mut body);
        let (frozen, _) = self
            .freeze(
                (
                    request_id,
                    &CancellationToken::new(),
                    ClientHeaders::default(),
                    None,
                    None,
                    &[],
                    None,
                ),
                Instant::now(),
                principal,
                Source::Json(body),
                RequestControls::default(),
                provenance.domain,
            )
            .await?;
        if frozen.smart.is_some() {
            return Err(refused("a batch line cannot name a smart router group"));
        }
        if frozen.streaming {
            return Err(refused("a batch line cannot stream"));
        }
        if frozen.meta.as_ref().is_some_and(|meta| {
            meta.persists() || meta.parent.is_some() || meta.background.is_some()
        }) {
            return Err(refused(
                "a batch line cannot keep or continue a stored response",
            ));
        }
        if !self.parts_for(&frozen, &frozen.requested).is_empty() {
            return Err(refused("a batch line has more inputs than one call takes"));
        }
        Ok(frozen)
    }

    fn line_deployment(&self, f: &Frozen<E>) -> Result<DeploymentRow, AppError> {
        group_deployments(&f.snapshot, &f.principal, f.requested.group)
            .into_iter()
            .next()
            .ok_or(AppError::ModelUnavailable {
                group: f.requested.group,
            })
    }

    fn unserved(
        &self,
        f: &Frozen<E>,
        admitted: Admitted,
        deployment: &DeploymentRow,
        end: CallEnd,
        error: &AppError,
    ) -> Result<LineEnd, AppError> {
        let item = self.end_item(f, &f.requested, deployment, false, admitted, end)?;
        let status = if error.is_client_fault() { 400 } else { 503 };
        Ok(LineEnd {
            result: LineResult::Failed {
                status,
                body: failure_body(error),
            },
            item,
            tokens: 0,
        })
    }

    async fn run_line(&self, f: Frozen<E>, op: LineOp) -> Result<LineEnd, AppError> {
        let mut f = f;
        let now = Instant::now();
        f.started = now;
        f.deadline = now + Duration::from_millis(f.policy.budget_ms);
        let admitted = Admitted {
            op: op.id,
            key: op.key,
            event_at: op.event_at,
            dispatched: None,
            first_token: None,
        };
        let target = f.requested.clone();
        let mut state = DriveState::routing_only(target.group);
        let mut excluded = BTreeSet::new();
        let decision = match self
            .route_open(&f, &target, &mut state, &mut excluded, None)
            .await
        {
            Ok(decision) => decision,
            Err(error) => {
                let deployment = self.line_deployment(&f)?;
                return self.unserved(
                    &f,
                    admitted,
                    &deployment,
                    CallEnd::NotInvoked,
                    &AppError::Routing(error),
                );
            }
        };
        let RouteDecision {
            deployment,
            probe,
            continuity_stripped,
            in_flight,
            ..
        } = decision;
        let prepared = match self
            .prepare(&f, &target, &deployment, continuity_stripped, None)
            .await
        {
            Ok(prepared) => prepared,
            Err(error) => {
                return self.unserved(&f, admitted, &deployment, CallEnd::NotInvoked, &error);
            }
        };
        let started = Instant::now();
        let outcome = self
            .call_upstream(
                &f,
                &target,
                (&prepared, prepared.bridge.as_ref()),
                prepared.request.clone(),
                0,
                &CancellationToken::new(),
            )
            .await;
        let latency = started.elapsed();
        let tokens = outcome.as_ref().map_or(0, |opened| match opened {
            Opened::Complete(_, usage) => tokens_of(usage),
            Opened::Stream(_) => 0,
        });
        let failure = outcome.as_ref().err().map(|error| AttemptFailure {
            status: error.status,
            class: error.class,
        });
        self.report_attempt(
            &f,
            &target,
            Some(in_flight),
            probe,
            latency,
            tokens,
            failure,
        );
        match outcome {
            Ok(Opened::Complete(response, usage)) => {
                let item =
                    self.completion_item(&f, admitted, &deployment, target.group, &usage, false)?;
                let body = serde_json::to_value(&response)
                    .map_err(|_| AppError::Internal("a line's response cannot be encoded"))?;
                Ok(LineEnd {
                    result: LineResult::Response { body },
                    item,
                    tokens,
                })
            }
            Ok(Opened::Stream(_)) => self.unserved(
                &f,
                admitted,
                &deployment,
                CallEnd::NoEvidence,
                &AppError::Internal("an upstream streamed to a batch line"),
            ),
            Err(error) => {
                let proven_zero = self.proven_zero(&deployment, target.captured.as_deref());
                let item = self.end_item(
                    &f,
                    &target,
                    &deployment,
                    false,
                    admitted,
                    failed(&error, &proven_zero),
                )?;
                Ok(LineEnd {
                    result: LineResult::Failed {
                        status: failure_status(&error),
                        body: failure_body(&AppError::Upstream(error)),
                    },
                    item,
                    tokens: 0,
                })
            }
        }
    }
}

impl<E: CallEndpoint, A: ApiAuthentication + 'static> FrozenLine for Line<E, A> {
    fn facts(&self) -> &LineFacts {
        &self.facts
    }

    fn run(self: Box<Self>, op: LineOp) -> BoxFuture<'static, Result<LineEnd, AppError>> {
        Box::pin(async move {
            let Line {
                pipeline, frozen, ..
            } = *self;
            pipeline.run_line(frozen, op).await
        })
    }

    fn give_up(self: Box<Self>, op: LineOp) -> Result<SettleItem, AppError> {
        let deployment = self.pipeline.line_deployment(&self.frozen)?;
        let admitted = Admitted {
            op: op.id,
            key: op.key,
            event_at: op.event_at,
            dispatched: None,
            first_token: None,
        };
        self.pipeline.end_item(
            &self.frozen,
            &self.frozen.requested,
            &deployment,
            false,
            admitted,
            CallEnd::NotInvoked,
        )
    }
}

/// The error of a stream that ended because a part ran too far ahead of the one being read.
fn buffer_exceeded() -> UpstreamError {
    UpstreamError {
        class: litellm_domain::router::UpstreamErrorClass::Server,
        status: None,
        provider_code: Some("fan_out_buffer_exceeded".to_owned()),
        retry_after: None,
        sent: true,
    }
}

/// The streams of the parts of one call as the one stream the client reads: the chunks go through
/// `merge` in part order, what each part reports and sends is noted in `state` for its own
/// settlement, and the usage of the whole is the closing item when every part reported its own. A
/// part that fails ends the merged stream with its error; so does a part that runs too far ahead.
fn merge_streams<C: Send + 'static>(
    sources: Vec<UpstreamStream<C>>,
    merge: Box<dyn PartMerge<C>>,
    state: Arc<Mutex<Vec<PartState>>>,
    text_of: fn(&C, &mut String),
) -> UpstreamStream<C> {
    let open = sources.len();
    let tagged = sources.into_iter().enumerate().map(|(index, source)| {
        let part = u32::try_from(index).unwrap_or(u32::MAX);
        source
            .map(move |item| (part, Some(item)))
            .chain(stream::once(std::future::ready((part, None))))
            .boxed()
    });
    stream::select_all(tagged)
        .scan(
            (merge, open, false),
            move |(merge, open, done), (part, item)| {
                if *done {
                    return std::future::ready(None);
                }
                let slot = usize::try_from(part).unwrap_or(usize::MAX);
                let mut out: Vec<Result<StreamItem<C>, UpstreamError>> = Vec::new();
                let mut shown = state.lock().unwrap_or_else(PoisonError::into_inner);
                match item {
                    Some(Ok(StreamItem::Event(chunk))) => {
                        if let Some(own) = shown.get_mut(slot) {
                            text_of(&chunk, &mut own.text);
                        }
                        match merge.push(part, chunk) {
                            Ok(chunks) => {
                                out.extend(chunks.into_iter().map(|c| Ok(StreamItem::Event(c))))
                            }
                            Err(PartMergeFailed) => {
                                *done = true;
                                out.push(Err(buffer_exceeded()));
                            }
                        }
                    }
                    Some(Ok(StreamItem::Usage(usage))) => {
                        if let Some(own) = shown.get_mut(slot) {
                            own.usage = Some(usage);
                        }
                    }
                    Some(Err(error)) => {
                        *done = true;
                        out.push(Err(error));
                    }
                    None => {
                        match merge.end(part) {
                            Ok(chunks) => {
                                out.extend(chunks.into_iter().map(|c| Ok(StreamItem::Event(c))))
                            }
                            Err(PartMergeFailed) => {
                                *done = true;
                                out.push(Err(buffer_exceeded()));
                            }
                        }
                        *open = open.saturating_sub(1);
                        if *open == 0 && !*done {
                            out.extend(merge.finish().map(|c| Ok(StreamItem::Event(c))));
                            let total = shown
                                .iter()
                                .map(|part| part.usage.as_ref())
                                .try_fold(Usage::default(), |sum, usage| {
                                    usage.map(|usage| sum_usage(&sum, usage))
                                });
                            out.extend(total.map(|usage| Ok(StreamItem::Usage(usage))));
                        }
                    }
                }
                std::future::ready(Some(out))
            },
        )
        .flat_map(stream::iter)
        .boxed()
}
