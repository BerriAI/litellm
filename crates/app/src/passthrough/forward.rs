//! The ledger side of a passthrough call and the stream that carries the upstream body to the
//! client: the call settles when the body has ended, was cut, or the client went away.

use std::io;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll, ready};

use bytes::Bytes;
use futures_util::Stream;
use futures_util::StreamExt;
use futures_util::future::Future;
use futures_util::stream::BoxStream;
use litellm_domain::billing::{BillingEvent, PartialReason, SettlementBasis};
use litellm_domain::cost::apply::{CostBreakdown, CostLine};
use litellm_domain::cost::meter::{InputUnit, Meter};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::ids::PassthroughEndpointId;
use litellm_domain::money::{Money, Quantity, UnitPrice};
use litellm_domain::resource::TargetRef;
use litellm_domain::usage::detail::{EndpointFamily, UsageDetail};
use litellm_domain::usage::{Usage, UsageSource};
use litellm_ports::billing::{AdmittedOp, EventMeta, SettleItem};
use litellm_ports::passthrough::UpstreamFault;
use tokio::task::JoinHandle;
use tokio_util::task::TaskTracker;

use crate::admission::Ticket;
use crate::inference::{CallAdmission, settle_with_retries};

const PROVIDER_LABEL: &str = "passthrough";

/// What a call that was served is charged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Charge {
    /// The endpoint's `cost_per_request`.
    Flat(Money),
    /// What the upstream reported for the request.
    Reported(Money),
}

impl Charge {
    fn amount(self) -> Money {
        match self {
            Charge::Flat(amount) | Charge::Reported(amount) => amount,
        }
    }
}

/// How the exchange ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum End {
    /// The response was delivered with a success status.
    Completed,
    /// The upstream answered with an error status.
    UpstreamError,
    /// Nothing was sent.
    NotInvoked,
    /// A request may have reached the upstream and nothing is known of it.
    Unknown,
    /// The body was cut after this many bytes went to the client.
    Cut(PartialReason, u64),
}

/// The admitted operation of one call and what its settlement needs.
pub(super) struct Ledger {
    pub(super) admission: Arc<dyn CallAdmission>,
    pub(super) ticket: Ticket,
    pub(super) op: AdmittedOp,
    pub(super) version: PriceVersion,
    pub(super) endpoint: PassthroughEndpointId,
    pub(super) retries: u32,
}

fn usage(source: UsageSource, requests: u64) -> Usage {
    Usage {
        requests,
        usage_source: source,
        ..Usage::default()
    }
}

fn cost_of(version: PriceVersion, amount: Money) -> CostBreakdown {
    let lines = UnitPrice::new(amount.amount())
        .ok()
        .filter(|_| amount != Money::ZERO)
        .map(|unit_price| CostLine {
            meter: Meter::Input(InputUnit::Request),
            quantity: Quantity::from_u64(1),
            unit_price,
            amount,
        })
        .into_iter()
        .collect();
    CostBreakdown {
        total: amount,
        lines,
        price_missing: Default::default(),
        price_tier_fallback: Default::default(),
        price_version: version,
    }
}

impl Ledger {
    fn item(&self, end: End, charge: Charge) -> SettleItem {
        let (event, source, requests, amount, evidence) = match (end, charge) {
            (End::Completed, Charge::Flat(amount)) => (
                BillingEvent::Settle {
                    basis: SettlementBasis::ContractEstimated,
                },
                UsageSource::Estimated,
                1,
                amount,
                None,
            ),
            (End::Completed | End::UpstreamError, Charge::Reported(amount)) => (
                BillingEvent::Settle {
                    basis: SettlementBasis::Authoritative,
                },
                UsageSource::Upstream,
                1,
                amount,
                None,
            ),
            (End::UpstreamError, Charge::Flat(_)) => (
                BillingEvent::Settle {
                    basis: SettlementBasis::ProvenZero,
                },
                UsageSource::Estimated,
                0,
                Money::ZERO,
                None,
            ),
            (End::NotInvoked, _) => (
                BillingEvent::SettleNotInvoked,
                UsageSource::Estimated,
                0,
                Money::ZERO,
                None,
            ),
            (End::Unknown, charge) => (
                BillingEvent::Settle {
                    basis: SettlementBasis::Unknown,
                },
                UsageSource::Estimated,
                1,
                charge.amount(),
                None,
            ),
            (End::Cut(reason, forwarded), charge) => (
                BillingEvent::Settle {
                    basis: SettlementBasis::PartialEvidence,
                },
                UsageSource::Estimated,
                1,
                charge.amount(),
                serde_json::to_value(serde_json::json!({
                    "forwarded_bytes": forwarded,
                    "reason": reason,
                }))
                .ok(),
            ),
        };
        SettleItem {
            op: self.op.id,
            event,
            usage_detail: UsageDetail::Service {
                family: EndpointFamily::Passthrough,
                target: TargetRef::Passthrough(self.endpoint),
                deployment: None,
                provider: PROVIDER_LABEL.to_owned(),
                usage: usage(source, requests),
            },
            cost: cost_of(self.version, amount),
            evidence,
            meta: EventMeta::default(),
        }
    }

    /// Settles the operation; a failure is logged, the reconciliation of the ledger owns what is
    /// left of it.
    pub(super) async fn settle(self, end: End, charge: Charge) {
        let item = self.item(end, charge);
        let result = settle_with_retries(
            &*self.admission,
            self.retries,
            self.ticket,
            vec![item],
            0,
        )
        .await;
        if let Err(error) = result {
            tracing::error!(event = "passthrough_settlement_failed", endpoint = %self.endpoint, %error);
        }
    }
}

/// The upstream body on its way to the client. It ends after the settlement has run, so a client
/// that read to the end knows the call is in the ledger; a client that leaves earlier cuts the
/// call, which settles on its own task.
pub(super) struct Forward {
    body: Option<BoxStream<'static, Result<Bytes, UpstreamFault>>>,
    settling: Option<JoinHandle<()>>,
    ledger: Option<Ledger>,
    charge: Charge,
    error_status: bool,
    forwarded: u64,
    failure: Option<io::Error>,
    tasks: TaskTracker,
}

impl Forward {
    pub(super) fn new(
        body: BoxStream<'static, Result<Bytes, UpstreamFault>>,
        ledger: Option<Ledger>,
        charge: Charge,
        error_status: bool,
        tasks: TaskTracker,
    ) -> Forward {
        Forward {
            body: Some(body),
            settling: None,
            ledger,
            charge,
            error_status,
            forwarded: 0,
            failure: None,
            tasks,
        }
    }

    fn cut(&self, reason: PartialReason) -> End {
        if self.error_status {
            End::UpstreamError
        } else {
            End::Cut(reason, self.forwarded)
        }
    }

    fn finish(&mut self, end: End) {
        self.body = None;
        if let Some(ledger) = self.ledger.take() {
            self.settling = Some(self.tasks.spawn(ledger.settle(end, self.charge)));
        }
    }
}

impl Stream for Forward {
    type Item = Result<Bytes, io::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = &mut *self;
        loop {
            if let Some(handle) = this.settling.as_mut() {
                let _ = ready!(Pin::new(handle).poll(cx));
                this.settling = None;
                return Poll::Ready(this.failure.take().map(Err));
            }
            let Some(body) = this.body.as_mut() else {
                return Poll::Ready(this.failure.take().map(Err));
            };
            match ready!(body.poll_next_unpin(cx)) {
                Some(Ok(chunk)) => {
                    this.forwarded = this.forwarded.saturating_add(chunk.len() as u64);
                    return Poll::Ready(Some(Ok(chunk)));
                }
                Some(Err(fault)) => {
                    tracing::warn!(event = "passthrough_body_cut", kind = ?fault.kind);
                    this.failure = Some(io::Error::other("the upstream body failed"));
                    let end = this.cut(PartialReason::StreamInterrupted);
                    this.finish(end);
                }
                None => {
                    let end = if this.error_status {
                        End::UpstreamError
                    } else {
                        End::Completed
                    };
                    this.finish(end);
                }
            }
        }
    }
}

impl Drop for Forward {
    fn drop(&mut self) {
        let Some(ledger) = self.ledger.take() else {
            return;
        };
        let end = self.cut(PartialReason::ClientCancelled);
        let charge = self.charge;
        if tokio::runtime::Handle::try_current().is_ok() {
            self.tasks.spawn(ledger.settle(end, charge));
        }
    }
}
