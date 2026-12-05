//! Charging a passthrough call by what the upstream says it used (design §8.18.9). A parser of
//! the domain reads the response; this module prices what it found and decides what is billed
//! when it found nothing. Parsing is an allow-list: a response that is not of a known shape is
//! billed at the endpoint's declared upper bound with the reason recorded, never at zero.

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use litellm_domain::cost::apply::{PricingContext, apply};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::money::Money;
use litellm_domain::passthrough::route::HttpMethod;
use litellm_domain::passthrough::usage::{
    Exchange, Facts, Handler, JsonUsageSpec, MAX_BODY_BYTES, ParseResult, Pricing, SseUsage,
    Unparsed, UsageParser, parser,
};
use litellm_domain::usage::{Usage, UsageSource};
use rust_decimal::Decimal;
use serde_json::json;
use url::Url;

use super::forward::{Charge, Declared, Metered};
use litellm_domain::ids::{DeploymentId, ModelGroupId};

use crate::auth::Principal;
use crate::config::{Snapshot, SnapshotHandle};
use crate::router::group_deployments;

/// How long the provider has to finish a batch a passthrough announced.
pub(super) const BATCH_WINDOW: Duration = Duration::from_secs(24 * 3600);

const JSONPATH_PROVIDER: &str = "passthrough";

/// How an endpoint's responses are read for usage.
#[derive(Debug, Clone)]
pub enum UsageSpec {
    None,
    /// A provider's own response shapes (a built-in provider route).
    Provider(Handler),
    /// Fields the operator named with JSONPath expressions (a configured endpoint).
    Jsonpath(Arc<JsonUsageSpec>),
}

impl UsageSpec {
    /// Whether responses are billed by what they say, so that the cost is only known to be
    /// bounded when the endpoint declares a maximum.
    pub fn declared(&self) -> bool {
        !matches!(self, UsageSpec::None)
    }
}

/// The request side of an exchange, kept for the parsers.
pub(super) struct Sent {
    method: HttpMethod,
    path: String,
    query: Option<String>,
    headers: Vec<(String, String)>,
    body: Captured,
}

/// The request body as the parsers see it: kept whole, or dropped because it was larger than
/// the parse buffer. One decision makes both, so the bytes and the flag cannot disagree.
enum Captured {
    Kept(Bytes),
    Dropped,
}

impl Sent {
    pub(super) fn new(
        method: HttpMethod,
        url: &Url,
        headers: &[(String, String)],
        body: &Bytes,
    ) -> Sent {
        Sent {
            method,
            path: url.path().to_owned(),
            query: url.query().map(str::to_owned),
            headers: headers.to_vec(),
            body: if body.len() <= MAX_BODY_BYTES {
                Captured::Kept(body.clone())
            } else {
                Captured::Dropped
            },
        }
    }

    pub(super) fn exchange(&self, status: u16) -> Exchange<'_> {
        let (request_body, request_truncated) = match &self.body {
            Captured::Kept(bytes) => (bytes.as_ref(), false),
            Captured::Dropped => (&[][..], true),
        };
        Exchange {
            method: self.method,
            path: &self.path,
            query: self.query.as_deref(),
            request_headers: &self.headers,
            request_body,
            request_truncated,
            status,
        }
    }
}

/// Prices parsed facts under the price version the call was admitted with.
pub(super) struct Rater {
    snapshot: SnapshotHandle,
    version: PriceVersion,
    at: jiff::Timestamp,
    /// The instant the admission priced the call at, which the cost adjustment is resolved at.
    priced_at: jiff::Timestamp,
    provider: &'static str,
    /// The model a response that names none, or one the catalog does not price, is priced under:
    /// the upstream model of a cloud provider route's deployment, which the admission found priced.
    fallback: Option<String>,
    bound: Money,
    max: Option<Decimal>,
}

impl Rater {
    pub(super) fn new(
        snapshot: SnapshotHandle,
        version: PriceVersion,
        op: &litellm_ports::billing::AdmittedOp,
        spec: &UsageSpec,
        bound: Decimal,
        max: Option<Decimal>,
        fallback: Option<&str>,
    ) -> Rater {
        let provider = match spec {
            UsageSpec::Provider(handler) => handler.catalog_provider(),
            UsageSpec::None | UsageSpec::Jsonpath(_) => JSONPATH_PROVIDER,
        };
        Rater {
            snapshot,
            version,
            at: op.event_at,
            priced_at: op.pricing_instant(),
            provider,
            fallback: fallback.map(str::to_owned),
            bound: Money::new(bound),
            max,
        }
    }

    /// The charge of a call whose usage is not known: the declared upper bound, with `evidence`
    /// saying why.
    pub(super) fn declared(&self, evidence: serde_json::Value) -> Charge {
        Charge::Declared(Declared {
            amount: self.bound,
            evidence,
        })
    }

    pub(super) fn charge(&self, result: ParseResult) -> Charge {
        match result {
            ParseResult::Authoritative(facts) => self.facts(facts, true),
            ParseResult::Derived(facts) => self.facts(facts, false),
            ParseResult::Unparseable(reason) => {
                tracing::warn!(event = "passthrough_usage_unparsed", reason = reason.name());
                self.declared(json!({ "usage_parse": "unparsed", "reason": reason.name() }))
            }
        }
    }

    fn facts(&self, facts: Facts, upstream: bool) -> Charge {
        let Facts {
            model,
            mut usage,
            reported_cost,
            pricing,
        } = facts;
        usage.usage_source = if upstream {
            UsageSource::Upstream
        } else {
            UsageSource::Estimated
        };
        if let Some(reported) = reported_cost {
            return self.metered("reported_cost", reported, usage, None, upstream);
        }
        match pricing {
            Pricing::Free => self.metered("free", Decimal::ZERO, usage, None, upstream),
            Pricing::Unrated { unit, quantity } => self.declared(json!({
                "usage_parse": "unrated",
                "unit": unit,
                "quantity": quantity.to_string(),
            })),
            Pricing::Catalog => self.catalog(model, usage, upstream),
        }
    }

    fn catalog(&self, model: Option<String>, usage: Usage, upstream: bool) -> Charge {
        let unpriced = |reason: &str, model: Option<&str>| {
            self.declared(json!({ "usage_parse": "unpriced", "reason": reason, "model": model }))
        };
        let snapshot = self.snapshot.load();
        let current = snapshot
            .global
            .active_catalog
            .as_ref()
            .is_some_and(|meta| meta.id == self.version.catalog);
        let priced = |model: &str| {
            current
                .then(|| {
                    let markup = snapshot.adjustment_for(self.provider, None, self.priced_at);
                    snapshot.entry_for(None, self.provider, model, markup)
                })
                .flatten()
                .map(|entry| (model.to_owned(), entry))
        };
        let found = model
            .as_deref()
            .and_then(priced)
            .or_else(|| self.fallback.as_deref().and_then(priced));
        let Some((model, entry)) = found else {
            return match model {
                None => unpriced("model_unknown", None),
                Some(model) => unpriced("model_not_in_catalog", Some(&model)),
            };
        };
        let ctx = PricingContext {
            at: self.at,
            explicit_cache: false,
            price_version: self.version,
        };
        match apply(
            &entry.lowered.prices,
            &entry.lowered.adjustments,
            &usage,
            &ctx,
        ) {
            Ok(breakdown) if breakdown.is_complete() => {
                let total = breakdown.total.amount();
                self.metered("parsed", total, usage, Some(breakdown), upstream)
            }
            _ => unpriced("meter_without_price", Some(&model)),
        }
    }

    /// A charge of `amount`, capped at the endpoint's declared maximum: a parser that reports
    /// more than the endpoint says a request can cost is not believed beyond that.
    fn metered(
        &self,
        parse: &'static str,
        amount: Decimal,
        usage: Usage,
        breakdown: Option<litellm_domain::cost::apply::CostBreakdown>,
        upstream: bool,
    ) -> Charge {
        let over = self.max.filter(|max| amount > *max);
        let note = match over {
            Some(_) => json!({ "usage_parse": parse, "capped_from": amount.to_string() }),
            None => json!({ "usage_parse": parse }),
        };
        let (amount, breakdown) = match over {
            Some(max) => (max, None),
            None => (amount, breakdown),
        };
        Charge::Metered(Box::new(Metered {
            amount: Money::new(amount),
            usage,
            breakdown,
            upstream,
            note,
        }))
    }
}

enum Source {
    Provider(&'static dyn UsageParser),
    Jsonpath(Arc<JsonUsageSpec>),
}

enum Mode {
    Buffer { body: Vec<u8>, overflow: bool },
    Sse(SseUsage),
    Unsupported,
}

/// Reads the response body on its way to the client and turns it into the call's charge.
pub(super) struct Tap {
    source: Source,
    sent: Sent,
    status: u16,
    mode: Mode,
    rater: Rater,
}

impl Tap {
    /// A tap for a response of `spec`'s endpoint, or `None` when the endpoint's parser does not
    /// bill this exchange by its body.
    pub(super) fn open(
        spec: &UsageSpec,
        sent: Sent,
        status: u16,
        event_stream: bool,
        rater: Rater,
    ) -> Option<Tap> {
        let source = match spec {
            UsageSpec::None => return None,
            UsageSpec::Provider(handler) => {
                let parser = parser(*handler);
                if !parser.applies(&sent.exchange(status)) {
                    return None;
                }
                Source::Provider(parser)
            }
            UsageSpec::Jsonpath(spec) => Source::Jsonpath(Arc::clone(spec)),
        };
        let mode = match (&source, event_stream) {
            (Source::Provider(parser), true) => {
                Mode::Sse(SseUsage::new(parser.stream(&sent.exchange(status))))
            }
            (Source::Jsonpath(_), true) => Mode::Unsupported,
            (_, false) => Mode::Buffer {
                body: Vec::new(),
                overflow: false,
            },
        };
        Some(Tap {
            source,
            sent,
            status,
            mode,
            rater,
        })
    }

    pub(super) fn push(&mut self, chunk: &[u8]) {
        match &mut self.mode {
            Mode::Buffer { body, overflow } => {
                if *overflow {
                    return;
                }
                if body.len().saturating_add(chunk.len()) > MAX_BODY_BYTES {
                    *overflow = true;
                    body.clear();
                } else {
                    body.extend_from_slice(chunk);
                }
            }
            Mode::Sse(frames) => frames.push(chunk),
            Mode::Unsupported => {}
        }
    }

    /// The charge of a body that ended.
    pub(super) fn finish(self) -> Charge {
        let Tap {
            source,
            sent,
            status,
            mode,
            rater,
        } = self;
        let result = match mode {
            Mode::Buffer { overflow: true, .. } => ParseResult::Unparseable(Unparsed::TooLarge),
            Mode::Buffer { body, .. } => match &source {
                Source::Provider(parser) => parser.parse(&sent.exchange(status), &body),
                Source::Jsonpath(spec) => spec.parse(&body),
            },
            Mode::Sse(frames) => frames.finish(),
            Mode::Unsupported => ParseResult::Unparseable(Unparsed::UnknownShape),
        };
        rater.charge(result)
    }

    /// The charge of a body that was cut: the declared bound, with what the frames said so far
    /// as evidence.
    pub(super) fn cut(self) -> Charge {
        let partial = match &self.mode {
            Mode::Sse(frames) => frames
                .partial()
                .and_then(|usage| serde_json::to_value(usage).ok()),
            Mode::Buffer { .. } | Mode::Unsupported => None,
        };
        self.rater
            .declared(json!({ "usage_parse": "cut", "partial_usage": partial }))
    }
}

/// The model groups the caller may use that hold `deployment`: where a batch created on it is
/// placed. None means the caller has no access to the deployment, and no batch is created.
pub(super) fn placement_of(
    snapshot: &Snapshot,
    principal: &Principal,
    deployment: DeploymentId,
) -> Vec<ModelGroupId> {
    let org_groups = snapshot
        .orgs
        .get(&principal.org)
        .into_iter()
        .flat_map(|org| org.model_groups.iter());
    snapshot
        .global
        .model_groups
        .iter()
        .chain(org_groups)
        .map(|group| group.id)
        .filter(|group| {
            group_deployments(snapshot, principal, *group)
                .iter()
                .any(|row| row.id == deployment)
        })
        .collect()
}
