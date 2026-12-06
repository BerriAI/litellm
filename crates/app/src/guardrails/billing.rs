//! The checks of the guardrails that cost money, as attached operations (§8.20.5, §8.18.8). Step 2
//! reserves each one with the main call, in the same admission transaction, at the units its input
//! can come to. Once the request is admitted the pipeline runs the `pre_call` ones in slot order;
//! the `during_call` and `post_call` ones run in the plugin chain and state what they cost, which
//! [`GuardrailAttached::settle`] turns into their settlement. Each settles with the main call, so a
//! blocked request still pays for the checks that ran. A guardrail that does not cost money is an
//! ordinary plugin.

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_domain::billing::{AttachedRole, CallEnd, ChargePolicy};
use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::bound::{
    BilledUnits, BoundInputs, BoundUnit, PRICE_MISSING, Unboundable, UpperBound, price_upper_bound,
    require_prices, unit_upper_bound,
};
use litellm_domain::cost::meter::Meter;
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::guardrails::Mode;
use litellm_domain::money::{Money, Quantity};
use litellm_domain::resource::{ResourceRef, TargetRef};
use litellm_domain::usage::detail::{EndpointFamily, UsageDetail};
use litellm_domain::usage::{GuardrailUnitName, ServiceUnit, Usage};
use litellm_ports::guardrail::{Metering, UnitBasis, UnitRule};
use litellm_ports::plugin::{PluginSettlement, VendorCall};

use crate::plugins::{Hook, SettlementLog};

use super::binder::MeteredGuardrail;
use super::plugin::plugin_id;
use crate::admission::AdmissionFailure;
use crate::config::Snapshot;
use crate::error::AppError;
use crate::inference::{
    AttachedCall, AttachedDraft, AttachedItem, AttachedPlan, AttachedRun, AttachedRuntime, Phase,
    PricedAs,
};

const UNPRICED: Unboundable = Unboundable {
    unit: "guardrail",
    reason: PRICE_MISSING,
};

pub struct GuardrailAttached {
    output_chars_per_token: u64,
}

impl GuardrailAttached {
    /// `output_chars_per_token` is the most characters one output token of a response is assumed to
    /// carry when a check of the response is bounded from the output token cap.
    pub fn new(output_chars_per_token: u64) -> GuardrailAttached {
        GuardrailAttached {
            output_chars_per_token,
        }
    }

    fn usage_bound(
        &self,
        call: &AttachedCall<'_>,
        metering: &Metering,
        chars: u64,
        images: u64,
    ) -> Result<UpperBound, Unboundable> {
        priced_bound(
            call.snapshot,
            (call.price, call.priced_at),
            metering,
            (chars, images),
        )
    }

    fn draft(
        &self,
        call: &AttachedCall<'_>,
        guard: &MeteredGuardrail<'_>,
        mode: Mode,
    ) -> Result<AttachedDraft, AppError> {
        let (chars, images) = match mode {
            Mode::PostCall => (
                guard
                    .plugin
                    .capped_chars(call.max_output.saturating_mul(self.output_chars_per_token)),
                0,
            ),
            _ => guard.plugin.inspected_size(call.request),
        };
        let bound = self
            .usage_bound(call, guard.metering, chars, images)
            .map_err(|reason| AppError::Admission(AdmissionFailure::Unboundable(reason)))?;
        let (role, phase) = match mode {
            Mode::DuringCall => (AttachedRole::GuardrailDuring, Phase::During),
            Mode::PostCall => (AttachedRole::GuardrailPost, Phase::Post),
            _ => (AttachedRole::GuardrailPre, Phase::Pre),
        };
        Ok(AttachedDraft {
            role,
            resource: ResourceRef::Guardrail(guard.plugin.guardrail()),
            bound,
            charge: if guard.metering.in_spend {
                ChargePolicy::Billable
            } else {
                ChargePolicy::MeteredOnly
            },
            phase,
        })
    }
}

/// The most a check of `chars` characters and `images` images can cost under the catalog
/// (`at` is when it is priced), or why that cannot be bounded.
pub(super) fn priced_bound(
    snapshot: &Snapshot,
    (price, at): (PriceVersion, Timestamp),
    metering: &Metering,
    (chars, images): (u64, u64),
) -> Result<UpperBound, Unboundable> {
    if metering.units.is_empty() {
        return Ok(UpperBound {
            amount: Money::ZERO,
            units: Default::default(),
            price_version: price,
        });
    }
    let ctx = PricingContext {
        at,
        explicit_cache: false,
        price_version: price,
    };
    // Price presence first (ruling 118): every unit the driver bills has a rate before any
    // quantity is bounded, so an unpriced unit is never masked by a quantity reason.
    let (prices, adjustments) = priced_as(metering).rates(snapshot, at).ok_or(UNPRICED)?;
    let billed = metering
        .units
        .iter()
        .fold(BilledUnits::of(&Usage::default()), |billed, rule| {
            billed.service(service_unit(&rule.unit))
        });
    require_prices(&prices, &adjustments, &billed, &ctx)?;
    let usage = Usage {
        service: metering
            .units
            .iter()
            .map(|rule| Ok((service_unit(&rule.unit), rule_bound(rule, chars, images)?)))
            .collect::<Result<_, Unboundable>>()?,
        ..Usage::default()
    };
    price_upper_bound(&prices, &adjustments, &usage, &ctx)
}

/// The catalog entry, and the instance's own unit prices over it, a check is priced by.
pub(super) fn priced_as(metering: &Metering) -> PricedAs {
    PricedAs {
        provider: metering.provider.clone(),
        model: metering.model.clone(),
        unit_prices: metering.unit_prices.clone(),
    }
}

fn service_unit(unit: &GuardrailUnitName) -> ServiceUnit {
    ServiceUnit::GuardrailUnits { unit: unit.clone() }
}

fn rule_bound(rule: &UnitRule, chars: u64, images: u64) -> Result<Quantity, Unboundable> {
    match rule.basis {
        UnitBasis::Chars { per_unit } => unit_upper_bound(
            BoundUnit::GuardrailUnits,
            &BoundInputs {
                guardrail_chars: Some(chars),
                guardrail_unit_chars: Some(per_unit.get()),
                guardrail_checks: Some(1),
                ..BoundInputs::default()
            },
        ),
        UnitBasis::Images => Ok(Quantity::from_u64(images)),
    }
}

fn reported(facts: &PluginSettlement) -> Usage {
    Usage {
        service: facts
            .units
            .iter()
            .map(|(unit, count)| (service_unit(unit), Quantity::from_u64(*count)))
            .collect(),
        ..Usage::default()
    }
}

fn at_the_bound(bound: &UpperBound) -> Usage {
    Usage {
        service: bound
            .units
            .iter()
            .filter_map(|(meter, quantity)| match meter {
                Meter::Guardrail(unit) => Some((service_unit(unit), *quantity)),
                _ => None,
            })
            .collect(),
        ..Usage::estimated()
    }
}

/// How one check ended and what it was billed, given the bound it was reserved at.
pub(super) fn settled(
    (resource, bound): (ResourceRef, &UpperBound),
    id: litellm_domain::ids::GuardrailId,
    metering: &Metering,
    facts: &PluginSettlement,
) -> AttachedRun {
    let (end, usage) = if !facts.units.is_empty() {
        (CallEnd::CompletedWithUsage, reported(facts))
    } else {
        match facts.vendor {
            VendorCall::NotCalled => return AttachedRun::not_invoked(resource),
            VendorCall::Failed if metering.free_on_failure => (
                CallEnd::ErrorBeforeCommit {
                    no_charge_declared: true,
                },
                Usage::default(),
            ),
            VendorCall::Failed | VendorCall::Completed => {
                (CallEnd::CompletedEstimated, at_the_bound(bound))
            }
        }
    };
    AttachedRun {
        end,
        detail: UsageDetail::Service {
            family: EndpointFamily::Moderations,
            target: TargetRef::Guardrail(id),
            deployment: None,
            provider: metering.provider.clone(),
            usage,
        },
        priced_as: Some(priced_as(metering)),
        rewrite: None,
        reject: None,
        response_headers: Vec::new(),
        carry: None,
    }
}

impl AttachedRuntime for GuardrailAttached {
    fn plan<'a>(
        &'a self,
        call: &'a AttachedCall<'a>,
    ) -> BoxFuture<'a, Result<AttachedPlan, AppError>> {
        Box::pin(async move {
            let drafts = [Mode::PreCall, Mode::DuringCall, Mode::PostCall]
                .into_iter()
                .flat_map(|mode| {
                    call.guardrails
                        .metered(mode)
                        .map(move |guard| self.draft(call, &guard, mode))
                })
                .collect::<Result<Vec<_>, _>>()?;
            AttachedPlan::freeze(drafts)
                .map_err(|_| AppError::Internal("the guardrail operations cannot be planned"))
        })
    }

    fn run<'a>(
        &'a self,
        call: &'a AttachedCall<'a>,
        item: &'a AttachedItem,
    ) -> BoxFuture<'a, AttachedRun> {
        Box::pin(async move {
            let ResourceRef::Guardrail(id) = item.resource else {
                return AttachedRun::not_invoked(item.resource);
            };
            let Some(pre) = call
                .guardrails
                .metered(Mode::PreCall)
                .find(|pre| pre.plugin.guardrail() == id)
            else {
                return AttachedRun::not_invoked(item.resource);
            };
            let check = pre.plugin.check_pre(call.request).await;
            AttachedRun {
                rewrite: check.rewrite,
                reject: check.reject,
                ..settled(
                    (item.resource, &item.bound),
                    id,
                    pre.metering,
                    &check.settlement,
                )
            }
        })
    }

    fn settle(
        &self,
        call: &AttachedCall<'_>,
        item: &AttachedItem,
        log: &SettlementLog,
    ) -> AttachedRun {
        let ResourceRef::Guardrail(id) = item.resource else {
            return AttachedRun::not_invoked(item.resource);
        };
        let (mode, hook) = match item.phase {
            Phase::During => (Mode::DuringCall, Hook::DuringCall),
            Phase::Post => (Mode::PostCall, Hook::PostCall),
            Phase::Pre => return AttachedRun::not_invoked(item.resource),
        };
        let Some(guard) = call
            .guardrails
            .metered(mode)
            .find(|guard| guard.plugin.guardrail() == id)
        else {
            return AttachedRun::not_invoked(item.resource);
        };
        match log.get(&plugin_id(id), hook) {
            Some(facts) => settled((item.resource, &item.bound), id, guard.metering, &facts),
            None => AttachedRun::not_invoked(item.resource),
        }
    }
}

/// The reserved operation of a check that is settled outside a call's own settlement (the apply
/// endpoint, a `logging_only` check): its key, the bound it was reserved at, how its driver is
/// metered and the price version it was priced under.
pub(super) struct Reserved<'a> {
    pub id: litellm_domain::ids::GuardrailId,
    pub key: &'a litellm_ports::billing::OperationKey,
    pub bound: &'a UpperBound,
    pub metering: &'a Metering,
    pub price: PriceVersion,
}

/// The settlement of a reserved check from what its runs reported. A check whose cost cannot be
/// priced is settled with no evidence instead of being left reserved.
pub(super) fn settle_reserved(
    snapshot: &Snapshot,
    ticket: &crate::admission::Ticket,
    reserved: &Reserved<'_>,
    results: &[super::runner::GuardrailResult],
) -> Option<litellm_ports::billing::SettleItem> {
    use crate::billing::{Pricing, settle_item_for_end};
    let op = ticket.operation(reserved.key)?;
    let admitted = ticket
        .operations()
        .iter()
        .find(|admitted| admitted.key == *reserved.key)?;
    let run = settled(
        (ResourceRef::Guardrail(reserved.id), reserved.bound),
        reserved.id,
        reserved.metering,
        &super::plugin::settlement_of(results),
    );
    let (prices, adjustments) = run
        .priced_as
        .as_ref()
        .and_then(|priced| priced.rates(snapshot, admitted.pricing_instant()))
        .unwrap_or_default();
    let pricing = Pricing {
        prices: &prices,
        adjustments: &adjustments,
        ctx: PricingContext {
            at: admitted.event_at,
            explicit_cache: false,
            price_version: reserved.price,
        },
    };
    settle_item_for_end(op, run.end, run.detail.clone(), &pricing)
        .or_else(|_| settle_item_for_end(op, CallEnd::NoEvidence, run.detail, &pricing))
        .map_err(|error| {
            tracing::error!(event = "guardrail_check_unpriceable", %error);
        })
        .ok()
}
