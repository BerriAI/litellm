//! The `pre_call` checks of the guardrails that cost money, as attached operations (§8.20.5,
//! §8.18.8). Step 2 reserves each one with the main call, in the same admission transaction, at
//! the units its input can come to; once the request is admitted the pipeline runs them in slot
//! order, and each settles with the main call, so a blocked request still pays for the checks that
//! ran. A guardrail that does not cost money is an ordinary plugin.

use std::sync::Arc;

use futures_util::future::BoxFuture;
use litellm_domain::billing::{AttachedRole, CallEnd, ChargePolicy};
use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::bound::{
    BoundInputs, BoundUnit, Unboundable, UpperBound, price_upper_bound, unit_upper_bound,
};
use litellm_domain::cost::meter::Meter;
use litellm_domain::money::{Money, Quantity};
use litellm_domain::resource::{ResourceRef, TargetRef};
use litellm_domain::usage::detail::{EndpointFamily, UsageDetail};
use litellm_domain::usage::{GuardrailUnitName, ServiceUnit, Usage};
use litellm_ports::clock::Clock;
use litellm_ports::guardrail::{Metering, UnitBasis, UnitRule};

use super::binder::AttachedPre;
use super::plugin::PreCheck;
use crate::admission::AdmissionFailure;
use crate::catalog::lookup;
use crate::error::AppError;
use crate::inference::{
    AttachedCall, AttachedDraft, AttachedItem, AttachedPlan, AttachedRun, AttachedRuntime, Phase,
    PricedAs,
};
use litellm_domain::guardrails::failure::GuardrailStatus;

const UNPRICED: Unboundable = Unboundable {
    unit: "guardrail",
    reason: "price_missing",
};

pub struct GuardrailAttached {
    clock: Arc<dyn Clock>,
}

impl GuardrailAttached {
    pub fn new(clock: Arc<dyn Clock>) -> GuardrailAttached {
        GuardrailAttached { clock }
    }

    fn usage_bound(
        &self,
        call: &AttachedCall<'_>,
        metering: &Metering,
        chars: u64,
        images: u64,
    ) -> Result<UpperBound, Unboundable> {
        if metering.units.is_empty() {
            return Ok(UpperBound {
                amount: Money::ZERO,
                units: Default::default(),
                price_version: call.price,
            });
        }
        let usage = Usage {
            service: metering
                .units
                .iter()
                .map(|rule| Ok((service_unit(&rule.unit), rule_bound(rule, chars, images)?)))
                .collect::<Result<_, Unboundable>>()?,
            ..Usage::default()
        };
        let entry = call
            .snapshot
            .catalog
            .as_deref()
            .and_then(|catalog| lookup(catalog, &metering.provider, &metering.model))
            .ok_or(UNPRICED)?;
        price_upper_bound(
            &entry.lowered.prices,
            &entry.lowered.adjustments,
            &usage,
            &PricingContext {
                at: self.clock.now(),
                explicit_cache: false,
                price_version: call.price,
            },
        )
    }

    fn draft(
        &self,
        call: &AttachedCall<'_>,
        pre: &AttachedPre<'_>,
    ) -> Result<AttachedDraft, AppError> {
        let (chars, images) = pre.plugin.inspected_size(call.request);
        let bound = self
            .usage_bound(call, pre.metering, chars, images)
            .map_err(|reason| AppError::Admission(AdmissionFailure::Unboundable(reason)))?;
        Ok(AttachedDraft {
            role: AttachedRole::GuardrailPre,
            resource: ResourceRef::Guardrail(pre.plugin.guardrail()),
            bound,
            charge: if pre.metering.in_spend {
                ChargePolicy::Billable
            } else {
                ChargePolicy::MeteredOnly
            },
            phase: Phase::Pre,
        })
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

fn reported(check: &PreCheck) -> Usage {
    Usage {
        service: check
            .units
            .iter()
            .map(|(unit, count)| (service_unit(unit), Quantity::from_u64(*count)))
            .collect(),
        ..Usage::default()
    }
}

fn at_the_bound(item: &AttachedItem) -> Usage {
    Usage {
        service: item
            .bound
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

fn settled(
    item: &AttachedItem,
    id: litellm_domain::ids::GuardrailId,
    metering: &Metering,
    check: PreCheck,
) -> AttachedRun {
    let (end, usage) = if !check.units.is_empty() {
        (CallEnd::CompletedWithUsage, reported(&check))
    } else {
        match check.status {
            GuardrailStatus::NotRun => return AttachedRun::not_invoked(item.resource),
            GuardrailStatus::FailedOpen | GuardrailStatus::FailedClosed
                if metering.free_on_failure =>
            {
                (
                    CallEnd::ErrorBeforeCommit {
                        no_charge_declared: true,
                    },
                    Usage::default(),
                )
            }
            _ => (CallEnd::CompletedEstimated, at_the_bound(item)),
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
        priced_as: Some(PricedAs {
            provider: metering.provider.clone(),
            model: metering.model.clone(),
        }),
        rewrite: check.rewrite,
        reject: check.reject,
    }
}

impl AttachedRuntime for GuardrailAttached {
    fn plan<'a>(
        &'a self,
        call: &'a AttachedCall<'a>,
    ) -> BoxFuture<'a, Result<AttachedPlan, AppError>> {
        Box::pin(async move {
            let drafts = call
                .guardrails
                .attached_pre()
                .map(|pre| self.draft(call, &pre))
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
                .attached_pre()
                .find(|pre| pre.plugin.guardrail() == id)
            else {
                return AttachedRun::not_invoked(item.resource);
            };
            let check = pre.plugin.check_pre(call.request).await;
            settled(item, id, pre.metering, check)
        })
    }
}
