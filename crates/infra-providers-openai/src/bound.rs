//! The cost upper bound of the media calls (§8.18.3 A table): the facts the request fixes
//! (`bound_inputs`) priced in the units the model's catalog entry bills. A model the entry
//! prices in tokens has no per-unit rate, so its bound is refused (fail closed).

use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::bound::{
    BoundUnit, PRICE_MISSING, Unboundable, UpperBound, image_service_unit, price_upper_bound,
    unit_upper_bound,
};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::usage::{ServiceUnit, Usage};
use litellm_infra_providers_core::decisions::IMAGE_TOKENS_BOUND;
use litellm_ports::media::{MediaBody, bound_inputs};
use litellm_ports::provider::{
    CostBoundProvider, DeploymentView, FrozenBody, FrozenRequest, Provider, upstream_model_of,
};

use crate::families::OpenAiFamilies;

const fn fail(unit: &'static str, reason: &'static str) -> Unboundable {
    Unboundable { unit, reason }
}

impl CostBoundProvider for OpenAiFamilies {
    fn bound(
        &self,
        d: &DeploymentView<'_>,
        req: &FrozenRequest,
        price: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        let FrozenBody::Media(body) = &req.body else {
            return Err(fail("cost", "protocol_not_served"));
        };
        let model = upstream_model_of(d.row, d.captured_model);
        let entry = self
            .deps
            .prices
            .model_for(price, d.row, &self.id(), &model, req.priced_at)
            .ok_or(fail("cost", PRICE_MISSING))?;
        let prices = &entry.lowered.prices;
        let inputs = bound_inputs(body);
        let mut usage = Usage {
            requests: 1,
            ..Usage::estimated()
        };
        let (unit, quantity) = match body {
            MediaBody::ImageGeneration(_)
            | MediaBody::ImageEdit(_)
            | MediaBody::ImageVariation(_) => (
                image_service_unit(prices, &inputs)?,
                unit_upper_bound(BoundUnit::ImageCount, &inputs)?,
            ),
            MediaBody::Transcription(_) | MediaBody::Translation(_) => (
                ServiceUnit::AudioInSeconds,
                unit_upper_bound(BoundUnit::AudioInSeconds, &inputs)?,
            ),
            MediaBody::Speech(_) => (
                ServiceUnit::TtsCharacters,
                unit_upper_bound(BoundUnit::TtsCharacters, &inputs)?,
            ),
            MediaBody::Moderations(_) => {
                return price_upper_bound(
                    prices,
                    &entry.lowered.adjustments,
                    &usage,
                    &self.pricing(price),
                );
            }
            MediaBody::Decisions(call) => {
                usage.input_uncached = req
                    .input_tokens
                    .ok_or(fail("input_tokens", "missing_input"))?;
                usage.image_in = u64::try_from(call.request.input.images().len())
                    .unwrap_or(u64::MAX)
                    .saturating_mul(IMAGE_TOKENS_BOUND);
                usage.output_text = call.request.output_token_bound();
                return price_upper_bound(
                    prices,
                    &entry.lowered.adjustments,
                    &usage,
                    &self.pricing(price),
                );
            }
            MediaBody::Rerank(_) | MediaBody::Ocr(_) | MediaBody::Extraction(_) => {
                return Err(fail("cost", "protocol_not_served"));
            }
        };
        usage.service.insert(unit, quantity);
        price_upper_bound(
            prices,
            &entry.lowered.adjustments,
            &usage,
            &self.pricing(price),
        )
    }
}

impl OpenAiFamilies {
    fn pricing(&self, price: &PriceVersion) -> PricingContext {
        PricingContext {
            at: self.deps.clock.now(),
            explicit_cache: false,
            price_version: *price,
        }
    }
}
