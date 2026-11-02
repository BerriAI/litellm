//! `SpecCostBound`: the generic `CostBoundProvider` of a spec's `[cost_bound]` (§7.4.5). Hooks
//! cannot change it.

use std::sync::Arc;

use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::bound::{
    BoundInputs, Unboundable, UpperBound, apply_estimate_margin, output_cap, price_upper_bound,
    token_bound_usage,
};
use litellm_domain::cost::catalog::Capabilities as CatalogCapabilities;
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::usage::Usage;
use litellm_ports::clock::Clock;
use litellm_ports::provider::{
    Capabilities, CostBoundProvider, DeploymentView, FrozenBody, FrozenRequest, PriceLookup,
    Provider, ProviderId,
};

use crate::params::ParamTarget;
use crate::spec::{
    CatalogCap, CostBoundSpec, DefaultOutputCap, ImageInput, InputSource, ToolSchemaOverhead,
    ValidatedSpec, model_of,
};

const fn fail(unit: &'static str, reason: &'static str) -> Unboundable {
    Unboundable { unit, reason }
}

const OVERFLOW: Unboundable = fail("input_uncached", "overflow");

pub struct SpecCostBound {
    spec: Arc<ValidatedSpec>,
    prices: Arc<dyn PriceLookup>,
    clock: Arc<dyn Clock>,
    /// `cost_bound.estimate_margin_permille` (E-T10-1 ①), applied to a `count_tokens` input.
    estimate_margin_permille: u32,
}

impl SpecCostBound {
    pub fn new(
        spec: Arc<ValidatedSpec>,
        prices: Arc<dyn PriceLookup>,
        clock: Arc<dyn Clock>,
        estimate_margin_permille: u32,
    ) -> SpecCostBound {
        SpecCostBound {
            spec,
            prices,
            clock,
            estimate_margin_permille,
        }
    }

    /// Input: the counted tokens (an estimating `count_tokens` widened by the margin) plus the
    /// per-image tokens, else the catalog context window. Tool schemas the count does not
    /// cover also fall back to the context window.
    fn input(
        &self,
        cb: &CostBoundSpec,
        req: &FrozenRequest,
        caps: &CatalogCapabilities,
    ) -> Result<u64, Unboundable> {
        let image_tokens = match (req.has_images, cb.image_input) {
            (false, _) => 0,
            (true, ImageInput::Unbounded) => return Err(fail("image_in", "unbounded")),
            (true, ImageInput::PerImageTokens(per_image)) => per_image
                .checked_mul(u64::from(req.image_count))
                .ok_or(OVERFLOW)?,
        };
        let tools_uncounted = req.tool_schema_bytes > 0
            && cb.tool_schema_overhead == ToolSchemaOverhead::ContextWindow;
        let counted = match (&cb.input, req.input_tokens) {
            (InputSource::ContextWindow, _) | (_, None) => None,
            _ if tools_uncounted => None,
            (InputSource::Tokenizer(_), Some(tokens)) => Some(tokens),
            (InputSource::CountTokens, Some(tokens)) => Some(apply_estimate_margin(
                tokens,
                self.estimate_margin_permille,
            )?),
        };
        match counted {
            Some(tokens) => tokens.checked_add(image_tokens).ok_or(OVERFLOW),
            None => caps
                .max_input_tokens
                .ok_or(fail("input_uncached", "missing_input")),
        }
    }

    /// The cap sent upstream: the request's, else `default_output_cap`, never above the
    /// catalog's `max_output_tokens` (domain `output_cap`). Embeddings produce no output.
    fn output(
        &self,
        cb: &CostBoundSpec,
        req: &FrozenRequest,
        caps: &CatalogCapabilities,
    ) -> Result<u64, Unboundable> {
        let requested = match &req.body {
            FrozenBody::Embeddings(_) => return Ok(0),
            FrozenBody::Messages(body) => Some(body.max_tokens),
            FrozenBody::Chat(body) => self.requested_cap(body, cb),
            FrozenBody::Completions(body) => self.requested_cap(body, cb),
            FrozenBody::Responses(body) => self.requested_cap(body, cb),
        };
        if !cb.output_cap_enforced {
            return Err(fail("output_text", "output_cap_not_enforced"));
        }
        let default = match cb.default_output_cap {
            DefaultOutputCap::Tokens(tokens) => Some(tokens),
            DefaultOutputCap::Named(CatalogCap::Catalog) => caps.max_output_tokens,
        };
        output_cap(requested, default, caps.max_output_tokens)
    }

    /// `output_cap_param`, or a client name the spec renames to it (which wins: `apply` drops
    /// the target when both are present).
    fn requested_cap<R: ParamTarget>(&self, body: &R, cb: &CostBoundSpec) -> Option<u64> {
        let renamed = self
            .spec
            .spec()
            .params
            .table(R::PROTOCOL)
            .into_iter()
            .flat_map(|t| t.renames.iter())
            .filter(|(_, to)| **to == cb.output_cap_param)
            .map(|(from, _)| from.as_str());
        renamed
            .chain(std::iter::once(cb.output_cap_param.as_str()))
            .find_map(|name| body.number(name))
            .map(|cap| cap.max(0.0) as u64)
    }
}

impl Provider for SpecCostBound {
    fn id(&self) -> ProviderId {
        ProviderId(self.spec.spec().id.clone())
    }

    fn capabilities(&self, d: &DeploymentView<'_>) -> Capabilities {
        self.spec.capabilities(d)
    }
}

impl CostBoundProvider for SpecCostBound {
    /// §7.4.5: input by `cost_bound.input`, output `cap × n` (reasoning shares the cap), priced
    /// at the non-off-peak rates of `price`.
    fn bound(
        &self,
        d: &DeploymentView<'_>,
        req: &FrozenRequest,
        price: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        let cb = &self.spec.spec().cost_bound;
        let entry = self
            .prices
            .model(price, &self.id(), &model_of(d))
            .ok_or(fail("cost", "price_missing"))?;
        let caps = &entry.capabilities;
        let output = self.output(cb, req, caps)?;
        let input = self.input(cb, req, caps)?;
        let inputs = BoundInputs {
            input_tokens: Some(input),
            output_cap: Some(output),
            n: req.n,
            streaming: req.streaming,
            ..BoundInputs::default()
        };
        let ctx = PricingContext {
            at: self.clock.now(),
            explicit_cache: false,
            price_version: *price,
        };
        let prices = &entry.lowered.prices;
        let adjustments = &entry.lowered.adjustments;
        let usage = token_bound_usage(prices, adjustments, &inputs, &Usage::estimated(), &ctx)?;
        price_upper_bound(prices, adjustments, &usage, &ctx)
    }
}
