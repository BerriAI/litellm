//! The cost upper bound of a Bedrock call (§7.3.8, §8.2). Input is the exact CountTokens figure
//! for Claude (documented as the billed number), else the catalog context window; output is the
//! cap the call sends times `n`, which is the model's maximum when the call carries none. What
//! cannot be bounded fails closed: reasoning of a model whose cap does not cover it, images of a
//! model the gateway cannot count, and tools the upstream runs and bills by itself.

use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::bound::{
    BilledUnits, BoundInputs, BoundUnit, PRICE_MISSING, Unboundable, UpperBound,
    image_service_unit, output_cap, price_upper_bound, require_prices, token_bound_usage,
    unit_upper_bound,
};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::usage::ServiceUnit;
use litellm_domain::usage::Usage;
use litellm_ports::media::{MediaBody, bound_inputs};
use litellm_ports::provider::{
    CostBoundProvider, DeploymentView, FrozenBody, FrozenRequest, Provider, upstream_model_of,
};
use litellm_protocol::messages;

use crate::{
    BedrockAdapter, default_max_tokens, images, is_claude, rerank, responses, smaller,
    transcription,
};

pub(crate) const fn fail(unit: &'static str, reason: &'static str) -> Unboundable {
    Unboundable { unit, reason }
}

const REASONING: &str = "reasoning";
const REASONING_OFF: &str = "none";
/// Anthropic's client-executed tool types: the model asks, the client runs them.
const CLIENT_TOOL_PREFIXES: [&str; 3] = ["computer_", "bash_", "text_editor_"];

fn client_tool(tool: &messages::Tool) -> bool {
    tool.is_custom()
        || tool.kind.as_deref().is_some_and(|kind| {
            CLIENT_TOOL_PREFIXES
                .iter()
                .any(|prefix| kind.starts_with(prefix))
        })
}

/// The request declares a tool the upstream runs and bills by itself, or one the gateway cannot
/// classify.
fn server_tool(body: &FrozenBody) -> bool {
    match body {
        FrozenBody::Chat(request) => {
            request.web_search_options.is_some()
                || request
                    .tools
                    .iter()
                    .flatten()
                    .any(|tool| tool.kind != "function")
        }
        FrozenBody::Messages(request) => {
            request.mcp_servers.is_some() || !request.tools.iter().flatten().all(client_tool)
        }
        _ => false,
    }
}

fn reasoning_requested(body: &FrozenBody) -> bool {
    match body {
        FrozenBody::Chat(request) => {
            request
                .reasoning_effort
                .as_deref()
                .is_some_and(|effort| effort != REASONING_OFF)
                || request.extra.contains_key("thinking")
        }
        FrozenBody::Messages(request) => request
            .thinking
            .as_ref()
            .is_some_and(|thinking| thinking.kind != "disabled"),
        _ => false,
    }
}

impl CostBoundProvider for BedrockAdapter {
    fn bound(
        &self,
        d: &DeploymentView<'_>,
        req: &FrozenRequest,
        price: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        let model = upstream_model_of(d.row, d.captured_model);
        let entry_of = || {
            self.deps
                .prices
                .model_for(price, d.row, &self.id(), &model, req.priced_at)
                .ok_or(fail("cost", PRICE_MISSING))
        };
        match &req.body {
            FrozenBody::Media(body) => return self.media_bound(d, body, price, req.priced_at),
            FrozenBody::Responses(_) => {
                if !responses::serves(&model) {
                    // Ruling 118: an unpriced model is refused as such before its protocol is.
                    entry_of()?;
                    return Err(fail("output_text", "protocol_not_served"));
                }
                return self.responses.bound(d, req, price);
            }
            _ => {}
        }
        let entry = entry_of()?;
        let ctx = PricingContext {
            at: self.deps.clock.now(),
            explicit_cache: false,
            price_version: *price,
        };
        let prices = &entry.lowered.prices;
        let adjustments = &entry.lowered.adjustments;
        let billed = BilledUnits::of(&Usage::estimated())
            .input_tokens()
            .output_tokens();
        require_prices(prices, adjustments, &billed, &ctx)?;
        let caps = &entry.capabilities;
        let claude = is_claude(d);
        let requested = match &req.body {
            FrozenBody::Chat(body) => smaller(body.max_completion_tokens, body.max_tokens),
            FrozenBody::Messages(body) => Some(body.max_tokens),
            _ => return Err(fail("output_text", "protocol_not_served")),
        };
        if server_tool(&req.body) {
            return Err(fail("server_tool_calls", "unbounded"));
        }
        if !claude && req.has_images {
            return Err(fail("image_in", "unbounded"));
        }
        let reasoning = caps.supports.contains(REASONING) || reasoning_requested(&req.body);
        if reasoning && !claude {
            return Err(fail("output_reasoning", "reasoning_not_in_cap"));
        }
        let sent = requested.or_else(|| default_max_tokens(d));
        if sent
            .zip(caps.max_output_tokens)
            .is_some_and(|(sent, max)| sent > max)
        {
            return Err(fail("output_text", "cap_above_model_limit"));
        }
        let output = output_cap(sent, None, caps.max_output_tokens)?;
        let input = match req.input_tokens.filter(|_| claude) {
            Some(tokens) => tokens,
            None => caps
                .max_input_tokens
                .ok_or(fail("input_uncached", "missing_input"))?,
        };
        let inputs = BoundInputs {
            input_tokens: Some(input),
            output_cap: Some(output),
            n: req.n,
            streaming: req.streaming,
            ..BoundInputs::default()
        };
        let usage = token_bound_usage(prices, adjustments, &inputs, &Usage::estimated(), &ctx)?;
        price_upper_bound(prices, adjustments, &usage, &ctx)
    }
}

impl BedrockAdapter {
    fn media_bound(
        &self,
        d: &DeploymentView<'_>,
        body: &MediaBody,
        price: &PriceVersion,
        priced_at: jiff::Timestamp,
    ) -> Result<UpperBound, Unboundable> {
        let model = upstream_model_of(d.row, d.captured_model);
        // Ruling 118: the entry first, so an unpriced model is refused as such; a priced model
        // that does not serve the body is refused as not served.
        let entry = self
            .deps
            .prices
            .model_for(price, d.row, &self.id(), &model, priced_at)
            .ok_or(fail("cost", PRICE_MISSING))?;
        let served = match body {
            MediaBody::Rerank(_) => rerank::serves(&model),
            MediaBody::ImageGeneration(_) | MediaBody::ImageEdit(_) => images::serves(&model),
            MediaBody::Transcription(_) => transcription::serves(&model),
            _ => false,
        };
        if !served {
            return Err(fail("media", "protocol_not_served"));
        }
        let prices = &entry.lowered.prices;
        let adjustments = &entry.lowered.adjustments;
        let ctx = PricingContext {
            at: self.deps.clock.now(),
            explicit_cache: false,
            price_version: *price,
        };
        let priced = |unit: ServiceUnit| {
            require_prices(
                prices,
                adjustments,
                &BilledUnits::of(&Usage::estimated()).service(unit),
                &ctx,
            )
        };
        let usage = match body {
            MediaBody::Rerank(request) => {
                priced(ServiceUnit::RerankQueries)?;
                rerank::usage(rerank::billed_queries(request)?)
            }
            MediaBody::ImageGeneration(_) | MediaBody::ImageEdit(_) => {
                let mut inputs = bound_inputs(body);
                inputs.image_n = inputs.image_n.map(|n| n.max(1));
                let unit: ServiceUnit = image_service_unit(prices, &inputs)?;
                priced(unit.clone())?;
                let mut usage = Usage {
                    requests: 1,
                    ..Usage::estimated()
                };
                usage
                    .service
                    .insert(unit, unit_upper_bound(BoundUnit::ImageCount, &inputs)?);
                usage
            }
            // Billed by the seconds of the audio sent; a catalog row without a per-second price
            // leaves the unit unpriced and the bound refuses it.
            MediaBody::Transcription(_) => {
                priced(ServiceUnit::AudioInSeconds)?;
                let mut usage = Usage {
                    requests: 1,
                    ..Usage::estimated()
                };
                usage.service.insert(
                    ServiceUnit::AudioInSeconds,
                    unit_upper_bound(BoundUnit::AudioInSeconds, &bound_inputs(body))?,
                );
                usage
            }
            _ => return Err(fail("media", "protocol_not_served")),
        };
        price_upper_bound(prices, adjustments, &usage, &ctx)
    }
}
