//! `SpecCostBound`: the generic `CostBoundProvider` of a spec's `[cost_bound]` (§7.4.5). Hooks
//! cannot change it. Every matrix cell the spec marks unbounded fails closed (E-T11-1 ②).

use std::sync::Arc;

use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::bound::{
    BilledUnits, BoundInputs, BoundUnit, PRICE_MISSING, Unboundable, UpperBound,
    apply_estimate_margin, image_service_unit, output_cap, price_upper_bound, require_prices,
    token_bound_usage, unit_upper_bound,
};
use litellm_domain::cost::catalog::{Capabilities as CatalogCapabilities, CatalogEntry};
use litellm_domain::cost::price::Prices;
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::usage::{ServiceTier, ServiceUnit, Usage};
use litellm_ports::clock::Clock;
use litellm_ports::media::{MediaBody, bound_inputs};
use litellm_ports::provider::{
    Capabilities, CostBoundProvider, DeploymentView, FrozenBody, FrozenRequest, PriceLookup,
    Provider, ProviderId,
};
use litellm_protocol::{rerank, responses};
use serde::Deserialize;
use serde_json::value::RawValue;

use crate::decisions::IMAGE_TOKENS_BOUND;
use crate::native_services::SERVICE_IMPLS;
use crate::params::ParamTarget;
use crate::services::{json_bytes, ocr_annotated};
use crate::spec::{
    CatalogCap, CostBoundSpec, DefaultOutputCap, FileInput, ImageInput, InputSource, ServerTools,
    ServiceSpec, ServiceUnits, SpecProtocol, SpecService, ToolSchemaOverhead, ValidatedSpec,
    model_of,
};

const fn fail(unit: &'static str, reason: &'static str) -> Unboundable {
    Unboundable { unit, reason }
}

const OVERFLOW: Unboundable = fail("input_uncached", "overflow");
const REASONING: Unboundable = fail("output_reasoning", "reasoning_not_in_cap");
const SERVER_TOOL: Unboundable = fail("server_tool_calls", "unbounded");
const FILE: Unboundable = fail("file_in", "unbounded");
const UNREADABLE: Unboundable = fail("file_in", "unreadable_content");
/// Responses input the upstream stores (a prompt template, an earlier response, a conversation):
/// its files and tool calls are invisible to the gateway (E-T11-2).
const STORED: Unboundable = fail("input_uncached", "server_stored_content");

/// The catalog capability (`supports_reasoning`) of a reasoning model.
const REASONING_CAPABILITY: &str = "reasoning";
/// The catalog flag of a model whose thinking cannot be switched off: it reasons on every call.
const THINKING_ALWAYS_ON_CAPABILITY: &str = "thinking_always_on";
/// Content part types that carry a file or PDF in any of the OpenAI and Anthropic shapes.
const FILE_PARTS: [&str; 3] = ["file", "document", "input_file"];
const REASONING_OFF: &str = "none";

/// Whether the enforced output cap a spec declares is still vouched for (design §7.4.6,
/// [用户裁定 2026-12-06：ruling 88]). An appended spec's adapter keeps the spec it was built
/// from until the next start; once the attestation that spec was served under is flagged
/// breached, its cap is no longer trusted for any new call.
pub trait CapTrust: Send + Sync {
    /// False once the attestation of the spec `spec_id` at `hash` is breached.
    fn cap_trusted(&self, spec_id: &str, hash: &[u8; 32]) -> bool;
}

#[derive(Clone)]
pub struct SpecCostBound {
    spec: Arc<ValidatedSpec>,
    prices: Arc<dyn PriceLookup>,
    clock: Arc<dyn Clock>,
    /// `cost_bound.estimate_margin_permille` (E-T10-1 ①), applied to a `count_tokens` input.
    estimate_margin_permille: u32,
    /// Read on every bound; `None` for a spec whose trust cannot change while it runs (built-in).
    cap_trust: Option<Arc<dyn CapTrust>>,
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
            cap_trust: None,
        }
    }

    /// This bound reading `trust` before it trusts the spec's enforced output cap.
    pub fn with_cap_trust(mut self, trust: Arc<dyn CapTrust>) -> SpecCostBound {
        self.cap_trust = Some(trust);
        self
    }

    /// The spec declares its output cap enforced and nothing has revoked that since.
    fn cap_enforced(&self, cb: &CostBoundSpec) -> bool {
        cb.output_cap_enforced
            && self
                .cap_trust
                .as_ref()
                .is_none_or(|trust| trust.cap_trusted(&self.spec.spec().id, &self.spec.hash()))
    }

    /// Input: the counted tokens (an estimating `count_tokens` widened by the margin) plus the
    /// per-image tokens, else the catalog context window. Tool schemas and files the count does
    /// not cover also fall back to the context window.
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
        let files_uncounted = match (
            has_files(&req.body)? || stored_content(&req.body),
            cb.file_input,
        ) {
            (false, _) => false,
            (true, FileInput::Unbounded) => return Err(FILE),
            (true, FileInput::ContextWindow) => true,
        };
        let tools_uncounted = req.tool_schema_bytes > 0
            && cb.tool_schema_overhead == ToolSchemaOverhead::ContextWindow;
        let counted = match (&cb.input, req.input_tokens) {
            (InputSource::ContextWindow, _) | (_, None) => None,
            _ if tools_uncounted || files_uncounted => None,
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
            FrozenBody::Chat(body) => self.requested_cap(body),
            FrozenBody::Completions(body) => self.requested_cap(body),
            FrozenBody::Responses(body) => self.requested_cap(body),
            FrozenBody::GenerateContent(_)
            | FrozenBody::Interactions(_)
            | FrozenBody::Media(_)
            | FrozenBody::AssistantsRun(_) => {
                return Err(fail("output_text", "protocol_not_served"));
            }
        };
        let unenforced = SpecProtocol::of(req.body.protocol())
            .is_some_and(|p| cb.output_cap_unenforced.contains(&p));
        if !self.cap_enforced(cb) || unenforced {
            return Err(fail("output_text", "output_cap_not_enforced"));
        }
        let reasoning = caps.supports.contains(REASONING_CAPABILITY)
            || caps.supports.contains(THINKING_ALWAYS_ON_CAPABILITY)
            || reasoning_on(&req.body);
        if reasoning && !cb.reasoning_in_cap {
            return Err(REASONING);
        }
        let default = match cb.default_output_cap {
            DefaultOutputCap::Tokens(tokens) => Some(tokens),
            DefaultOutputCap::Named(CatalogCap::Catalog) => caps.max_output_tokens,
        };
        output_cap(requested, default, caps.max_output_tokens)
    }

    /// The first cap alias the request sets: rename sources before the cap field, since
    /// `apply` drops the target when both are present.
    fn requested_cap<R: ParamTarget>(&self, body: &R) -> Option<u64> {
        self.spec
            .cap_aliases(R::PROTOCOL)
            .into_iter()
            .find_map(|name| body.cap(name))
    }
}

impl SpecCostBound {
    /// §8.18.3 A table: a service request is bounded in the unit its spec declares, at the
    /// request's own facts. A service the spec serves natively has no evidence to bound it by,
    /// and a declared unit with no bound rule fails closed.
    fn service_bound(
        &self,
        service: SpecService,
        d: &DeploymentView<'_>,
        req: &FrozenRequest,
        price: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        // Ruling 118: the entry and the price of every unit the service bills come first, so no
        // softer reason below masks a missing price.
        let entry = self
            .prices
            .model_for(price, d.row, &self.id(), &model_of(d), req.priced_at)
            .ok_or(fail("cost", PRICE_MISSING))?;
        let no_evidence = fail(service.name(), "no_evidence");
        let declared = self.spec.spec().services.get(&service).ok_or(no_evidence)?;
        let FrozenBody::Media(body) = &req.body else {
            return Err(fail(service.name(), "protocol_not_served"));
        };
        let prices = &entry.lowered.prices;
        let output_seconds = declared.native.as_deref().is_some_and(|id| {
            SERVICE_IMPLS
                .get(id)
                .is_some_and(|native| native.bills_output_seconds())
        });
        let ctx = PricingContext {
            at: self.clock.now(),
            explicit_cache: false,
            price_version: *price,
        };
        let billed = service_billed(service, declared.units, body, prices, output_seconds)?;
        require_prices(prices, &entry.lowered.adjustments, &billed, &ctx)?;
        let request_bounded = declared.native.as_deref().is_none_or(|id| {
            SERVICE_IMPLS
                .get(id)
                .is_some_and(|native| native.bounded_by_request())
        });
        if !request_bounded {
            return Err(no_evidence);
        }
        let usage = match service {
            SpecService::Rerank
            | SpecService::Moderations
            | SpecService::Ocr
            | SpecService::Decisions
            | SpecService::Extraction => {
                self.text_service_usage(service, declared, body, req, &entry)?
            }
            _ => media_service_usage(service, declared.units, body, prices, output_seconds)?,
        };
        price_upper_bound(prices, &entry.lowered.adjustments, &usage, &ctx)
    }

    /// The units a rerank, moderation or OCR request is bounded in: tokens at the request's input
    /// bound, search units and queries by the request's documents, pages by the document and the
    /// pages it lists. A request that asks for annotations also bounds the annotated pages.
    fn text_service_usage(
        &self,
        service: SpecService,
        declared: &ServiceSpec,
        body: &MediaBody,
        req: &FrozenRequest,
        entry: &CatalogEntry,
    ) -> Result<Usage, Unboundable> {
        let mut inputs = bound_inputs(body);
        let mut usage = Usage {
            requests: 1,
            ..Usage::estimated()
        };
        match (service, declared.units) {
            (SpecService::Moderations | SpecService::Rerank, ServiceUnits::Tokens) => {
                usage.input_uncached =
                    self.input(&self.spec.spec().cost_bound, req, &entry.capabilities)?;
            }
            (SpecService::Rerank, ServiceUnits::SearchUnits) => {
                if let (Some(chunk_tokens), MediaBody::Rerank(request)) =
                    (declared.chunk_tokens, body)
                {
                    inputs.rerank_documents = Some(rerank_billed_documents(request, chunk_tokens)?);
                }
                add_bound(
                    &mut usage,
                    &inputs,
                    ServiceUnit::RerankSearchUnits,
                    BoundUnit::RerankSearchUnits,
                )?;
            }
            (SpecService::Rerank, ServiceUnits::Queries) => {
                add_bound(
                    &mut usage,
                    &inputs,
                    ServiceUnit::RerankQueries,
                    BoundUnit::RerankQueries,
                )?;
            }
            (SpecService::Decisions, ServiceUnits::Tokens) => {
                let MediaBody::Decisions(call) = body else {
                    return Err(fail(service.name(), "protocol_not_served"));
                };
                usage.input_uncached =
                    self.input(&self.spec.spec().cost_bound, req, &entry.capabilities)?;
                usage.image_in = image_tokens(call.request.input.images().len());
                usage.output_text = call.request.output_token_bound();
            }
            (SpecService::Extraction, ServiceUnits::Tokens) => {
                let MediaBody::Extraction(call) = body else {
                    return Err(fail(service.name(), "protocol_not_served"));
                };
                usage.input_uncached =
                    self.input(&self.spec.spec().cost_bound, req, &entry.capabilities)?;
                usage.image_in = image_tokens(call.request.images.len());
                usage.output_text = call.request.output_token_bound();
            }
            (SpecService::Ocr, ServiceUnits::Pages) => {
                add_bound(
                    &mut usage,
                    &inputs,
                    ServiceUnit::OcrPages,
                    BoundUnit::OcrPages,
                )?;
                if matches!(body, MediaBody::Ocr(call) if ocr_annotated(&call.request)) {
                    add_bound(
                        &mut usage,
                        &inputs,
                        ServiceUnit::OcrAnnotationPages,
                        BoundUnit::OcrAnnotationPages,
                    )?;
                }
            }
            _ => return Err(fail(service.name(), "units_not_bounded")),
        }
        Ok(usage)
    }
}

/// The documents a rerank is billed as when the upstream splits a document into chunks of
/// `chunk_tokens` that also carry the query: bytes bound tokens from above, so the count is too.
pub fn rerank_billed_documents(
    request: &rerank::Request,
    chunk_tokens: u64,
) -> Result<u64, Unboundable> {
    const UNIT: &str = "rerank_search_units";
    let query_bytes = u64::try_from(request.query.len()).unwrap_or(u64::MAX);
    let capacity = chunk_tokens
        .checked_sub(query_bytes)
        .filter(|capacity| *capacity > 0)
        .ok_or(fail(UNIT, "query_exceeds_chunk"))?;
    request.documents.iter().try_fold(0u64, |total, document| {
        total
            .checked_add(json_bytes(document).div_ceil(capacity).max(1))
            .ok_or(fail(UNIT, "overflow"))
    })
}

fn image_tokens(count: usize) -> u64 {
    u64::try_from(count)
        .unwrap_or(u64::MAX)
        .saturating_mul(IMAGE_TOKENS_BOUND)
}

fn add_bound(
    usage: &mut Usage,
    inputs: &BoundInputs,
    unit: ServiceUnit,
    bound: BoundUnit,
) -> Result<(), Unboundable> {
    usage.service.insert(unit, unit_upper_bound(bound, inputs)?);
    Ok(())
}

/// The units a service request bills, named before any fact of the request is read (ruling 118):
/// the units `text_service_usage` and `media_units` bound.
fn service_billed(
    service: SpecService,
    units: ServiceUnits,
    body: &MediaBody,
    prices: &Prices,
    output_seconds: bool,
) -> Result<BilledUnits, Unboundable> {
    let billed = BilledUnits::of(&Usage::estimated());
    Ok(match (service, units) {
        (SpecService::Moderations | SpecService::Rerank, ServiceUnits::Tokens) => {
            billed.input_tokens()
        }
        (SpecService::Rerank, ServiceUnits::SearchUnits) => {
            billed.service(ServiceUnit::RerankSearchUnits)
        }
        (SpecService::Rerank, ServiceUnits::Queries) => billed.service(ServiceUnit::RerankQueries),
        (SpecService::Decisions | SpecService::Extraction, ServiceUnits::Tokens) => {
            let billed = billed.input_tokens().output_tokens();
            if bound_inputs(body).image_in_n.is_some_and(|n| n > 0) {
                billed.image_in_tokens()
            } else {
                billed
            }
        }
        (SpecService::Ocr, ServiceUnits::Pages) => {
            let billed = billed.service(ServiceUnit::OcrPages);
            if matches!(body, MediaBody::Ocr(call) if ocr_annotated(&call.request)) {
                billed.service(ServiceUnit::OcrAnnotationPages)
            } else {
                billed
            }
        }
        _ => media_units(service, units, body, prices, output_seconds)?
            .into_iter()
            .fold(billed, |billed, (unit, _)| billed.service(unit)),
    })
}

/// The service units an image, transcription or speech request bills, each with the rule that
/// bounds its quantity.
fn media_units(
    service: SpecService,
    units: ServiceUnits,
    body: &MediaBody,
    prices: &Prices,
    output_seconds: bool,
) -> Result<Vec<(ServiceUnit, BoundUnit)>, Unboundable> {
    let (fixed, bound_unit) = match (service, units) {
        (
            SpecService::ImagesGenerate | SpecService::ImagesEdit | SpecService::ImagesVariation,
            ServiceUnits::Pixels,
        ) => (Some(ServiceUnit::ImageOutPixels), BoundUnit::ImageOutPixels),
        (
            SpecService::ImagesGenerate | SpecService::ImagesEdit | SpecService::ImagesVariation,
            ServiceUnits::Count,
        ) => (None, BoundUnit::ImageCount),
        (SpecService::AudioTranscription, ServiceUnits::Seconds) => {
            (Some(ServiceUnit::AudioInSeconds), BoundUnit::AudioInSeconds)
        }
        (SpecService::AudioSpeech, ServiceUnits::Characters) => {
            (Some(ServiceUnit::TtsCharacters), BoundUnit::TtsCharacters)
        }
        _ => return Err(fail(service.name(), "units_not_bounded")),
    };
    let unit = match fixed {
        Some(unit) => unit,
        None => image_service_unit(prices, &media_inputs(body))?,
    };
    let mut units = vec![(unit, bound_unit)];
    if output_seconds && service == SpecService::AudioTranscription {
        units.push((ServiceUnit::AudioOutSeconds, BoundUnit::AudioOutSeconds));
    }
    if matches!(body, MediaBody::ImageEdit(_) | MediaBody::ImageVariation(_)) {
        units.push((ServiceUnit::ImageInCount, BoundUnit::ImageInCount));
    }
    Ok(units)
}

/// The request's facts, an image request counting at least one image.
fn media_inputs(body: &MediaBody) -> BoundInputs {
    let mut inputs = bound_inputs(body);
    inputs.image_n = inputs.image_n.map(|n| n.max(1));
    inputs
}

fn media_service_usage(
    service: SpecService,
    units: ServiceUnits,
    body: &MediaBody,
    prices: &Prices,
    output_seconds: bool,
) -> Result<Usage, Unboundable> {
    let inputs = media_inputs(body);
    let mut usage = Usage {
        requests: 1,
        ..Usage::estimated()
    };
    for (unit, bound_unit) in media_units(service, units, body, prices, output_seconds)? {
        add_bound(&mut usage, &inputs, unit, bound_unit)?;
    }
    Ok(usage)
}

/// The upstream-only switches hooks write: `thinking.type` other than `disabled` (DeepSeek) and
/// `reasoning.enabled = true` (Together).
fn upstream_reasoning_on(extra: &litellm_protocol::Extra) -> bool {
    let thinking = extra
        .get("thinking")
        .and_then(|t| t.get("type"))
        .and_then(serde_json::Value::as_str)
        .is_some_and(|kind| kind != "disabled");
    let reasoning = extra
        .get("reasoning")
        .and_then(|r| r.get("enabled"))
        .and_then(serde_json::Value::as_bool)
        == Some(true);
    thinking || reasoning
}

/// What a request exposes to the bound, as far as a quirk hook can change it (E-T11b-1 ②).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Exposure {
    choices: u32,
    reasoning: bool,
    server_tool: bool,
    stored: bool,
    files: bool,
}

impl Exposure {
    /// Unreadable content counts as files (fail closed). A model whose thinking cannot be switched
    /// off (`thinking_always_on`) reasons whatever the request says, so a hook that writes the
    /// switch on adds nothing the bound has not counted.
    pub(crate) fn of(body: &FrozenBody, thinking_always_on: bool) -> Exposure {
        let choices = match body {
            FrozenBody::Chat(r) => r.n.unwrap_or(1),
            FrozenBody::Completions(r) => r.n.unwrap_or(1).max(r.best_of.unwrap_or(1)),
            FrozenBody::Messages(_)
            | FrozenBody::Responses(_)
            | FrozenBody::Embeddings(_)
            | FrozenBody::GenerateContent(_)
            | FrozenBody::Interactions(_)
            | FrozenBody::Media(_)
            | FrozenBody::AssistantsRun(_) => 1,
        };
        Exposure {
            choices,
            reasoning: thinking_always_on || reasoning_on(body),
            server_tool: server_tool(body),
            stored: stored_content(body),
            files: has_files(body).unwrap_or(true),
        }
    }

    /// The first input `after` adds that the bound computed on `self` did not see and that costs
    /// under `cb`: more choices, reasoning outside the cap, a billed server tool, or input (stored
    /// content, files) no count covered.
    pub(crate) fn widened(&self, after: &Exposure, cb: &CostBoundSpec) -> Option<&'static str> {
        let unbounded_tools = cb.server_tools == ServerTools::Unbounded;
        [
            ("n", after.choices > self.choices),
            (
                "reasoning",
                !cb.reasoning_in_cap && after.reasoning && !self.reasoning,
            ),
            (
                "server_tools",
                unbounded_tools && after.server_tool && !self.server_tool,
            ),
            ("stored_content", after.stored && !self.stored),
            ("files", after.files && !self.files),
        ]
        .into_iter()
        .find_map(|(input, widened)| widened.then_some(input))
    }
}

/// The request turns reasoning on (a reasoning model is read from the catalog).
fn reasoning_on(body: &FrozenBody) -> bool {
    match body {
        FrozenBody::Chat(r) => {
            r.reasoning_effort
                .as_deref()
                .is_some_and(|effort| effort != REASONING_OFF)
                || upstream_reasoning_on(&r.extra)
        }
        FrozenBody::Responses(r) => r
            .reasoning
            .as_ref()
            .is_some_and(|cfg| cfg.effort.as_deref() != Some(REASONING_OFF)),
        FrozenBody::Messages(r) => r
            .thinking
            .as_ref()
            .is_some_and(|thinking| thinking.kind != "disabled"),
        FrozenBody::Completions(_)
        | FrozenBody::Embeddings(_)
        | FrozenBody::GenerateContent(_)
        | FrozenBody::Interactions(_)
        | FrozenBody::Media(_)
        | FrozenBody::AssistantsRun(_) => false,
    }
}

/// A Responses request that refers to input the upstream stored.
fn stored_content(body: &FrozenBody) -> bool {
    match body {
        FrozenBody::Responses(r) => {
            r.previous_response_id.is_some()
                || r.conversation.is_some()
                || r.extra.contains_key("prompt")
        }
        FrozenBody::Chat(_)
        | FrozenBody::Messages(_)
        | FrozenBody::Completions(_)
        | FrozenBody::Embeddings(_)
        | FrozenBody::GenerateContent(_)
        | FrozenBody::Interactions(_)
        | FrozenBody::Media(_)
        | FrozenBody::AssistantsRun(_) => false,
    }
}

/// The request declares a tool the upstream runs and bills by itself.
fn server_tool(body: &FrozenBody) -> bool {
    match body {
        FrozenBody::Chat(r) => {
            r.web_search_options.is_some()
                || r.tools.iter().flatten().any(|tool| tool.kind != "function")
        }
        FrozenBody::Responses(r) => r
            .tools
            .iter()
            .flatten()
            .any(|tool| !matches!(tool.kind.as_str(), "function" | "custom")),
        FrozenBody::Messages(r) => {
            r.mcp_servers.is_some() || r.tools.iter().flatten().any(|tool| !tool.is_custom())
        }
        FrozenBody::Completions(_)
        | FrozenBody::Embeddings(_)
        | FrozenBody::GenerateContent(_)
        | FrozenBody::Interactions(_)
        | FrozenBody::Media(_)
        | FrozenBody::AssistantsRun(_) => false,
    }
}

/// Only the `type` of a content part and its nested content are read; everything else is
/// skipped without being copied.
#[derive(Deserialize)]
struct Part {
    #[serde(rename = "type", default)]
    kind: Option<String>,
    #[serde(default)]
    content: Option<Box<RawValue>>,
    #[serde(default)]
    output: Option<Box<RawValue>>,
}

fn part_has_file(part: &Part) -> Result<bool, serde_json::Error> {
    if part
        .kind
        .as_deref()
        .is_some_and(|kind| FILE_PARTS.contains(&kind))
    {
        return Ok(true);
    }
    for nested in [&part.content, &part.output].into_iter().flatten() {
        if raw_has_file(nested)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// A content value (a string, a part, or an array of parts) carries a file part at any depth.
fn raw_has_file(raw: &RawValue) -> Result<bool, serde_json::Error> {
    let text = raw.get().trim_start();
    if text.starts_with('[') {
        let parts: Vec<Part> = serde_json::from_str(text)?;
        for part in &parts {
            if part_has_file(part)? {
                return Ok(true);
            }
        }
        Ok(false)
    } else if text.starts_with('{') {
        part_has_file(&serde_json::from_str(text)?)
    } else {
        Ok(false)
    }
}

fn any_file<'a>(
    mut contents: impl Iterator<Item = &'a RawValue>,
) -> Result<bool, serde_json::Error> {
    contents.try_fold(false, |found, raw| Ok(found || raw_has_file(raw)?))
}

/// The request carries a file or PDF part; content that cannot be read fails closed.
fn has_files(body: &FrozenBody) -> Result<bool, Unboundable> {
    let found = match body {
        FrozenBody::Chat(r) => any_file(
            r.messages
                .iter()
                .filter_map(|m| m.content.value())
                .map(|c| &**c),
        ),
        FrozenBody::Messages(r) => any_file(r.messages.iter().map(|m| &*m.content)),
        FrozenBody::Responses(r) => match &r.input {
            Some(responses::Input::Items(items)) => any_file(items.iter().filter_map(item_content)),
            Some(responses::Input::Text(_)) | None => Ok(false),
        },
        FrozenBody::Completions(_)
        | FrozenBody::Embeddings(_)
        | FrozenBody::GenerateContent(_)
        | FrozenBody::Interactions(_)
        | FrozenBody::Media(_)
        | FrozenBody::AssistantsRun(_) => Ok(false),
    };
    found.map_err(|_| UNREADABLE)
}

fn item_content(item: &responses::Item) -> Option<&RawValue> {
    match item {
        responses::Item::Message(m) => m.content.as_deref(),
        responses::Item::FunctionCallOutput(o) => Some(&o.output),
        responses::Item::Other(raw) => Some(raw),
        responses::Item::FunctionCall(_) | responses::Item::Reasoning(_) => None,
    }
}

/// The tier a request is priced at in its upper bound: `priority`, `fast` and `auto` may resolve to
/// the priority rate, `flex` and `batch` are their own, anything else is Standard. The response
/// may name a lower tier but never a dearer one than the request allows.
fn requested_tier(body: &FrozenBody) -> ServiceTier {
    let raw = match body {
        FrozenBody::Chat(r) => r.service_tier.as_deref(),
        FrozenBody::Messages(r) => r.service_tier.as_deref(),
        FrozenBody::Responses(r) => r.service_tier.as_deref(),
        FrozenBody::Completions(_)
        | FrozenBody::Embeddings(_)
        | FrozenBody::GenerateContent(_)
        | FrozenBody::Interactions(_)
        | FrozenBody::Media(_)
        | FrozenBody::AssistantsRun(_) => None,
    };
    match raw {
        Some("priority" | "fast" | "auto") => ServiceTier::Priority,
        Some("flex") => ServiceTier::Flex,
        Some("batch") => ServiceTier::Batch,
        _ => ServiceTier::Standard,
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
        if let Some(service) = SpecService::of(req.protocol()) {
            return self.service_bound(service, d, req, price);
        }
        let cb = &self.spec.spec().cost_bound;
        let entry = self
            .prices
            .model_for(price, d.row, &self.id(), &model_of(d), req.priced_at)
            .ok_or(fail("cost", PRICE_MISSING))?;
        let ctx = PricingContext {
            at: self.clock.now(),
            explicit_cache: false,
            price_version: *price,
        };
        let prices = &entry.lowered.prices;
        let adjustments = &entry.lowered.adjustments;
        let call = Usage {
            service_tier: requested_tier(&req.body),
            ..Usage::estimated()
        };
        let billed = match &req.body {
            FrozenBody::Embeddings(_) => BilledUnits::of(&call).input_tokens(),
            _ => BilledUnits::of(&call).input_tokens().output_tokens(),
        };
        require_prices(prices, adjustments, &billed, &ctx)?;
        let caps = &entry.capabilities;
        let output = self.output(cb, req, caps)?;
        if cb.server_tools == ServerTools::Unbounded && server_tool(&req.body) {
            return Err(SERVER_TOOL);
        }
        let stored = stored_content(&req.body);
        if stored
            && (cb.server_tools == ServerTools::Unbounded || cb.file_input == FileInput::Unbounded)
        {
            return Err(STORED);
        }
        let input = self.input(cb, req, caps)?;
        let inputs = BoundInputs {
            input_tokens: Some(input),
            output_cap: Some(output),
            n: req.n,
            streaming: req.streaming,
            ..BoundInputs::default()
        };
        let usage = token_bound_usage(prices, adjustments, &inputs, &call, &ctx)?;
        price_upper_bound(prices, adjustments, &usage, &ctx)
    }
}
