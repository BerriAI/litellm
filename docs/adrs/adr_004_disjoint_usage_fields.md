# ADR 004: Usage is a set of disjoint metering fields, mapped explicitly per provider

Status: Accepted

## Context

Design §14 ADR-021; design §6.4. Implemented in `crates/domain/src/usage/` (`mod.rs`, `normalize.rs`, `detail.rs`) and `crates/domain/src/cost/` (`meter.rs`, `price.rs`, `apply.rs`, `key.rs`, `lower.rs`).

Providers disagree on what a token count includes. OpenAI `prompt_tokens` includes `cached_tokens` and `completion_tokens` includes `reasoning_tokens`, while Anthropic `input_tokens` excludes cache reads and writes, and Gemini reports `thoughtsTokenCount` apart from the candidates. A single total plus optional sub-counts makes cost depend on which provider's convention a reader assumes, and a token counted in two fields is billed twice

## Decision

`Usage` is a set of fields where a token is counted in exactly one: `input_uncached`, `cache_read`, `cache_write_5m`, `cache_write_1h`, `output_text`, `output_reasoning`, `audio_in`, `audio_out`, `image_in`, `image_out`, `server_tool_calls{kind}`, and `requests`, plus the service-metering extension (`video_in`, `cache_read_audio`, `cache_read_image`, `cache_write_12h`, `citation`, `service{ServiceUnit -> Quantity}`), `service_tier`, `region_class`, and `usage_source` (`upstream` or `estimated`). Cost is `price.apply(usage)` in `rust_decimal::Decimal`, never `f64`

Each provider has an explicit mapping in the domain mapping table, with tests: OpenAI-style `input_uncached = prompt - cached` and `output_text = completion - reasoning`; Anthropic fields map directly; Gemini subtracts cached from the prompt and takes `output_reasoning = thoughts`; Bedrock Converse maps directly and files `cacheWriteInputTokens` under the TTL set by the request's `cachePoint` (5m when unset); DeepSeek maps `hit` to `cache_read` and `miss` to `input_uncached`; Cohere v2 uses `meta.billed_units`, not `meta.tokens`. A provider without a row follows the OpenAI row, and an adapter whose upstream deviates declares its own mapping. A subtraction that would go negative is an error, not a clamp

Provider-specific usage rides along with `Usage` through bridges and stream aggregation, and the adapter validates extension fields before pricing, which follows ADR 001. A catalog price field is read through one domain table (`PriceKey::parse(field)`), and fields outside it count as unrecognized in the load report

Two pricing rules were fixed during implementation. `requests` is a surcharge: a catalog entry with no `input_cost_per_request` does not raise `price_missing`, and it is the only such exception, since any other non-zero meter without a price settles as `price_missing` and, under a hard budget, is rejected at admission. A web search is billed per reported query by default, and per request only when the entry says `per_prompt` or the provider is Gemini (including Gemini on Vertex AI) with the field unset

## Alternatives Considered

**Total plus sub-counts, in the OpenAI shape**. Every consumer re-derives "uncached input", and Anthropic and Gemini do not fit the shape without lossy conversion

**One normalization step shared by all providers**. The conventions differ per provider, so a shared step hides the rule in a branch per provider and loses the per-provider tests

**Bill `f64` token costs and round at the end**. Binary floats drift, and ledger sums have to be exact

## Consequences

Benefits:

- Pricing multiplies each field by its own price with no overlap, and a catalog tier or cache price attaches to one field
- The conversion rule for each provider is visible and tested in one place

Costs:

- Each new provider or protocol needs a mapping and tests before it can bill, and a metering unit the schema lacks is `price_missing` until a later phase adds it
- The `Usage` schema grows with the services LiteLLM prices, and the `ServiceUnit` set has to be kept in step with the catalog mapping table
