## Concepts

Every price in a row lowers to one `Price { meter, channel, when }` and its `UnitPrice`. These keys come from the `FlatKey::parse` tests

- `input_cost_per_token`
  - meter `Input(Token(Text))`, channel `Online`, tier `Standard`, band `Base`
- `output_cost_per_token_above_272k_tokens_priority`
  - meter `Output(Token(Text))`, channel `Online`
  - `_priority` sets tier `Priority`
  - `_above_272k_tokens` sets band `OverPromptTokens(272000)`
- `cache_creation_input_token_cost_above_1hr_above_200k_tokens`
  - meter `CacheWrite { Text, OneHour }`, where `_above_1hr` is the cache TTL, not a band
  - `_above_200k_tokens` sets band `OverPromptTokens(200000)`
  - channel `Online`, tier `Standard`
- `ocr_cost_per_page_batches`
  - meter `Feature(OcrPage)`, tier `Standard`, band `Base`
  - `_batches` sets channel `Batch`

- Meter is what gets counted, such as text input tokens, reasoning tokens, an image of a given size or a web search
  - A variation only one meter has stays inside it (cache TTL, image size, resolution, `_above_Ns_interval`, `max_results_range`)
- `UnitPrice` is USD for one unit of the meter, such as one token, image, page or second
- Band is a range of prompt sizes, starting where `_above_<N>_tokens` or `_above_<N>k_tokens` says
  - `Quote::rate` reads a meter at the highest of its own bands the prompt passes, and `Band::Base` is below every edge
  - Prompt tokens alone pick the band, so output and cache tokens bill all their tokens at the band the prompt reached
  - A meter with no price in the top band keeps its own lower band, never the base
  - `Billing::band_edge` says whether a prompt exactly at the edge is in the band (exclusive by default, inclusive for xAI)
  - A band only another tier or the batch channel prices never moves the call
- `When` is the request's condition, its service tier and band
  - Within a band the call's tier is read before standard, and any band the prompt passes is read before the base
- `Channel` is the route whose price list the call reads, and each falls back differently
  - `Online` falls back across `When` as above
  - `Batch` (`_batches`) uses bands but no service tier, and a missing price is half the online rate
  - `Decisions` (`_decisions`, OpenAI `/v1/decisions`) overrides single online fields, and a missing price is the full online rate
- Off-peak and `Adjustments` are never prices
  - Off-peak swaps in other token rates while a UTC window is open
- `Meter::charge` says what a price charges for, and a row declares a rate when a price it lists charges for the call itself (`Charge::Call`)
  - Tokens, characters, seconds, images, pixels, video, queries, OCR pages, guardrail units and video clips charge for the call
  - Cache rates (`Charge::Cache`) and tool fees such as web search or a code interpreter session (`Charge::Tool`) bill beside a call price, and off-peak prices only stand in for one, so none of them prices a call alone
  - A price the catalog cannot read, or a key it does not know, charges for nothing
  - Python reads rates by key spelling instead, on purpose for now. See [../cost/AGENTS.md](../cost/AGENTS.md#scope) for which calls this path prices and the plan to move Python onto it
  - `Adjustments` multiplies a priced call for region, residency, geo or `speed: fast`
- `Billing` on `Prices` holds row attributes that change how its prices apply (text unit, band edge, cache-read fallback, wall clock, web search unit, tier scope)
  - `lower.rs` derives it from the row and its `litellm_provider`, so `litellm-cost` holds no provider list

## Layout

`wire/` reads one entry as written. `EntryWire::read` makes one pass over the entry's keys and puts every non-null key in exactly one place, which is an attribute, a flat price parsed by `FlatKey::parse`, a price block, a `supports_*` capability or `unknown`. A known key with a bad value becomes an `Error` that names the key, and the rest of the entry is still read

`lower.rs` is the only code that knows both the wire types and `litellm-cost`. It lowers an `EntryWire` into `Prices`, `Adjustments` and `Model` and checks the rules that span keys, such as one price per meter and condition, contiguous tiers, no suffix inside a block, and off-peak needing hours and prices. Lowering only goes one way. Nothing turns `Prices` back into JSON, since the raw fields are kept

`catalog.rs` reads the document, indexes aliases and runs the checks across entries. A document that starts with a UTF-8 or UTF-16 byte order mark is read as that text. A bad entry keeps its raw fields and its errors are listed in `Loaded.errors`. An `alias_of` row that carries other fields is still served as its target until `without_rejected` drops it. Deciding what to do with them is the caller's job. `Catalog::written` gives back every top-level key and value as the document wrote them, in document order. `Catalog::served` gives back every model and alias as Python serves it, without `sample_spec` and `fallback_generalizations`

`store/` is the catalog's in-memory store and the only place that indexes model names. Its rules are in [src/store/AGENTS.md](src/store/AGENTS.md)

`cost_map.rs` holds a host's inputs, the installed document and the `register_model` overlay in `register.rs`. It serves the document in the key order and alias sharing Python's `litellm.model_cost` has, without the overlay, since where a registration lands is a lookup in the published table. It never holds the live table, which belongs to the host. `CostMap::read` refuses a document with a top-level value that is not a row, since a host table has nowhere to serve one

- `CostMap` is immutable behind an `Arc`. A new document is a new `CostMap`
- `Registrations<V>` is generic over the host's value type, because Python registrations can hold `datetime` and other values JSON cannot. The host keeps its own objects (`Py<PyDict>` in python-bridge) and does the merging
  - Entry order is latest-registration order. `landed_on` records which registered keys landed on each row key
- `write_pass` stops at the first `place` that returns `None` and reports `Pass::Swapped`. Retrying is the host's job

Catalog errors use one opaque `Error` with typed causes and JSON Pointer accessors (`path`, `key`, `field`). `Error::rejects` alone decides whether an error fails the document, rejects its row or neither, and `ErrorKind` is the stable name hosts report it by

`model_info.rs` renders what the catalog lookup found as Python's `ModelInfoBase`: the field list in Python's build order, the few fields with a rule of their own (`Slot`), and `native_structured_output`, which the gateway's capability probe also reads. It knows no table, only the lookup's answer, its filled fields and the host's values (`HostValue`, `NewValue`), so Python's objects pass through untouched. `test_get_model_info_builds_the_model_info_base_fields_rust_lists` in `tests/unit/test_utils.py` fails when Python's `ModelInfoBase` gains a field this list does not build

`resolve/` holds the catalog's general lookups. Each file is a port of named Python functions and says which. Which rows a call bills, and in which order, is completion_cost's rule and lives in litellm-cost's `candidates`, never here

- `names.rs` builds every spelling of a model name (`Spellings::of`), with each provider's rule in that one function, and names the two orders Python tries them in, `MODEL_INFO_ORDER` for `get_model_info` and `REGISTRATION_KEYS` for `runtime_model_cost_registrations`. A walk skips a name an earlier spelling already tried
- Bedrock model id spellings (routing prefixes, cross-region profiles, region paths, ARNs, base model) live in `litellm_llms_types::providers::bedrock`, which the billing walk, the routes and these lookups all read
- `lookup.rs` is the one catalog-only `get_model_info` lookup, `model_info_of`: the renames, the provider it reads the names through, the first name whose row's provider matches, else a capability rule when no name is a key. It hands back the matched row in the host's own form (`CatalogSource::Row`) without copying it, and `filled_fields` adds what `mapped_model_fill_missing` fills for a caller that reads the fields. Pricing, the gateway's router model info and the Anthropic capability probe all call it, so there is no second walk
- `catalog_reads.rs` is `CatalogReads`, the `CatalogSource` over any `CatalogView` and its capability rules. Azure renames are `AZURE_RENAMES`, Vertex renames come from the rows of the Vertex listings, and it infers no provider, since its callers name one
- `tests/candidate_walk.rs` tests litellm-cost's walk over this catalog against `cost_candidates.json`. The walk cannot see a catalog from litellm-cost, so its parity tests run here
- `tests/cost_candidates.json` (marked generated) is main's answer for each test case, captured once from `completion_cost` with `RustPrices` spied. Recapture it when main's selection changes on purpose, never to make a Rust change pass

`view.rs` is everything resolving and pricing read from a host. `CostLookup` is the table and the context of one call, and it implements litellm-cost's `CandidateTable` with row facts (which key a name finds, whether a row declares a rate, what `register_model` wrote) and name spellings (`bedrock_registrations`, `is_bedrock_cross_region_profile_of`), so litellm-cost holds no Bedrock id rule

- `CatalogView` is the whole table interface: exact key, folded key, a row's fields, its `registered_fields`, and `lowered`, whose default lowers the row each time it is asked. A host that keeps lowerings overrides it
- `PricingContext` is the immutable rest: the capability rules, `KnownNames` (litellm-cost's type for the two lists only Python has, every provider name and the model names `get_model_info` renames) and litellm-cost's `CostConfig`, the discount and margin config
- Nothing here versions, caches or swaps a table. A host whose table can change under it (python-bridge over `litellm.model_cost`) does that itself and hands in one view per call
- `Catalog` is a `CatalogView` with no registrations, which is how the Rust host prices through the same path
- A row is lowered with `litellm_provider` replaced by the billed provider, as `RustPrices` does

`pricing.rs` makes `CostLookup` litellm-cost's `PricingTable`: each row lowered for its billed provider, `row_at` and the context's `CostConfig`. `LoweredRow` is the core's `LoweredRow`, and its `RowFacts` (mode, max tokens, how main's `float()` reads `provider_specific_entry`, the raw keys the auth checks read) are read off the fields when the row is lowered. Which rows a query reads, and how they bill, is litellm-cost's (`candidates::price_call`, `PricingRows`)

## Copied from main, fix later

Each line is main's behavior kept on purpose. Fixing one is a separate behavior change

- A deployment's price lives in at least seven places that disagree (`costmap/family_config.md` I1 to I7). Only the row the router registered under the deployment id, as stored, is exposed (`RowProvenance::Registered`, I3). Chat bills a direction the deployment did not declare at 0, while batch, the failure estimate and the model group display carry the published rate (I4, `deployment_pricing_model_info` in `litellm_logging.py`) and `per_call_model_info` (I7, `per_call_pricing.py`) rebuilds the row from the catalog whenever any per-call price is set. The I4 and I7 views land with their first callers
- A served model wins over a dated or `@version` request row: Vertex `claude-opus-4-5@20251101` bills `vertex_ai/claude-opus-4-5` when the response names `claude-opus-4-5-20251101` (`_served_or_priced_requested_model`, `cost_calculator.py`)
- A model only a capability rule knows bills from the rule, which prices nothing, so main charges 0 (`get_model_info_helper` generalization). Here it is `RustRefusal::Generalization`
- A Bedrock Mantle row without token or tier prices bills 0 instead of trying the next candidate (the `else` branch of `cost_per_token`)
- `stripped_model_name` keeps a Mantle region path, `us-gov-west-1/anthropic.claude-x` (`get_potential_model_names`)
- A geo or speed multiplier below 1 is dropped, since `Multiplier` refuses it, where Python applies any number

## Prices

The price vocabulary lives in `litellm-cost`, and only this crate knows JSON key names

A new `N`, image size or resolution in an existing key shape parses with no Rust change. A new unit, token kind, feature or tier needs a variant in `litellm-cost`, with the `Charge` its price makes, plus its spelling in `wire/flat_key.rs` and `FLAT_KEY_PATTERN` in `schema.rs`

`Prices::try_from` is the strict lowering the catalog checks use. `billed_prices` lowers the same row for billing and never fails, because a deployment's `model_info` merged over a catalog row can hold what the checks reject. It reads the row the way Python's two pricing paths did

- A row whose token tiers price input bills the whole call from the tier
  - The flat text token prices the tiers replace are dropped, and `BilledPrices::for_prompt(0)` is the only reader of them, since Python picks no tier for an empty prompt
  - A tier's missing cache-read and cache-write rates are that tier's input rate, and its missing reasoning rate is that tier's output rate
  - A token tier starts where the one before it ends, so a ladder written `[0, 128000], [128001, ...]` bills the second tier from token 128001
- Result tiers are left out, since the search calculator prices them
- A modality input token price that does not parse is 0, where a missing one borrows the text rate
- Any other contradiction keeps the price read first

`Adjustments::from` also lowers `provider_specific_entry`. `fast` is the `speed: fast` uplift and every other numeric key is a geo uplift, except `global` and `not_available`, which main never uplifts. Applying them only for Anthropic and Bedrock is the pricing core's rule, not the row's

`wire/blocks.rs` reports a malformed off-peak window or weekday and keeps the well-formed ones, so billing skips only what Python skipped while the catalog checks still reject the row

## Tests

`BUNDLED_REGISTRY` embeds the root `model_prices_and_context_window.json`, so the tests over it fail a JSON change with a bad value or a key no type reads

`Catalog::problems` is the one definition of a mergeable cost map. The bundled test asserts it is empty, and the cost map guard workflow runs it on a pull request's JSON through `cargo run --bin check-registry <path>`
