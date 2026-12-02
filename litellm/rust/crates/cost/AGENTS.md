The price vocabulary (meter, band, channel, `When`, `Billing`) is explained in [../model-catalog/AGENTS.md](../model-catalog/AGENTS.md#concepts), the only crate that maps it to JSON keys

## Layout

- Hosts price a call through `candidates::price_call`, estimate a budget hold through `bound` and read rates through `rates`, and `RowSource` (`row.rs`) is the only way any of them reaches a row. `calculate` and `Prices::quote` price one row the caller already holds, for Python's `RustPrices`. `candidates::PricingRows` implements it over the rows a catalog's `PricingTable` hands over, so this crate never reads the cost map, never merges rows and holds no provider list beyond the pricing rules it ports
- `engine.rs` hands each `PriceQuery` kind to its handler module. A kind or case without a handler answers `Unpriced::NotPorted`, and only then may the caller price it the old way
- `tokens.rs` and `tokens/` port the token path of `completion_cost`: `rule.rs` for what each provider branch of `cost_per_token` adds, `breakdown.rs` for the values main stores beside the total, `custom.rs` for `custom_cost_per_token`
- `ocr.rs` ports `ocr_cost` and `ocr_batch_cost` from one merged row: call prices override every channel and band for the same meter and service tier, otherwise the catalog row supplies them. A batch line reads that row's `_batches` price, then its online one. Pages use the page rate and annotated pages use theirs (or the page rate), or credits use the credit rate when both are reported. A rate the call needs and no row prices bills 0.0 and is listed in `defaulted_to_zero`, and a page rate with no page count answers `Unpriced::MissingUsage`, where Python raises
- `adjust.rs` ports the discount and margin config. Rules keep the order the config wrote them in
- `candidates/` is completion_cost's candidate walk for the `/v1/messages` Claude providers (`CostProvider`): which names to try in which order, deployment rows by id, which provider to bill as, and when main would price another way (`AfterRows::Deferred` with its `RustRefusal`, so Python keeps pricing it). Rows before a deferral are still tried first, because main tries them first. It reads a catalog only through `CandidateTable` and `PricingTable`, which model-catalog implements, so this crate never depends on model-catalog. `candidates::price_call` is the entry point every host calls with a `Call`: it walks the candidates, fetches their rows into `PricingRows` (the `RowSource`), builds the `PriceQuery` and answers its `PriceOutcome`, `Unpriced::Refused` naming the `RustRefusal` when the walk hands the call to Python. A row the caller passes for one call is lowered by the host and added with `with_per_call`. Its parity tests run in model-catalog (`resolve/tests/candidate_walk.rs`), the only place both are visible

## Scope

- The crate has two reaches
  - Pricing one row the caller already chose (`calculate`, `Prices::quote`). Python's `generic_cost_per_token` calls these through `RustPrices` for every provider's token call
  - Choosing the row as well (`candidates::price_call`, the port of `completion_cost`'s name walk). Only token calls to the Claude providers in `CostProvider` reach it: the gateway's `/v1/messages`, and Python's chat completion and Messages calls on `anthropic`, `bedrock`, `vertex_ai` and `azure_ai` through `rust_priced_cost`, unless a `RustRefusal` hands the call back
- OCR calls are priced here too (`ocr.rs`): Python's `completion_cost` and `cost_per_token` hand every OCR call to `price_call` as `CallKind::Ocr`. So is each OCR line of a batch output file (`ocr_batch_cost`), as `CallKind::Ocr` on `Channel::Batch`. The gateway serves `/v1/ocr` natively and records no cost for it
- Every other call kind (image, video, audio, rerank, embeddings and the rest) is priced by Python's own walk and calculators
- The two walks read rates differently, on purpose until a call kind moves
  - The walk here counts a row as priced when it lists a `Charge::Call` price (`Meter::charge`)
  - Python's `_is_rate_field` reads the key's spelling, so it misses per-image, per-pixel, per-resolution and video prices. Python's image calculator depends on that, because it reads the model name the walk picks. Moving Python's walk onto the typed rule was tried and dropped, because a Gemini image deployment priced only per image then billed $0
  - Every bundled row the two disagree on is an image, video, audio or OCR row, and OCR no longer reads Python's walk

## Plan

1. Done: one call shape for every kind. `CallKind` is the only enum of kinds, tagged by the call and its pricing rule rather than by what it measured, holding what the host reported and the facts that rule reads (`Tokens { requested_model, usage }` today). Both the host's `Call` and the engine's `PriceQuery` hold it, `Kind` is derived from it, and `engine::price` matches it exhaustively
2. Done: `usage::Usage`, what `calculate` bills, holds each quantity under its `Meter` (beside `prompt_tokens`, which picks the band), since one call can bill several meters (tokens and images, audio tokens and voice seconds). Each `CallKind` variant holds its own typed report of what its host saw (`TokenUsage` for tokens, with the speed, geo and web search facts its rule reads), read into `Usage` once, so a new kind adds meters, not fields
3. Done: OCR, as `CallKind::Ocr` over the `OcrPage`, `AnnotationPage` and `OcrCredit` meters. It uses one merged row: prices from a call row override the catalog row for each meter and service tier, and otherwise the catalog row supplies the rate. The catalog row is selected from the base model, served model and requested model under the call's provider, then under its own provider. A custom-priced call fills its missing rates from its requested model's row alone. It never runs the token walk. Two Python bugs are fixed on the way: an unmapped served model no longer bills $0 when the requested one has a price, and a `base_model` under another provider is priced at its own provider's row
4. Each later kind follows the same way, with its own row question built on `Charge` and the meters it bills. Python's `_is_rate_field` goes once no Python walk is left that reads it

## Parity fixtures

`fixtures/*.json` were captured once from main's Python with `LITELLM_LOCAL_MODEL_COST_MAP=True`. Each case holds its inputs (the row fields it read, the billed usage, the config) and main's outputs, and the `parity` test module of each kind asserts Rust equals them to the last bit. Never replay Python from a test. When a fixture must change, recapture it from main and say why in the commit

## Copied from main, fix later

- Anthropic drops both the speed and the geo uplift when either `provider_specific_entry` value it reads is not a number (`except Exception: pass` in `llms/anthropic/cost_calculation.py` `cost_per_token`)
- The stored breakdown rates carry every residency, FedRAMP, regional, geo and speed uplift the call names whatever the provider, while each total carries only its provider's (`llm_cost_calc/utils.py` `_cost_map_billed_rates`)
- Bedrock applies geo only to a row it looked up by name, never to a registered or caller-given row, and never applies speed (`cost_calculator.py` `cost_per_token` bedrock branch, `llms/bedrock/cost_calculation.py`)
- Bedrock raises on a geo value that is not a number and moves on to the next candidate, since nothing catches it (`llms/bedrock/cost_calculation.py`)
- Bedrock bills one web search at the requested context size when the usage reports zero search requests (`tool_call_cost_tracking.py` `_billable_web_search_calls`)
- A row without an input or output rate bills that direction at 0.0 instead of moving on to the next candidate (`utils.py` `_get_model_info_helper` defaults), listed in `Receipt::defaulted_to_zero`
- With `requested_model_info_override` the stored breakdown and the web search fee read the catalog row the candidate names, not the override that priced the total (`cost_calculator.py` `completion_cost`, `tool_call_cost_tracking.py` `_resolve_model_info`)
- Prompt-caching savings leave out the geo and speed uplifts the total carries (`llm_cost_calc/utils.py` `calculate_prompt_caching_savings`)
- The legacy budget hold reads base rates, the tier a prompt picks, and for a counted Gemini body the `_above_<n>_tokens` prices of the row and its group's `deployment_pricing`. Cache-write rates, uplifts, discount and margin never reach it, and a router group's reasoning and image rates are dropped before it. The adapter (`proxy/spend_tracking/budget_reservation.py` `_bound`) reads which output caps reach the provider and how many outputs it returns per model, so `bound` reads only counts and flags off the request
- A streamed `/v1/messages` call never bills the service tier its usage reports, because the assembled stream response drops `usage.service_tier`, so only the requested tier prices it (`inference-messages/src/pricing.rs` copies this from `stream_chunk_builder`)
- The per-event stream cost injection prices each `message_delta`'s own usage alone, without the `message_start` input and cache counts, the request's speed or the stream's thinking (`common_request_processing.py` `_inject_cost_into_usage_dict`, copied in `inference-messages/src/pricing.rs`)

## Not copied from main

- Main's stored breakdown raises on an unreadable speed or geo value, which fails the candidate when a logging object is attached. Rust leaves those uplifts out of the breakdown rates instead
- A call whose web search price main would read off the served model's row answers `NotPorted`
- The breakdown bills unattributed writes and 5m/30m writes as one `CacheTtl::Default` count. Main multiplies each count by the rate separately, so the two can differ in the last bit when a call reports both
