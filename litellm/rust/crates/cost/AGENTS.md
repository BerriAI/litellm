The price vocabulary (meter, band, channel, `When`, `Billing`) is explained in [../model-catalog/AGENTS.md](../model-catalog/AGENTS.md#concepts), the only crate that maps it to JSON keys

## Layout

- `price`, `bound` and `rates` are the three entry points, and `RowSource` (`row.rs`) is the only way they reach a row. `candidates::PricingRows` implements it over the rows a catalog's `PricingTable` hands over, so this crate never reads the cost map, never merges rows and holds no provider list beyond the pricing rules it ports
- `engine.rs` hands each `PriceQuery` kind to its handler module. A kind or case without a handler answers `Unpriced::NotPorted`, and only then may the caller price it the old way
- `tokens.rs` and `tokens/` port the token path of `completion_cost`: `rule.rs` for what each provider branch of `cost_per_token` adds, `breakdown.rs` for the values main stores beside the total, `custom.rs` for `custom_cost_per_token`
- `route.rs` ports `cost_route`: which kind prices a call type, with tokens as the fallthrough
- `metered.rs` is the walk every kind billed by counted units shares. A handler turns one row's quote into charges, and the walk tries the candidates in order, bills each charge at the row's rate, and applies discount and margin. `ocr.rs`, `search.rs`, `rerank.rs`, `speech.rs`, `transcription.rs`, `image.rs`, `video.rs` and `guardrail.rs` are those handlers, each a port of the Python function its file comment names, with its own typed query. `tools.rs` prices A2A and MCP calls from the cost parameters their query carries, with no row
- `vector_store.rs` prices vector store search. Session (realtime) and batch line queries still answer `NotPorted`, as do the cases each handler's file comment lists
- `adjust.rs` ports the discount and margin config. Rules keep the order the config wrote them in
- `candidates/` is completion_cost's candidate walk for the `/v1/messages` Claude providers (`CostProvider`): which names to try in which order, deployment rows by id, which provider to bill as, and when main would price another way (`AfterRows::Deferred` with its `RustRefusal`, so Python keeps pricing it). Rows before a deferral are still tried first, because main tries them first. It reads a catalog only through `CandidateTable` and `PricingTable`, which model-catalog implements, so this crate never depends on model-catalog. `candidates::priced` is the token-call entry point every host calls with a `TokenCall`: it walks the candidates, fetches their rows into `PricingRows` (the `RowSource`) and prices the query. A row the caller passes for one call is lowered by the host and added with `with_per_call`. Its parity tests run in model-catalog (`resolve/tests/candidate_walk.rs`), the only place both are visible

## Parity fixtures

`fixtures/*.json` were captured once from main's Python with `LITELLM_LOCAL_MODEL_COST_MAP=True`. Each case holds its inputs (the row fields it read, the billed usage, the config) and main's outputs, and the `parity` test module of each kind asserts Rust equals them to the last bit. Never replay Python from a test. When a fixture must change, recapture it from main and say why in the commit

`fixtures/units_parity.json` holds the kinds billed by counted units (OCR, search, rerank, speech, transcription, video, image, guardrail, vector store search, A2A, MCP) and the decisions, batch line, realtime session, and Azure Assistants add-on kinds, and the `parity` module in `engine.rs` prices every case through `price`. A total Python adds with `sum()`, as the guardrail total is, uses `Usd::python_sum`, since CPython compensates for rounding as it adds

## Copied from main, fix later

- Anthropic drops both the speed and the geo uplift when either `provider_specific_entry` value it reads is not a number (`except Exception: pass` in `llms/anthropic/cost_calculation.py` `cost_per_token`)
- The stored breakdown rates carry every residency, FedRAMP, regional, geo and speed uplift the call names whatever the provider, while each total carries only its provider's (`llm_cost_calc/utils.py` `_cost_map_billed_rates`)
- Bedrock applies geo only to a row it looked up by name, never to a registered or caller-given row, and never applies speed (`cost_calculator.py` `cost_per_token` bedrock branch, `llms/bedrock/cost_calculation.py`)
- Bedrock raises on a geo value that is not a number and moves on to the next candidate, since nothing catches it (`llms/bedrock/cost_calculation.py`)
- A row without an input or output rate bills that direction at 0.0 instead of moving on to the next candidate (`utils.py` `_get_model_info_helper` defaults), listed in `Receipt::defaulted_to_zero`
- With `requested_model_info_override` the stored breakdown and the web search fee read the catalog row the candidate names, not the override that priced the total (`cost_calculator.py` `completion_cost`, `tool_call_cost_tracking.py` `_resolve_model_info`)
- Prompt-caching savings leave out the geo and speed uplifts the total carries (`llm_cost_calc/utils.py` `calculate_prompt_caching_savings`)
- The legacy budget hold reads base rates, the tier a prompt picks, and for a counted Gemini body the `_above_<n>_tokens` prices of the row and its group's `deployment_pricing`. Cache-write rates, uplifts, discount and margin never reach it, and a router group's reasoning and image rates are dropped before it. The adapter (`proxy/spend_tracking/budget_reservation.py` `_bound`) reads which output caps reach the provider and how many outputs it returns per model, so `bound` reads only counts and flags off the request
- A streamed `/v1/messages` call never bills the service tier its usage reports, because the assembled stream response drops `usage.service_tier`, so only the requested tier prices it (`inference-messages/src/pricing.rs` copies this from `stream_chunk_builder`)
- The per-event stream cost injection prices each `message_delta`'s own usage alone, without the `message_start` input and cache counts, the request's speed or the stream's thinking (`common_request_processing.py` `_inject_cost_into_usage_dict`, copied in `inference-messages/src/pricing.rs`)
- A row that lists only one of the two Azure computer use prices bills the other direction free instead of at its default (`tool_call_cost_tracking.py` `get_cost_for_computer_use`)

## Not copied from main

- Main's stored breakdown raises on an unreadable speed or geo value, which fails the candidate when a logging object is attached. Rust leaves those uplifts out of the breakdown rates instead
- A call whose web search price main would read off the served model's row answers `NotPorted`
- The breakdown bills unattributed writes and 5m/30m writes as one `CacheTtl::Default` count. Main multiplies each count by the rate separately, so the two can differ in the last bit when a call reports both
