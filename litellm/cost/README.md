# litellm/cost

This folder turns a finished LLM call into a USD cost. `completion_cost` in `entry.py` is the way in, and `cost_per_token` in `dispatch.py` is the token pricing function it ends on for most calls. `litellm.completion_cost`, `litellm.response_cost_calculator`, and `litellm.cost_per_token` resolve here through `litellm/_lazy_imports_registry.py`, and `litellm/cost_calculator.py` re-exports the public names for code that imports the old module.

## Where to make a pricing change

A new price for a model is a data change. Edit the model's row in the root `model_prices_and_context_window.json` and mirror it in `litellm/model_prices_and_context_window_backup.json`. No file in this folder changes, because the routes read a model's rates from its row. A few rates are written in code and not in a row. They are the default Gemini search and Maps grounding fees in `chat/providers/gemini.py`, the extra result fee in `search/providers/parallel_ai.py`, and the default Replicate GPU price in `litellm/constants.py`. Together AI and Fireworks AI models that have no row of their own are priced from a size bucket row, and the bucket sizes are also in `litellm/constants.py`.

A change to how one provider's token usage is billed goes in that provider's file under `chat/providers/`, which is the function its branch in `cost_per_token` calls. For Gemini on Google AI Studio that is `chat/providers/gemini.py`, and for Gemini on Vertex AI it is `chat/providers/vertex_ai.py`. For a provider Rust does not price, `completion_cost` and direct `cost_per_token` callers both reach that one function, so there is no second copy to update.

Two cases sit outside that file. The arithmetic that turns a row and a usage block into prompt and completion cost (tiers, cache rates, service tier, regional uplifts) runs in Rust through `RustPrices` (built by `prices_for` in `shared/billed_usage.py`), and its rules live in `litellm/rust/crates/cost`. Completion and Messages calls on `anthropic`, `bedrock`, `vertex_ai`, and `azure_ai` are offered to that crate first (`shared/rust_pricing.py`), whatever the model, and Python prices them only when Rust hands the call back. Rust takes every Anthropic, Bedrock, and Azure AI model except the Azure model router. On Vertex AI it takes only Claude, and its candidate walk in `litellm/rust/crates/cost/src/candidates/mod.rs` hands Gemini and every other Vertex model back to Python. For the calls Rust takes, `completion_cost` bills the Rust number while a direct `cost_per_token` call still runs the Python provider file, so a rule change is made in both places.

## Price order

This is the order a call's price is taken from. It is written as the target order, and each level says what main does today.

The whole cost of a call is settled by the first of these that applies.

1. Free. A cache hit costs 0. So does a call the deployment's reserved PTU capacity served (`call_is_covered_by_ptu` in `shared/ptu.py`), because the reservation's hourly cost already pays for it. A call Azure spilled over to pay-as-you-go capacity, and every call while PTU cost attribution is off, is not free and is priced by the levels below.
2. Request price. A price passed for this one request (`custom_cost_per_token`, `custom_cost_per_second`, or `requested_model_info_override` on `completion_cost`, which the SDK and the proxy fill from the pricing fields on the request itself through `per_call_model_info` in `litellm/litellm_core_utils/per_call_pricing.py`) prices the call and beats a cost the provider returned.
3. Provider returned cost. A total the provider stated, in the `llm_provider-x-litellm-response-cost` response header or in the usage block (`billed_usage_cost` in `litellm/litellm_core_utils/core_helpers.py`), is billed. It beats a deployment's custom price and the cost map row.

When none of those applies, each price field is taken from the first of these that has it.

1. Requested field. Built. `per_call_model_info` lays the pricing fields the request set over the deployment's registered entry and the cost map row. A flat `input_cost_per_token` or `output_cost_per_token` the request set replaces that direction's service tier, batch, long-context, off-peak, and reasoning-token rates, the rule `register_model` already applies to a custom flat price, while cache rates stay. A `litellm_proxy/` call whose name the cost map resolves (`litellm_proxy/<provider>/<model>`, or a bare cost map key such as `litellm_proxy/gpt-6-luna`) reads the rates it did not set from the cost map row of the model the upstream proxy serves, the row a Router registers for it, and a name the cost map cannot resolve takes a per-query price it was sent, and a Decisions call takes that row's `_decisions` rates, or the registered entry's when a Router deployment served it.
2. Provider returned field. Not built. Only a provider's total is read, never a single rate.
3. Custom field in the deployment's `litellm_params`. Built, with the limit below.
4. Custom field in the deployment's `model_info`. Built, with the limit below. `deployment_model_cost_payload` in `litellm/router_rust/surface/registry.py` lays `litellm_params` over `model_info` field by field.
5. Cost map row. Partly built. A deployment with a custom price is priced from the entry registered under its id and not from the row. That entry inherits the row's cache, service tier, off-peak base, tiered output, and clip rates, and it does not inherit a flat `input_cost_per_token` or `output_cost_per_token`. A deployment that sets only one of the two bills the other at 0.
6. Fallback value. A field no level has is 0, and a model with no price at all costs 0.

### Provider returned cost and a deployment's custom price

By default the provider's returned total wins over a custom price set on the deployment (pricing fields in its `litellm_params` or `model_info`). `litellm.custom_pricing_overrides_provider_returned_cost = True`, or `custom_pricing_overrides_provider_returned_cost: true` under `litellm_settings` in the proxy config, makes the deployment's custom price win, which was the only behavior before this setting existed. `provider_stated_cost_is_overridden` in `shared/response_costs.py` is the one place that decides it, for the response header, the usage block, and the cost the Rust gateway hands to `Logging.response_cost_calculator`.

Upgrade note. A deployment that has a custom price on a provider that returns a cost (OpenRouter, Fireworks AI, xAI, Perplexity, an upstream LiteLLM proxy, and others) was billed at the custom price before this change. After it, the provider's total is billed unless the setting is turned on.

Two things are not covered by the setting. A request price always beats the provider's total. The image and video routes keep their own rule, where a deployment's price beats the cost xAI or a video provider reports.

A `base_model` is not a price, and the setting does not change how it is handled. A total in the response header or in the usage block is billed over a `base_model`, with the setting on and off. A deployment that has both a custom price and a `base_model` follows the custom price rule above.

A custom price counts as the deployment's only when a Router deployment served the call (`router_model_id` is set). On a call no deployment served, such as `litellm.completion(..., input_cost_per_token=...)`, the price was passed for that request and beats the provider's total.

Before the Router copies the deployment's pricing fields into the call kwargs, it marks the call's own `model_info` kwarg when the request itself sent one, leaving the request metadata the proxy also stores as the request body unmarked. `per_call_model_info` still drops a request field equal to the deployment's registered value, so a request that repeats the deployment's own rates is billed from the deployment's entry, tiers included. The routes that apply request prices (chat, embeddings, /v1/responses, generateContent, and decisions and systemone) read the mark when they set the call's per-call pricing, so that price beats the provider's total there, and a route that never applies request prices keeps the provider's total. Loggers never receive the mark, since logging copies the call's params without it.

## Tracing a request

The proxy and the SDK price a call from `Logging.response_cost_calculator` in `litellm/litellm_core_utils/litellm_logging.py`, which calls `litellm.response_cost_calculator`. That function only reorders arguments and calls `completion_cost`.

`completion_cost` in `entry.py` runs these steps in order.

1. A cache hit returns 0, and so does a call its deployment's reserved PTU capacity served.
2. A cost the provider stated in the `llm_provider-x-litellm-response-cost` response header is returned as is, unless a price passed for this request or a deployment's custom price overrides it (see [Price order](#price-order)).
3. The call type is inferred from the response when it was not passed (`infer_call_type` in `shared/response_usage.py`), and it defaults to `completion`.
4. A Responses WebSocket session is priced per service tier and returns early.
5. The usage block is read off the response, and an unbilled Anthropic refusal returns 0.
6. `_cost_request` resolves the service tier, base model, pricing provider, and the model name to price under with the helpers in `shared/model_resolution.py`.
7. In the same function the model names to try become `Candidate`s, and everything resolved is frozen into one `CostRequest` (`shared/cost_request.py`).
8. `cost_route(call_type)` in `routes.py` picks the route, and the `match` at the end of `completion_cost` returns that route's cost.

The routes are listed in the order `cost_route` checks them.

| Route | Call types | Priced by |
| --- | --- | --- |
| `A2ARoute` | `send_message`, `asend_message` | `tools/a2a.py` |
| `McpRoute` | `call_mcp_tool` | `tools/mcp.py` |
| `SearchRoute` | `search`, `asearch` | `search/calculator.py` |
| `RerankRoute` | `rerank`, `arerank` | `rerank/route.py` |
| `SpeechRoute` | `speech`, `aspeech` | `speech/route.py` |
| `TranscriptionRoute` | `transcription`, `atranscription` | `transcription/route.py` |
| `ImageRoute` | image generation, image edit, and passthrough image generation | `image/route.py` |
| `VideoRoute` | video create, edit, and remix | `video/route.py` |
| `RealtimeRoute` | `arealtime` | `realtime/route.py` |
| `TokenRoute` | every other call type | `chat/token_route.py` |

`TokenRoute` is the fallthrough. A call type with no row above, including one LiteLLM has never seen, is priced from its token counts.

The A2A, MCP, and search routes price the call directly from the `CostRequest`. Every other route goes through `_candidate_cost` in `entry.py`, which first asks Rust for the cost (`rust_priced_request_cost` in `shared/rust_pricing.py`) and otherwise calls `first_priced_candidate_cost` in `shared/candidates.py`. That loop tries each candidate model name in order, settles its provider, region, and token counts into a `ResolvedCandidate`, and returns the first cost that resolves. A candidate that raises gives way to the next one, and the last failure is raised to the caller.

## The token route

`token_cost` in `chat/token_route.py` prices one candidate.

1. A cost the provider reported in the usage block is used, after discount and margin, unless a price overrides it (see [Price order](#price-order)) or the call is a rerank with a registered price.
2. Together AI models priced by size and unmapped Replicate models take their own paths.
3. `cost_per_token` in `dispatch.py` returns the prompt and completion cost.
4. Azure routing fees and built-in tool costs (`shared/tool_call_cost_tracking.py`) are added.
5. `adjusted_stored_cost` in `shared/response_costs.py` applies the configured discount and margin, stores the cost breakdown on the logging object, and returns the total.

The rerank, speech, and transcription routes read their billed units off the response (search units, characters, audio seconds) and then call `token_cost` with them. The image and realtime routes call `token_cost` when the response is not an `ImageResponse` or a realtime session.

`cost_per_token` in `dispatch.py` picks the pricing function in this order, one named step each. Custom per-token or per-second prices come first (`_caller_priced_cost`), then a caller-supplied model info row or the deployment's own row when a lookup of its id would miss it (`_override_row_cost`). It then resolves the cost map key (`_cost_map_key`) and branches on call type (`_call_type_cost`, for decisions, speech, rerank, vector store search, OCR, batch retrieval, transcription, and search), then on per-second pricing, and then on provider (`_provider_cost`), where each branch calls that provider's `cost_per_token` in `chat/providers/`. A provider with no branch is priced by `generic_cost_per_token` in `shared/token_cost.py` when its row has token or tiered prices, and costs 0 otherwise.

## Layout

| Path | What it holds |
| --- | --- |
| `entry.py` | `completion_cost` and `response_cost_calculator` |
| `routes.py` | `cost_route` and the route types |
| `dispatch.py` | `cost_per_token` |
| `chat/` | the token route and the per-provider token pricing in `chat/providers/` |
| `image/`, `video/`, `speech/`, `transcription/`, `rerank/`, `realtime/`, `search/` | one route each, with its calculator and provider files |
| `ocr/`, `batch/`, `decisions/`, `vector_store_search/` | calculators `cost_per_token` reaches by call type |
| `tools/` | A2A and MCP tool call cost |
| `shared/` | code more than one route uses, such as model resolution, the candidate loop, usage parsing, the Rust bridge, and the cost breakdown |
| `billing/` | clients that fetch daily cost from OpenAI, Azure, and AWS billing APIs. They are not part of the request path |

Unit tests live under `tests/unit/cost/`, and the suites that check billed spend through a live gateway live under `tests/integration/cost_calculation/`.
