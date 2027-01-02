# Cost path rules

Read [README.md](README.md) first. It traces a call from `completion_cost` to the function that prices it.

## Billed numbers

- A refactor here never changes a billed number. A change that does move one is a pricing change, and the PR says so
- A model's price lives in its cost map row (`model_prices_and_context_window.json` and its backup copy). Do not write a rate, a model name check, or a per-model branch in this folder when a row field can carry it

## Cost map flag names

- A new flag that only one provider's models carry starts with that provider's name, as `gemini_native_audio`, `bedrock_output_config_effort_ceiling`, and `vertex_ai_audio_api` do. A capability is `<provider>_supports_<thing>` and a behavior is `<provider>_uses_<thing>`, such as `gemini_supports_<thing>`. Do not name a new one `supports_<provider>_<thing>`. The flags already spelled that way, like `supports_bedrock_tool_cache_point`, keep their names
- A new cost map field other than a `supports_*` flag or a price key, flat or inside a row's config object, is declared in `litellm/rust/crates/model-catalog/src/wire/attributes.rs` in its own PR that merges before the row that uses it. `cost-map-guard` loads every changed cost map through the catalog built from the target branch, and that catalog refuses a key it does not know. Check it with `cargo run --manifest-path litellm/rust/Cargo.toml -p litellm-model-catalog --bin check-registry -- model_prices_and_context_window.json`

## Routing

- `cost_route` in `routes.py` is the only place a call type is mapped to a route, and the `match` at the end of `completion_cost` is the only place a route is dispatched. A new kind of call gets a route type, a line in `cost_route`, and a `case` in that `match`
- `TokenRoute` is the fallthrough. A call type no other route claims, including one LiteLLM has never seen, still reaches token pricing at runtime. `assert_never` in the `match` is a type check on the `CostRoute` union and is never a reason to raise on an unknown call type
- `cost_per_token` in `dispatch.py` keeps its call type branches and its provider branches. `litellm.cost_per_token` is public and callers reach those branches without `completion_cost`
- A route function that prices a candidate takes `(CostRequest, ResolvedCandidate)` and returns a float. Resolve inputs once in `_cost_request` in `entry.py` and read them from `CostRequest`, which is frozen
- The candidate loop lives in `first_priced_candidate_cost` in `shared/candidates.py`. Do not write a second loop over model names in a route

## One code path per pricing rule

- A provider's token pricing rule lives in its file under `chat/providers/`, called from its branch in `cost_per_token`. Do not copy the rule into a route, into `completion_cost`, or into a provider's `litellm/llms/` folder
- Rust prices completion and Messages calls on `anthropic`, `bedrock`, `vertex_ai`, and `azure_ai` before Python does (`shared/rust_pricing.py`), for every model it accepts. On `bedrock` and `azure_ai` that is more than Claude, and on `vertex_ai` it is only Claude. `completion_cost` bills the Rust number and a direct `cost_per_token` call runs the Python file. A rule change for those providers is made in `litellm/rust/crates/cost` and in the Python fallback together, so both give the same number
- Code used by more than one route goes in `shared/`

## Import paths

- The module paths the refactor removed stay removed. Do not add a re-export shim for an old cost module
- `litellm/cost_calculator.py` is the one compatibility path that remains

## Tests

- Unit tests live under `tests/unit/cost/`. Extend the file that maps to the module you touch. The suites that check billed spend through a live gateway live under `tests/integration/cost_calculation/`
- The Rust extension embeds the root `model_prices_and_context_window.json` at build time, so a cost map edit is not visible to it until the extension is rebuilt
