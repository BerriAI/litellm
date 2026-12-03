# token-usage

What a host reports a token call used, as Python's `billed_usage` (`litellm_core_utils/llm_cost_calc/utils.py`) spells it. `litellm-cost` prices it. It sits apart from that crate so router-core can read the same report without depending on pricing

- Only the report and the call facts it carries (`Speed`, `InferenceGeo`, web search use). How a quantity is priced, such as which `Meter` bills it, stays in `litellm-cost`
- No dependencies beyond the optional `serde` feature, so any crate can take this one without pulling in pricing or the catalog
- A serde name here is the wire contract with Python. Change it only together with the Python side that writes it
