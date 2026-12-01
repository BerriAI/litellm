# claude

What LiteLLM has to agree on with Claude Code, such as the ids `/v1/models` lists for its `/model` picker and how a listed id reads back as a route. The proxy reaches it through `litellm.rust_bridge._native` (re-exported from `litellm/proxy/common_utils/model_listing_utils.py`) and the gateway depends on the crate, so neither side keeps its own copy of a rule here

- A rule takes the routes a caller can reach through the `Routes` trait, because each host answers that from its own state. The rule never looks routes up itself
- Reading an id back is the inverse of listing it. Change the encoder and the decoder follows, never the other way round
