# rules

- Speaks the System One wire, and takes every image as a named asset. Images from messages take their place in the state, and images beside a System One state are named at its end
- A box answer can be null, and then has no confidence. `found` is how likely the object is in the image at all
- Image names come from `llms/src/base_llm/decisions/message_assets.rs`, which TypeSafe shares

# references

- `litellm/llms/eevo/decisions/transformation.py` (`EevoDecisionsConfig`)
- https://eevo.io/docs
