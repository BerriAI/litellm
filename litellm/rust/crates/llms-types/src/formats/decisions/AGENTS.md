# rules

- Two request formats share one Decisions model. `/v1/decisions` takes the OpenAI format (`input`, ordered `questions`), `/v1/systemone` the System One format (`state`, named `questions`). Both read into the IR in `ir.rs`, and every provider writes its wire body from the IR
- The System One format is also the default provider wire. Its answers are keyed by question name, the OpenAI format's are in question order
- `media.rs` holds the image, asset, audio, video and PDF shapes both formats share, and `json.rs` the text, object or array value Python calls `DecisionsJSON`
- Unknown keys are kept in `extra` where Python's model allows them (`extra="allow"`) and refused where it forbids them (`extra="forbid"`), so a provider receives what the caller sent
- `documents` stays the JSON the caller sent, since Bivia gives the field a meaning of its own. `litellm-inference-decisions` reads it as PDFs for the others
- `BaseDecisionsConfig` and the conversions between the formats and the IR live in `llms/src/base_llm/decisions/`

# references

- `litellm/types/decisions.py`
