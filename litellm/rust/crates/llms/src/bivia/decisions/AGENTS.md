# rules

- Speaks the System One wire with Bivia's own shapes: `state` as text, noul criteria folded into `instructions`, score `criteria` as `levels`, media as `{b64, mime}` or `{url}`
- `documents` goes on as the caller sent it, whatever its shape
- An answer that abstains is no answer, so the caller gets a refusal or, in System One, no entry
- `usage.billable_tokens` is the billed input, so it replaces `input_tokens`

# references

- `litellm/llms/bivia/decisions/transformation.py` (`BiviaDecisionsConfig`)
- https://docs.articul8.ai/bivia/
