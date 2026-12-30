# litellm-lens

## Vision

A CTO wants exactly three answers, and Lens Spend Insights should do nothing more than this

1. Where is my AI spend going? (by task, team and person)
2. What is my ROI on that spend? (spend vs merged PRs, cost per merged PR)
3. How do I optimize it? (e.g., routine tasks on expensive models)

It works the moment you upgrade LiteLLM: no setup, no settings, no stored prompts

## What this crate does

`label(&request)` reads an OpenAI or Anthropic shaped request body and returns a `Label { task, difficulty }`, or `None` when the request carries no signal. The proxy calls it after the response, through `litellm.rust_bridge.lens.lens_label`, and records the result as `lens:task:<slug>` and `lens:difficulty:<n>` request tags. No prompt text is stored. `LITELLM_LENS_LABELS=false` turns labeling off

Labeling has two separate halves. `Signals::extract` pulls bounded text views out of the request (the latest user text, tool call names and arguments, tool results) without copying them. A `Classifier` scores those signals. `Rules` is the only classifier today. A learned model can replace it behind the same trait, checked by a parity test that reads golden vectors from a fixture file
