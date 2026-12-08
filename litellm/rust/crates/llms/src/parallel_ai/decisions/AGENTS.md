# rules

- Speaks the System One wire to `/v1/decisions` in `fast` mode, for the `decision` model only and at most 100 questions, with the key in `x-api-key`
- Answers may omit confidence, refusals are left out of the answers, and `mode`, `citations` and `decision_id` are kept as evidence for OpenAI-format callers
- The environment key goes only to the default host or the one `PARALLEL_AI_API_BASE` names, so a custom base needs the call's own key
- A call is billed its `input_cost_per_query`, not its tokens (`litellm/cost/shared/decisions_pricing.py`)

# references

- `litellm/llms/parallel_ai/decisions/transformation.py` (`ParallelAIDecisionsConfig`)
- https://docs.parallel.ai/getting-started/pricing#decisions-api
