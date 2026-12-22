# rules

- Sends the Gemini Decisions wire, so `VertexAiDecisionsConfig` hands the body and the answer to `GeminiDecisionsConfig` and only the URL and auth differ
- Decisions is served from `global`, `us`, and `eu` only, so a single region is widened to the `us` or `eu` one it sits in and an unset location is `global`, never `us-central1`
- `litellm-inference-decisions` signs the call in after its checks pass, and only then puts the project in the URL
- A listed model whose catalog mode is not a decisions one is not served, and an unlisted one is served when its name contains `decision`

# references

- `litellm/llms/vertex_ai/decisions/transformation.py` (`VertexAIDecisionsConfig`, `VertexAISystemOneConfig`)
