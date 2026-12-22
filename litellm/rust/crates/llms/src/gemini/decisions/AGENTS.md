# rules

- Sends Gemini's own Decisions wire to `/v1beta/decisions`: the input as text and media parts, PDFs, audio and video included, and questions keyed as System One keys them with Gemini's default instructions and description criteria. Box questions are refused
- Usage comes back as `total_input_tokens` and `total_output_tokens`. A System One caller gets `gemini/<model>` as the model when Gemini names none
- An `api_base` the call overrides needs the call's own key, so the shared Google key never goes to another host

# references

- `litellm/llms/gemini/decisions/transformation.py` (`GeminiDecisionsConfig`, `GeminiSystemOneConfig`)
