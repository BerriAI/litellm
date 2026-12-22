# rules

- Owns the OpenAI Decisions format on both sides: `openai_request_to_ir` and `ir_to_openai_response` serve `/v1/decisions` for every provider, and `OpenAiDecisionsConfig` sends the request to OpenAI as is
- Answers line up with questions by position while their names agree, by name otherwise. Answers that cannot be lined up fail the call
- A System One request sent to OpenAI keeps its question names, folds noul criteria into the predicate instructions, and needs at least two choices or levels per question. Audio, video and PDFs are refused

# references

- `litellm/llms/openai/decisions/transformation.py` (`OpenAIDecisionsConfig`)
- https://platform.openai.com/docs/api-reference
