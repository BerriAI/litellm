---
name: litellm-providers-config
description: Configure LLM providers (OpenAI, Anthropic, AWS Bedrock, Google Vertex AI, Azure OpenAI, Ollama, and OpenAI-compatible endpoints) and custom model_cost_map pricing in LiteLLM Proxy or Python SDK. Use when adding models, fixing provider prefix or credential errors, or resolving $0 spend tracking.
---

# LiteLLM Provider Configuration and Cost Map

Use this skill when wiring up a provider in LiteLLM (`config.yaml` or Python SDK), debugging provider prefix or authentication errors, or setting custom token pricing.

## Model Prefix Convention

LiteLLM routes requests by the `<provider>/` prefix on `model`. Always include the explicit prefix so LiteLLM picks the right adapter and credential variables:

| Provider | Model format | Required env vars |
| --- | --- | --- |
| OpenAI | `openai/gpt-5.6` | `OPENAI_API_KEY` |
| Anthropic | `anthropic/claude-sonnet-5-6` | `ANTHROPIC_API_KEY` |
| Google Gemini API | `gemini/gemini-3.8-flash` | `GEMINI_API_KEY` |
| Google Vertex AI | `vertex_ai/gemini-3.8-flash` | `VERTEXAI_PROJECT`, `VERTEXAI_LOCATION`, ADC or `GOOGLE_APPLICATION_CREDENTIALS` |
| AWS Bedrock | `bedrock/anthropic.claude-sonnet-5-6-v1:0` (or inference profile ARN/ID) | `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION_NAME` (or IAM role) |
| Azure OpenAI | `azure/<deployment_name>` | `AZURE_API_KEY`, `AZURE_API_BASE`, `AZURE_API_VERSION` |
| Ollama (local) | `ollama_chat/<model>` or `ollama/<model>` | `OLLAMA_API_BASE` (default `http://localhost:11434`) |
| Custom OpenAI-compatible (vLLM, SGLang, LM Studio) | `openai/<model_id>` with `api_base` | `api_base` + optional `api_key` |

### Common Provider Traps

- **Custom OpenAI-compatible servers:** Prefix the model with `openai/` and pass `api_base` (for example `http://vllm:8000/v1`). Without the `openai/` prefix, LiteLLM cannot infer the wire format.
- **Ollama tool calling and chat:** Prefer `ollama_chat/<model>` for chat and tool-calling workloads instead of `ollama/<model>`.
- **AWS Bedrock cross-region inference:** Newer Bedrock models often require an inference profile ID (such as `bedrock/us.anthropic.<model>`) rather than a bare foundation model ID.
- **Azure deployment names:** The string after `azure/` is your Azure deployment name, not necessarily the upstream OpenAI model name. If your deployment name differs from the base model name, set `model_info.base_model` so pricing and capability lookups still resolve.
- **Secrets in `config.yaml`:** Always use `os.environ/<VAR>` instead of hard-coding keys.

## Multi-Provider `config.yaml` Example

```yaml
model_list:
  - model_name: fast-chat
    litellm_params:
      model: openai/gpt-5.6
      api_key: os.environ/OPENAI_API_KEY

  - model_name: bedrock-claude
    litellm_params:
      model: bedrock/us.anthropic.claude-sonnet-5-6-v1:0
      aws_region_name: us-east-1

  - model_name: azure-gpt
    litellm_params:
      model: azure/my-gpt-deployment
      api_base: os.environ/AZURE_API_BASE
      api_key: os.environ/AZURE_API_KEY
      api_version: "2024-10-21"
    model_info:
      base_model: openai/gpt-5.6

  - model_name: local-vllm
    litellm_params:
      model: openai/Qwen/Qwen2.5-Coder-32B-Instruct
      api_base: http://vllm.internal:8000/v1
      api_key: os.environ/VLLM_API_KEY
```

## Custom Pricing and Fixing `$0` Spend

LiteLLM prices every request from `model_prices_and_context_window.json` (browsable at https://models.litellm.ai/). Every rate is in **USD per single billable unit** (divide a vendor's "$X per 1M tokens" price by `1,000,000`, so `$2.50 / 1M` is `2.5e-06`).

If a custom, fine-tuned, or newly released model logs `$0` spend (also visible in the `litellm_zero_cost_requests_total` Prometheus metric), set explicit rates under `model_info`:

```yaml
model_list:
  - model_name: internal-fine-tune
    litellm_params:
      model: openai/ft:gpt-5.6:org:custom
      api_key: os.environ/OPENAI_API_KEY
    model_info:
      input_cost_per_token: 2.5e-06
      output_cost_per_token: 1.5e-05
      cache_read_input_token_cost: 2.5e-07
      max_input_tokens: 128000
      max_output_tokens: 16384
```

Key pricing fields:

- `input_cost_per_token` and `output_cost_per_token`: USD per token.
- `cache_read_input_token_cost` and `cache_creation_input_token_cost`: USD per cached token read or written.
- `output_cost_per_image`, `input_cost_per_second`, `output_cost_per_second`: USD per image or audio/video second.

## References

- All Supported Providers: https://docs.litellm.ai/docs/providers
- Model Cost Map: https://docs.litellm.ai/docs/proxy/model_cost_map
- Searchable Model Prices: https://models.litellm.ai/
