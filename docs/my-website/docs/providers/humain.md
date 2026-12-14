---
title: HUMAIN Node
description: Use HUMAIN Node models (HUMAIN M3, In-Kingdom sovereign models, embeddings) with LiteLLM.
---

# HUMAIN Node

[HUMAIN Node](https://node.humain.com) provides OpenAI-compatible (`/v1/chat/completions`, `/v1/responses`, `/v1/embeddings`) and Anthropic-compatible (`/v1/messages`) access to **HUMAIN M3** (428B MoE, 1M context, natively multimodal Arabic-first model) and sovereign In-Kingdom models.

## Environment Variables

```bash
export HUMAIN_NODE_API_KEY="sk-hn-..."
# Optional base URL override:
# export HUMAIN_NODE_API_BASE="https://api.node.humain.com/v1"
```

## Usage — Python SDK

```python
import os
import litellm

os.environ["HUMAIN_NODE_API_KEY"] = "sk-hn-..."

# HUMAIN M3 Limited Preview (guardrailed; non-streaming, thinking off)
response = litellm.completion(
    model="humain/humain-m3-preview",
    messages=[{"role": "user", "content": "اشرح متطلبات الفوترة الإلكترونية في السعودية بإيجاز."}],
)
print(response.choices[0].message.content)

# HUMAIN M3 Research Preview (streaming + thinking enabled)
stream = litellm.completion(
    model="humain/humain-m3-research-preview",
    messages=[{"role": "user", "content": "Compare Hijri and Gregorian date parsing edge cases."}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="")
```

## Usage — LiteLLM Proxy (`config.yaml`)

```yaml
model_list:
  - model_name: humain-m3
    litellm_params:
      model: humain/humain-m3-preview
      api_key: os.environ/HUMAIN_NODE_API_KEY
  - model_name: humain-m3-research
    litellm_params:
      model: humain/humain-m3-research-preview
      api_key: os.environ/HUMAIN_NODE_API_KEY
  - model_name: humain-embed
    litellm_params:
      model: humain/qwen3-embedding-8b
      api_key: os.environ/HUMAIN_NODE_API_KEY
```

## Supported Models

| LiteLLM Model Name | Mode | Notes |
|---|---|---|
| `humain/humain-m3-preview` | `chat` | 204.8K context, 16K max output, multimodal, Saudi alignment guardrail (\$0.30 / \$1.20 per 1M) |
| `humain/humain-m3-research-preview` | `chat` | 204.8K context, streaming + thinking enabled (\$0.30 / \$1.20 per 1M) |
| `humain/qwen3-embedding-8b` | `embedding` | In-Kingdom sovereign embedding model (\$0.05 / 1M input) |
| `humain/qwen3-reranker-4b` | `rerank` | In-Kingdom sovereign reranker (\$0.0923 / 1M input) |
