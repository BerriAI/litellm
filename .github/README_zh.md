<h1 align="center">LiteLLM</h1>
<p align="center">开源 AI Gateway 与统一 Python SDK，使用 OpenAI / Anthropic 兼容格式接入 100+ 大模型提供商。</p>
<p align="center">
  <a href="../README.md">English</a> | <b>简体中文</b> | <a href="./README_ja.md">日本語</a>
</p>
<h4 align="center">
  <a href="https://docs.litellm.ai/docs/simple_proxy?utm_source=github&utm_medium=readme&utm_campaign=readme-i18n&utm_content=zh" target="_blank">AI Gateway 文档</a> |
  <a href="https://docs.litellm.ai/docs/providers?utm_source=github&utm_medium=readme&utm_campaign=readme-i18n&utm_content=zh" target="_blank">支持的模型提供商</a> |
  <a href="https://docs.litellm.ai/rust-migration?utm_source=github&utm_medium=readme&utm_campaign=readme-i18n&utm_content=zh" target="_blank">Rust 快速路径</a> |
  <a href="https://docs.litellm.ai/docs/benchmarks?utm_source=github&utm_medium=readme&utm_campaign=readme-i18n&utm_content=zh" target="_blank">性能基准</a> |
  <a href="https://docs.litellm.ai/docs/compare/litellm-vs-new-api?utm_source=github&utm_medium=readme&utm_campaign=readme-i18n&utm_content=zh" target="_blank">LiteLLM vs New API</a> |
  <a href="https://www.litellm.ai/ai-gateway?utm_source=github&utm_medium=readme&utm_campaign=readme-i18n&utm_content=zh" target="_blank">官网</a>
</h4>

---

## 什么是 LiteLLM

LiteLLM 是一个开源、可自托管的 AI Gateway（代理服务）和 Python SDK，让你用一套统一的 OpenAI 或 Anthropic 接口调用 100+ 模型服务（DeepSeek、通义千问 Qwen、Kimi、智谱 GLM、火山引擎豆包、MiniMax、OpenAI、Anthropic、Gemini、AWS Bedrock、Azure OpenAI、Ollama、vLLM 等）。

- **统一接口**：一套 API 适配 100+ 模型提供商，无需在多套 SDK 间切换。
- **Rust 快速路径高性能**：在 50 RPS 全功能生产基准测试（1,000 个虚拟密钥、预算限流、80 个部署）下，LiteLLM Rust 路径中位延迟仅 **0.9 ms**、p99 **1.8 ms**、峰值内存 **357 MiB**（完整配置与原始数据见 [BerriAI/ai-gateway-bench](https://github.com/BerriAI/ai-gateway-bench)）。
- **企业级治理开箱即用**：虚拟密钥、按密钥/用户/团队的预算与 RPM/TPM 限流、Redis 多副本共享状态、故障自动冷却与重试、Guardrails 安全护栏、Spend 日志与 Web 管理后台。
- **MCP 与编码 Agent 支持**：内置 [MCP Gateway](https://docs.litellm.ai/docs/mcp?utm_source=github&utm_medium=readme&utm_campaign=readme-i18n&utm_content=zh) 和 [A2A Gateway](https://docs.litellm.ai/docs/a2a?utm_source=github&utm_medium=readme&utm_campaign=readme-i18n&utm_content=zh)，可直接作为 Claude Code、Cursor、Codex、OpenHands、CrewAI、Aider 等工具的统一模型网关。

---

## 快速开始：国内主流模型一键配置

创建 `config.yaml`，将 DeepSeek、通义千问（DashScope）、Kimi（Moonshot）、智谱 GLM（Z.AI）、火山引擎（Volcengine）和 MiniMax 统一暴露为标准 OpenAI / Anthropic 接口：

```yaml
model_list:
  # DeepSeek (deepseek-v3.2 / deepseek-r1)
  - model_name: deepseek-v3.2
    litellm_params:
      model: deepseek/deepseek-v3.2
      api_key: os.environ/DEEPSEEK_API_KEY

  # 通义千问 Qwen (阿里云 DashScope，北京区 / 国际区可选)
  - model_name: qwen-plus
    litellm_params:
      model: dashscope/qwen-plus
      api_key: os.environ/DASHSCOPE_API_KEY
      api_base: https://dashscope.aliyuncs.com/compatible-mode/v1
      # 国际版请使用 https://dashscope-intl.aliyuncs.com/compatible-mode/v1

  # Kimi (Moonshot AI，中国区 / 国际区可选)
  - model_name: kimi-k3
    litellm_params:
      model: moonshot/kimi-k3
      api_key: os.environ/MOONSHOT_API_KEY
      api_base: https://api.moonshot.cn/v1
      # 国际版请使用 https://api.moonshot.ai/v1

  # 智谱 GLM (Z.AI)
  - model_name: glm-4.7
    litellm_params:
      model: zai/glm-4.7
      api_key: os.environ/ZAI_API_KEY

  # 火山引擎 Volcengine (豆包 / Ark 推理接入点)
  - model_name: doubao
    litellm_params:
      model: volcengine/<YOUR_ENDPOINT_ID>
      api_key: os.environ/VOLCENGINE_API_KEY

  # MiniMax
  - model_name: minimax-m2.1
    litellm_params:
      model: minimax/MiniMax-M2.1
      api_key: os.environ/MINIMAX_API_KEY
```

### 使用 Docker 启动 AI Gateway

先设置主密钥与所需提供商的环境变量，再启动本地网关：

```bash
export LITELLM_MASTER_KEY="sk-$(openssl rand -hex 24)"

docker run \
  -v "$(pwd)/config.yaml:/app/config.yaml" \
  -e LITELLM_MASTER_KEY="$LITELLM_MASTER_KEY" \
  -e DEEPSEEK_API_KEY="$DEEPSEEK_API_KEY" \
  -e DASHSCOPE_API_KEY="$DASHSCOPE_API_KEY" \
  -e MOONSHOT_API_KEY="$MOONSHOT_API_KEY" \
  -e ZAI_API_KEY="$ZAI_API_KEY" \
  -e VOLCENGINE_API_KEY="$VOLCENGINE_API_KEY" \
  -e MINIMAX_API_KEY="$MINIMAX_API_KEY" \
  -p 127.0.0.1:4000:4000 \
  docker.litellm.ai/berriai/litellm:main-stable \
  --config /app/config.yaml
```

### 通过 OpenAI SDK 调用

```python
import os
import openai

client = openai.OpenAI(
    api_key=os.environ["LITELLM_MASTER_KEY"],
    base_url="http://localhost:4000",
)

response = client.chat.completions.create(
    model="deepseek-v3.2",
    messages=[{"role": "user", "content": "用一句话介绍 LiteLLM"}],
)
print(response.choices[0].message.content)
```

### 接入 Claude Code 等编码工具

LiteLLM 原生支持 Anthropic `/v1/messages` 协议，可直接将 Claude Code 指向本地或团队的 LiteLLM 网关：

```bash
export ANTHROPIC_BASE_URL="http://localhost:4000"
export ANTHROPIC_AUTH_TOKEN="$LITELLM_MASTER_KEY"
export ANTHROPIC_MODEL="deepseek-v3.2"
claude --model deepseek-v3.2
```

---

## Python SDK 直接调用（无需启动代理）

```bash
pip install litellm
```

```python
from litellm import completion

# 只需设置对应环境变量（例如 DEEPSEEK_API_KEY 或 DASHSCOPE_API_KEY）
response = completion(
    model="deepseek/deepseek-v3.2",
    messages=[{"role": "user", "content": "你好，LiteLLM"}],
)
print(response.choices[0].message.content)
```

---

## 国内模型环境变量与文档速查

| 提供商 | 模型前缀 | 环境变量 | 提供商文档 |
| --- | --- | --- | --- |
| DeepSeek | `deepseek/` | `DEEPSEEK_API_KEY` | [DeepSeek 文档](https://docs.litellm.ai/docs/providers/deepseek?utm_source=github&utm_medium=readme&utm_campaign=readme-i18n&utm_content=zh) |
| 通义千问 Qwen (DashScope / QwenCloud) | `dashscope/` 或 `qwencloud/` | `DASHSCOPE_API_KEY` | [DashScope 文档](https://docs.litellm.ai/docs/providers/dashscope?utm_source=github&utm_medium=readme&utm_campaign=readme-i18n&utm_content=zh) |
| Kimi (Moonshot AI) | `moonshot/` | `MOONSHOT_API_KEY` | [Moonshot 文档](https://docs.litellm.ai/docs/providers/moonshot?utm_source=github&utm_medium=readme&utm_campaign=readme-i18n&utm_content=zh) |
| 智谱 GLM (Z.AI) | `zai/` | `ZAI_API_KEY` | [Z.AI 文档](https://docs.litellm.ai/docs/providers/zai?utm_source=github&utm_medium=readme&utm_campaign=readme-i18n&utm_content=zh) |
| 火山引擎 Volcengine (豆包) | `volcengine/` | `VOLCENGINE_API_KEY` 或 `ARK_API_KEY` | [Volcengine 文档](https://docs.litellm.ai/docs/providers/volcano?utm_source=github&utm_medium=readme&utm_campaign=readme-i18n&utm_content=zh) |
| MiniMax | `minimax/` | `MINIMAX_API_KEY` | [MiniMax 文档](https://docs.litellm.ai/docs/providers/minimax?utm_source=github&utm_medium=readme&utm_campaign=readme-i18n&utm_content=zh) |

---

## 更多文档与社区

- [完整英文 README](../README.md)
- [Docker 快速部署指南](https://docs.litellm.ai/docs/proxy/docker_quick_start?utm_source=github&utm_medium=readme&utm_campaign=readme-i18n&utm_content=zh)
- [Kubernetes / Helm 生产部署](https://docs.litellm.ai/docs/proxy/deploy/helm?utm_source=github&utm_medium=readme&utm_campaign=readme-i18n&utm_content=zh)
- [Rust 快速路径与性能基准](https://docs.litellm.ai/docs/benchmarks?utm_source=github&utm_medium=readme&utm_campaign=readme-i18n&utm_content=zh)
- [LiteLLM vs New API 对比指南](https://docs.litellm.ai/docs/compare/litellm-vs-new-api?utm_source=github&utm_medium=readme&utm_campaign=readme-i18n&utm_content=zh)
- [MCP Gateway 接入文档](https://docs.litellm.ai/docs/mcp?utm_source=github&utm_medium=readme&utm_campaign=readme-i18n&utm_content=zh)
- [Claude Code 接入指南](https://docs.litellm.ai/docs/tutorials/claude_responses_api?utm_source=github&utm_medium=readme&utm_campaign=readme-i18n&utm_content=zh)
- [Discord 社区](https://discord.gg/wuPM9dRgDw) | [GitHub Issues](https://github.com/BerriAI/litellm/issues)
