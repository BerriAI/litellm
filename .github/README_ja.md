<h1 align="center">LiteLLM</h1>
<p align="center">100以上のLLMプロバイダーを OpenAI / Anthropic 互換APIで統合するオープンソース AI Gateway と Python SDK。</p>
<p align="center">
  <a href="../README.md">English</a> | <a href="./README_zh.md">简体中文</a> | <b>日本語</b>
</p>
<h4 align="center">
  <a href="https://docs.litellm.ai/docs/simple_proxy?utm_source=github&utm_medium=readme&utm_campaign=readme-i18n&utm_content=ja" target="_blank">AI Gateway ドキュメント</a> |
  <a href="https://docs.litellm.ai/docs/providers?utm_source=github&utm_medium=readme&utm_campaign=readme-i18n&utm_content=ja" target="_blank">対応プロバイダー一覧</a> |
  <a href="https://docs.litellm.ai/rust-migration?utm_source=github&utm_medium=readme&utm_campaign=readme-i18n&utm_content=ja" target="_blank">Rust 高速パス</a> |
  <a href="https://docs.litellm.ai/docs/benchmarks?utm_source=github&utm_medium=readme&utm_campaign=readme-i18n&utm_content=ja" target="_blank">ベンチマーク</a> |
  <a href="https://www.litellm.ai/ai-gateway?utm_source=github&utm_medium=readme&utm_campaign=readme-i18n&utm_content=ja" target="_blank">公式サイト</a>
</h4>

---

## LiteLLM とは

LiteLLM は、OpenAI・Anthropic・Gemini・AWS Bedrock・Azure OpenAI・Vertex AI・DeepSeek・Qwen・Ollama・vLLM など 100 以上の LLM プロバイダーを単一の OpenAI / Anthropic 互換インターフェースで呼び出せるオープンソースの AI Gateway および Python SDK です。

- **統一 API**：プロバイダーごとの SDK や認証方式の違いを吸収し、モデル切り替えを容易にします。
- **Rust 高速パスによる低レイテンシ**：50 RPS のフル機能本番ベンチマーク（1,000 仮想キー、予算・レート制限有効、80 デプロイメント）で、中央値オーバーヘッド **0.9 ms**、p99 **1.8 ms**、ピークメモリ **357 MiB** を記録しています（再現用マニフェストと生データは [BerriAI/ai-gateway-bench](https://github.com/BerriAI/ai-gateway-bench) で公開）。
- **エンタープライズ向けガバナンス**：仮想キー、キー・ユーザー・チーム単位の予算と RPM/TPM 制限、Redis によるマルチレプリカ状態共有、自動フォールバックとクールダウン、ガードレール、コスト追跡、管理 UI を標準搭載。
- **MCP・コーディングエージェント対応**：[MCP Gateway](https://docs.litellm.ai/docs/mcp?utm_source=github&utm_medium=readme&utm_campaign=readme-i18n&utm_content=ja) と [A2A Gateway](https://docs.litellm.ai/docs/a2a?utm_source=github&utm_medium=readme&utm_campaign=readme-i18n&utm_content=ja) を内蔵し、Claude Code・Cursor・Codex・OpenHands などの共通ゲートウェイとして利用できます。

---

## クイックスタート：AI Gateway (Proxy Server)

`config.yaml` を作成し、クラウドおよび国内・グローバルの主要モデルをまとめて公開できます。

```yaml
model_list:
  # OpenAI
  - model_name: gpt-4o
    litellm_params:
      model: openai/gpt-4o
      api_key: os.environ/OPENAI_API_KEY

  # Anthropic Claude
  - model_name: claude-sonnet
    litellm_params:
      model: anthropic/claude-sonnet-4-6
      api_key: os.environ/ANTHROPIC_API_KEY

  # AWS Bedrock (東京リージョンの推論プロファイルと IAM ロール / AWS 認証情報を利用)
  - model_name: bedrock-claude
    litellm_params:
      model: bedrock/jp.anthropic.claude-sonnet-4-6
      aws_region_name: ap-northeast-1

  # Azure OpenAI
  - model_name: azure-gpt
    litellm_params:
      model: azure/<YOUR_DEPLOYMENT_NAME>
      api_base: os.environ/AZURE_API_BASE
      api_key: os.environ/AZURE_API_KEY

  # Google Vertex AI / Gemini
  - model_name: gemini-flash
    litellm_params:
      model: vertex_ai/gemini-3.8-flash
      vertex_project: <YOUR_GCP_PROJECT>
      vertex_location: asia-northeast1

  # DeepSeek / Qwen (DashScope)
  - model_name: deepseek-v3.2
    litellm_params:
      model: deepseek/deepseek-v3.2
      api_key: os.environ/DEEPSEEK_API_KEY

  - model_name: qwen-plus
    litellm_params:
      model: dashscope/qwen-plus
      api_key: os.environ/DASHSCOPE_API_KEY
      api_base: https://dashscope-intl.aliyuncs.com/compatible-mode/v1
```

### Docker で起動

マスターキーと利用するプロバイダーの環境変数を設定してから起動します（Bedrock / Vertex AI を使う場合は AWS 認証情報や GCP サービスアカウント JSON のマウント／環境変数も渡してください）：

```bash
export LITELLM_MASTER_KEY="sk-$(openssl rand -hex 24)"

docker run \
  -v "$(pwd)/config.yaml:/app/config.yaml" \
  -e LITELLM_MASTER_KEY="$LITELLM_MASTER_KEY" \
  -e OPENAI_API_KEY="$OPENAI_API_KEY" \
  -e ANTHROPIC_API_KEY="$ANTHROPIC_API_KEY" \
  -e AZURE_API_BASE="$AZURE_API_BASE" \
  -e AZURE_API_KEY="$AZURE_API_KEY" \
  -e DEEPSEEK_API_KEY="$DEEPSEEK_API_KEY" \
  -e DASHSCOPE_API_KEY="$DASHSCOPE_API_KEY" \
  -p 127.0.0.1:4000:4000 \
  docker.litellm.ai/berriai/litellm:main-stable \
  --config /app/config.yaml
```

### OpenAI SDK から呼び出す

```python
import os
import openai

client = openai.OpenAI(
    api_key=os.environ["LITELLM_MASTER_KEY"],
    base_url="http://localhost:4000",
)

response = client.chat.completions.create(
    model="claude-sonnet",
    messages=[{"role": "user", "content": "LiteLLM の特徴を 1 文で教えてください"}],
)
print(response.choices[0].message.content)
```

### Claude Code から利用する

LiteLLM は Anthropic `/v1/messages` エンドポイントに対応しているため、環境変数を指定するだけで Claude Code のトラフィックをゲートウェイ経由にできます。

```bash
export ANTHROPIC_BASE_URL="http://localhost:4000"
export ANTHROPIC_AUTH_TOKEN="$LITELLM_MASTER_KEY"
export ANTHROPIC_MODEL="claude-sonnet"
claude --model claude-sonnet
```

---

## Python SDK で直接呼び出す（プロキシ不要）

```bash
pip install litellm
```

```python
from litellm import completion

# OPENAI_API_KEY / ANTHROPIC_API_KEY / DEEPSEEK_API_KEY などを環境変数に設定
response = completion(
    model="openai/gpt-4o",
    messages=[{"role": "user", "content": "こんにちは、LiteLLM"}],
)
print(response.choices[0].message.content)
```

---

## 主要ドキュメント・リンク

- [完全版 README（英語）](../README.md)
- [Docker クイックスタート](https://docs.litellm.ai/docs/proxy/docker_quick_start?utm_source=github&utm_medium=readme&utm_campaign=readme-i18n&utm_content=ja)
- [Kubernetes / Helm デプロイガイド](https://docs.litellm.ai/docs/proxy/deploy/helm?utm_source=github&utm_medium=readme&utm_campaign=readme-i18n&utm_content=ja)
- [Rust 高速パスとベンチマーク](https://docs.litellm.ai/docs/benchmarks?utm_source=github&utm_medium=readme&utm_campaign=readme-i18n&utm_content=ja)
- [MCP Gateway ドキュメント](https://docs.litellm.ai/docs/mcp?utm_source=github&utm_medium=readme&utm_campaign=readme-i18n&utm_content=ja)
- [対応プロバイダー一覧](https://docs.litellm.ai/docs/providers?utm_source=github&utm_medium=readme&utm_campaign=readme-i18n&utm_content=ja)
- [Discord コミュニティ](https://discord.gg/wuPM9dRgDw) | [GitHub Issues](https://github.com/BerriAI/litellm/issues)
