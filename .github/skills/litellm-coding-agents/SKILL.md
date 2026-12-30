---
name: litellm-coding-agents
description: Connect coding agents and IDE assistants (Claude Code, OpenAI Codex CLI, OpenCode, Cursor, and GitHub Copilot / VS Code) to LiteLLM via zero-config litellm --local or a shared LiteLLM Gateway. Use when routing coding tools across OpenAI, Anthropic, Gemini, OpenRouter, or Ollama.
---

# LiteLLM for Coding Agents and IDEs

Use this skill when connecting Claude Code, Codex CLI, OpenCode, Cursor, or VS Code / GitHub Copilot to LiteLLM, either locally with zero config or against a shared team gateway.

## Path 1: Zero-Config Solo Dev (`litellm --local`)

Available in LiteLLM `v1.117.0+`. No Docker, no PostgreSQL, and no `config.yaml` required.

Start the local loopback proxy (`127.0.0.1:4000`). It auto-discovers provider API keys in your shell (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `DEEPSEEK_API_KEY`, and more) and probes local Ollama (`127.0.0.1:11434`):

```bash
export OPENAI_API_KEY="<API_KEY>" # or any supported provider key / running Ollama
uvx 'litellm[proxy]' --local
```

Launch any coding agent against that local proxy with `lite <agent> --local` (run via `uvx --from 'litellm[cli]'` if `lite` is not installed on your PATH; opens an interactive model picker across all discovered models, or pass `--model` for non-interactive runs):

```bash
# Interactive NxN pairing (for example Claude Code on OpenAI, Codex on Claude, or offline Ollama)
uvx --from 'litellm[cli]' lite claude --local
uvx --from 'litellm[cli]' lite codex --local
uvx --from 'litellm[cli]' lite opencode --local

# Non-interactive / scriptable launch (or bare `lite` after `uv tool install 'litellm[cli]'`)
uvx --from 'litellm[cli]' lite claude --local --model openai/gpt-5.6
```

`lite <agent> --local` automatically discovers the running local proxy's ephemeral token from `~/.litellm/local-proxy-<port>.json`. If no local proxy is running and `litellm[proxy]` is installed in the same Python environment, `lite` spawns and cleans it up automatically.

## Path 2: Shared Team Gateway (Virtual Keys or SSO)

Point coding agents at your hosted LiteLLM Proxy (`https://litellm.example.com`) so teams get centralized virtual keys, budgets, fallbacks, and spend logs.

### Claude Code

```bash
export ANTHROPIC_BASE_URL="https://litellm.example.com"
export ANTHROPIC_AUTH_TOKEN="$LITELLM_VIRTUAL_KEY"
claude
```

### OpenAI Codex CLI

Configure `~/.codex/config.toml` with a custom OpenAI-compatible provider pointing at your gateway's `/v1` endpoint, and export `LITELLM_API_KEY`:

```toml
model_provider = "litellm"
model = "openai/gpt-5.6"

[model_providers.litellm]
name = "LiteLLM"
base_url = "https://litellm.example.com/v1"
env_key = "LITELLM_API_KEY"
wire_api = "responses"
```

### VS Code / GitHub Copilot Chat

1. Install the LiteLLM VS Code extension from `litellm/vscode-extension` (or download the `litellm-vscode` build artifact from GitHub Actions).
2. Open the Command Palette and run `Chat: Manage Language Models` -> **Add Models** -> **LiteLLM**.
3. Enter your gateway URL (`https://litellm.example.com`) and your virtual key (or `lite auth print-token` on an SSO-enabled gateway).
4. The extension queries `GET /model_group/info` so the VS Code model picker lists every model your key can access, along with pricing and reasoning-effort controls.

### Cursor / OpenCode

Set the custom OpenAI-compatible base URL to `https://litellm.example.com/v1` (or `http://127.0.0.1:4000/v1` for local mode) and pass your LiteLLM key as the API key. Use the exact model IDs returned by `GET /v1/models`.

## Troubleshooting

- **Model not found / mismatch errors:** Run `curl -sS -H "Authorization: Bearer $LITELLM_API_KEY" http://127.0.0.1:4000/v1/models` to see exact exposed model names. LiteLLM does not silently alias provider models unless configured in `config.yaml`.
- **Port conflict on 4000:** Pass `--port 4001` to both `litellm --local --port 4001` and `lite claude --local --port 4001`.

## References

- Local Quickstart: https://docs.litellm.ai/docs/proxy/local_quick_start
- Claude Code Setup: https://docs.litellm.ai/docs/proxy/client_setup/claude_code
- Codex CLI Setup: https://docs.litellm.ai/docs/proxy/client_setup/codex_cli
- GitHub Copilot / VS Code: https://docs.litellm.ai/docs/tutorials/github_copilot_integration
- OpenCode Setup: https://docs.litellm.ai/docs/tutorials/opencode_integration
