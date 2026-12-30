---
name: litellm-proxy-deploy
description: Deploy and operate LiteLLM AI Gateway with Docker Compose, Kubernetes Helm, PostgreSQL, the Admin UI, virtual keys, budgets, and model fallbacks. Use when a user asks to spin up, configure, harden, or troubleshoot a self-hosted LiteLLM Proxy.
---

# LiteLLM Proxy Deployment

Use this skill when deploying LiteLLM Proxy (AI Gateway) with Docker Compose or Kubernetes Helm, configuring `config.yaml`, managing virtual keys and budgets, or troubleshooting proxy startup.

## Choose the Right Mode

- **Zero-config local dev (no Docker, no DB):** Use `litellm --local` (see the `litellm-coding-agents` skill).
- **Full gateway with Admin UI, virtual keys, and spend tracking:** Run LiteLLM Proxy with PostgreSQL via Docker Compose or Helm.

## Quickstart with Docker Compose

Download the official quickstart stack and generate both required keys in `.env`:

```bash
curl -sSLO https://github.com/BerriAI/litellm/raw/main/litellm/deploy/docker/docker-compose.quickstart.yml
[ -f .env ] || printf 'LITELLM_BIND=127.0.0.1:\nLITELLM_MASTER_KEY=sk-%s\nLITELLM_SALT_KEY=sk-%s\n' "$(openssl rand -hex 32)" "$(openssl rand -hex 32)" > .env
docker compose -f docker-compose.quickstart.yml up -d
```

- Admin UI is served at `http://localhost:4000/ui` (username `admin`, password is your `LITELLM_MASTER_KEY`).
- Pin a tested release tag or digest before production (for example `ghcr.io/berriai/litellm:v1.117.0` or `docker.litellm.ai/berriai/litellm:v1.117.0`).

### Critical Image and Key Rules

- **Non-root image (`v1.111.0+`):** The standard `ghcr.io/berriai/litellm:<tag>` image already runs as `nonroot` (UID/GID `65532:65532`). Separate `litellm-non_root` tags were discontinued in `v1.111.0`. If upgrading from `litellm-non_root`, update volume permissions or Kubernetes `runAsUser`/`fsGroup` from `65534` to `65532`.
- **Never rotate `LITELLM_SALT_KEY` in place:** `LITELLM_SALT_KEY` encrypts provider credentials stored in PostgreSQL. Changing it makes stored keys unreadable until re-entered. Back it up in your secrets manager before first boot.
- **Database persistence:** To persist models, MCP servers, guardrails, and keys added through the UI or Management API, set `DATABASE_URL` and `STORE_MODEL_IN_DB=True` (or `general_settings.store_model_in_db: true` in `config.yaml`).

## Production `config.yaml` Pattern

Keep provider API keys out of `config.yaml` by referencing environment variables with `os.environ/<VAR>`:

```yaml
model_list:
  - model_name: gpt-primary
    litellm_params:
      model: openai/gpt-5.6
      api_key: os.environ/OPENAI_API_KEY
  - model_name: claude-fallback
    litellm_params:
      model: anthropic/claude-sonnet-5-6
      api_key: os.environ/ANTHROPIC_API_KEY

router_settings:
  routing_strategy: simple-shuffle
  num_retries: 2
  fallbacks:
    - gpt-primary: ["claude-fallback"]

general_settings:
  master_key: os.environ/LITELLM_MASTER_KEY
  database_url: os.environ/DATABASE_URL
  store_model_in_db: true
```

When running multiple workers or replicas, configure Redis in `router_settings` (`redis_host`, `redis_port`, `redis_password`) so rate-limit counters, cooldowns, and budgets stay synchronized across pods.

## Kubernetes (Helm)

Install from the official OCI Helm chart, referencing a Kubernetes Secret for `LITELLM_MASTER_KEY`, `LITELLM_SALT_KEY`, `DATABASE_URL`, and provider keys:

```bash
helm upgrade --install litellm oci://ghcr.io/berriai/litellm/chart/litellm \
  --namespace litellm --create-namespace \
  -f values.yaml
```

Set `gateway.config.proxy_config` in `values.yaml` (or mount a ConfigMap), configure `livenessProbe` on `/health/liveliness` and `readinessProbe` on `/health/readiness`, and run Prisma migrations via a pre-upgrade Job or init container rather than racing across replicas.

## Virtual Keys, Budgets, and Verification

Create a scoped virtual key with a monthly budget and allowed models:

```bash
curl -sS -X POST http://localhost:4000/key/generate \
  -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "key_alias": "backend-service",
    "models": ["gpt-primary", "claude-fallback"],
    "max_budget": 50.0,
    "budget_duration": "30d",
    "rpm_limit": 120
  }'
```

Verify the proxy with a live request using the returned virtual key:

```bash
curl -sS http://localhost:4000/v1/chat/completions \
  -H "Authorization: Bearer $LITELLM_VIRTUAL_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "gpt-primary", "messages": [{"role": "user", "content": "ping"}]}'
```

## References

- Docker Quickstart: https://docs.litellm.ai/docs/proxy/docker_quick_start
- Helm Deployment: https://docs.litellm.ai/docs/proxy/deploy/helm
- Virtual Keys: https://docs.litellm.ai/docs/proxy/virtual_keys
- Config Reference: https://docs.litellm.ai/docs/proxy/config_settings
