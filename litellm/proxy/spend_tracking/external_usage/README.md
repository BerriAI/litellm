# External coding tool usage

The proxy can import Claude Code and Cursor activity that never passed through it. It writes to the existing per-user Usage analytics. Imported data does not change proxy budgets, and it does not appear in request logs.

```yaml
general_settings:
  external_usage_sources:
    claude_code:
      api_key: os.environ/ANTHROPIC_ADMIN_API_KEY
    cursor:
      api_key: os.environ/CURSOR_ADMIN_API_KEY
    claude_code_otel: true
    lookback_days: 3
```

Configure only the sources you need. The proxy refreshes the last three completed UTC days every hour by default. A proxy admin can also send `POST /external-usage/pull` with a LiteLLM key to refresh immediately. Check each result's `failed` and `rows_written` fields. Each admin source accepts an optional `base_url` override for local testing.

To use Claude Code OpenTelemetry, send OTLP/HTTP logs to `/external-usage/v1/logs` with a proxy admin key. Use a trusted collector so the key stays off developer machines. Configure Claude Code with `CLAUDE_CODE_ENABLE_TELEMETRY=1`, `OTEL_LOGS_EXPORTER=otlp`, and your collector's endpoint. The collector should preserve `user.email` and forward only trusted exports. Both HTTP/protobuf and HTTP/JSON are supported. Claude Code signed in with only an API key may not set `user.email`. Use a trusted collector to attach that identity if needed.

The importer matches vendor email addresses case-insensitively against LiteLLM users and falls back to the email if there is no unique match. Claude Code admin reports only provide per-user attribution for named user actors. Claude Code spend is an estimate, while Cursor uses charged cents when available. OTLP contributes provisional API requests and spend until a Claude Code admin total is available for the same user, UTC day, and model. Admin totals replace the provisional totals rather than being added to them. The Claude Code admin API does not provide request counts, and retries of the same OTLP batch are not deduplicated in this POC.
