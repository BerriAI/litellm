# /live-pr-risk at ba1ede1472f646571352695df483fa903552cc42

Base is the merge base e7a5ed113ae7950c23d7294c11994a8ac737297b. Both trees ran side by side on the dev VM as live proxies with 4 workers (2 workers in the session legs, 1 worker in one SSE leg). Each side had its own Postgres 16 and its own Jaeger 1.62 for spans, plus forwarding recorders in front of real OpenAI and real Anthropic. The rig also had a real MCP server (mcp SDK), two A2A agents, a plugin backend and the admin MCP server. The Mixpanel preset and the langfuse SDK exported to Jaeger stand-ins, because Langfuse Cloud answered 403 (usage threshold) and there is no Mixpanel token.

- `rig/` holds the drivers. `up.sh` starts the infra, `runmode.sh <mode> [group] [missing_session_id] [workers]` runs one A/B leg, `drive.py` sends the cells, `collect.py` reads back spans, spend rows and the recorded upstream headers, `compare.py` diffs base against head, and `judge.py` maps each flag-on difference to the PR's declared changes.
- `legs/<mode>-<group>/` holds the configs, `cells-{a,b}.jsonl` (raw client answers and upstream headers, a = base, b = head) and `obs-{a,b}.jsonl` (normalized observations).
- `summary/` holds every comparison, plus `proxy-log-summary.txt`, which gives the tracebacks, worker exits, context-detach errors and loaded tree per proxy.

Modes:
- `unset`, `false`
- `env`: `OTEL_IGNORE_CONTEXT_PROPAGATION=true` as an env var
- `cfg`: the same flag set only in the config's `environment_variables`
- `v1env`: OTel v1 with the env var set
- `*nootel` and `*nocb`: v2 with only the langfuse callback, and with no callbacks

The README defect is reproduced in `readme-defect.txt`.
