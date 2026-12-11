"""Splits the bundled cost map into one JSON file per litellm_provider and reports sizes and load times."""

import collections, gzip, json, sys, time
from pathlib import Path

src = Path(sys.argv[1] if len(sys.argv) > 1 else "model_prices_and_context_window.json")
out = Path(sys.argv[2] if len(sys.argv) > 2 else "/tmp/cost_shards")
out.mkdir(parents=True, exist_ok=True)
raw = src.read_bytes()
t = time.perf_counter()
table = json.loads(raw)
full_ms = (time.perf_counter() - t) * 1e3
shards = collections.defaultdict(dict)
for model, info in table.items():
    shards[info.get("litellm_provider", "_unknown") if isinstance(info, dict) else "_unknown"][model] = info
rows = []
for provider, models in shards.items():
    data = json.dumps(models, separators=(",", ":")).encode()
    (out / f"{provider.replace(chr(47), chr(95))}.json").write_bytes(data)
    t = time.perf_counter()
    json.loads(data)
    rows.append((len(data), len(gzip.compress(data)), len(models), (time.perf_counter() - t) * 1e3, provider))
rows.sort(reverse=True)
print(
    f"full: {len(raw) / 1e6:.2f}MB, {len(gzip.compress(raw)) / 1e6:.2f}MB gz, {len(table)} models, json.loads {full_ms:.0f}ms; {len(rows)} shards"
)
for size, gz, n, ms, provider in rows[:12]:
    print(f"{size / 1e3:8.0f}KB {gz / 1e3:6.0f}KB gz {n:5d} models {ms:5.1f}ms  {provider}")
core = {"openai", "anthropic", "text-completion-openai"}
print(
    "openai+anthropic shards:",
    sum(r[0] for r in rows if r[4] in core) / 1e3,
    "KB,",
    sum(r[3] for r in rows if r[4] in core),
    "ms",
)
