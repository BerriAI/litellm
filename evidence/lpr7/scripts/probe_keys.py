"""Probe each provider key with a minimal direct call; prints only status codes, never values."""
import sys
from pathlib import Path
import httpx

KEYS = ("OPENAI_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY", "LITELLM_LICENSE")
env = {}
for line in Path("~/litellm/.env").read_text().splitlines():
    if "=" in line and not line.lstrip().startswith("#"):
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip()
        if k in KEYS:
            if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
                v = v[1:-1]
            env[k] = v
print("present:", sorted(env))
r = httpx.post("https://api.openai.com/v1/chat/completions", headers={"Authorization": f"Bearer {env['OPENAI_API_KEY']}"},
               json={"model": "gpt-4.1-mini", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}, timeout=60)
print("openai", r.status_code, (r.json().get("error") or {}).get("code") if r.status_code != 200 else "ok")
r = httpx.post("https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-lite:generateContent",
               headers={"x-goog-api-key": env["GEMINI_API_KEY"]}, json={"contents": [{"parts": [{"text": "hi"}]}]}, timeout=60)
print("gemini", r.status_code)
r = httpx.post("https://api.anthropic.com/v1/messages", headers={"x-api-key": env["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"},
               json={"model": "claude-haiku-4-5", "max_tokens": 1, "messages": [{"role": "user", "content": "hi"}]}, timeout=60)
print("anthropic", r.status_code, r.json().get("error", {}).get("type") if r.status_code != 200 else "ok")
