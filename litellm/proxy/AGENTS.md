# Proxy

## Rust forwarding

`proxy_server.py`, routes, auth and middleware never know whether Rust is in front of the proxy, and none of them may branch on it. `proxy_cli.py` only describes what it would serve with as a `rust_forward.server.PythonServer`, calls `rust_forward.supervisor.supervise`, and merges the options `rust_forward.mode` returns, which are identities when forwarding is off. Every forwarding decision lives in `rust_forward/`, and `rust_forward/AGENTS.md` states the contract

## Example values

Docstrings, OpenAPI descriptions and generated types show example values, such as an address at example.com, a 555 phone number like +1 202-555-0123, and `sk-your-key` or an environment variable for a key. CI's example-pii step (`tests/code_coverage_tests/check_example_pii.py`) fails a line added here, in `litellm/enterprise/`, `litellm/integrations/lens/proxy/` or `litellm/types/` that carries a real-looking one. A public inbox goes in that script's `PUBLIC_CONTACT_EMAILS`, and a `# keep-example-pii` comment works only outside docstrings, since a docstring publishes the marker in the API reference
