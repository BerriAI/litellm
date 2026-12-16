# litellm

## Example values

Docstrings, OpenAPI descriptions and generated types show example values, such as an address at example.com, a 555 phone number like +1 202-555-0123, and `sk-your-key` or an environment variable for a key. CI's example-pii step (`tests/code_coverage_tests/check_example_pii.py`) fails a line added to a Python file under `litellm/`, the lazy OpenAPI snapshot or the dashboard's generated API types that carries a real-looking one. It checks every Python file in the package, since the repo is public and a value anywhere in it is published even when it never reaches the API reference. A public inbox goes in that script's `PUBLIC_CONTACT_EMAILS`, and an address format with a fixed real domain, like a GCP service account, uses angle-bracket parts such as `<service-account>@<project>.iam.gserviceaccount.com`. There is no per-line opt-out, because a comment on a `Field(description=...)` line would still let FastAPI publish the value
