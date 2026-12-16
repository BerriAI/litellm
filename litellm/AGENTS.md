# litellm

## Example values

Docstrings, OpenAPI descriptions and generated types show example values, such as an address at example.com, a 555 phone number like +1 202-555-0123, and `sk-your-key` or an environment variable for a key. CI's example-pii step (`tests/code_coverage_tests/check_example_pii.py`) fails a line added to a Python file under `litellm/`, the lazy OpenAPI snapshot or the dashboard's generated API types that carries a real-looking one. A public inbox goes in that script's `PUBLIC_CONTACT_EMAILS`. A `# keep-example-pii` comment counts only as a real Python comment on the same line, never inside a docstring, since a docstring publishes the marker in the API reference. The marker never reaches the snapshot or the generated types, so a value that ends up in the API reference has to be an example value or a listed public inbox
