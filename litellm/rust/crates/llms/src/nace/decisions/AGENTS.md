# rules

- Speaks the System One wire, with base64 images sent as data URLs and remote image URLs refused. `drex-v2.0` takes no images
- Every call names LiteLLM in `X-Nace-Client`, as `litellm/<version>`, the version from `pyproject.toml` when the crate is built

# references

- `litellm/llms/nace/decisions/transformation.py` (`NaceDecisionsConfig`)
