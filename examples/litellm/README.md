# LiteLLM proxy: models-metadata on the model listing

- Upstream: `BerriAI/litellm`, tip `cc81c418` (main). Re-checked later at `9da09d70`: the patch
  still applies.
- Deliverable: `models-metadata.patch`.
- Integration point: `model_list` in `litellm/proxy/proxy_server.py`, at both returns of the
  listing (`/v1/models`, `/models`): `check_listing(model_data)` and `check_listing(listing)`.
- Behavior: a new module `litellm/proxy/common_utils/models_metadata.py` walks each entry's
  `describedby` extension against the grammar and logs a warning per key outside it. It never
  raises and never changes the listing. The grammar is embedded by
  `models_metadata_grammar.py`, generated from `grammar.v0.paths.tsv`.
- Verification: the oracle was exercised in a stub package (the real import needs the unbuilt Rust
  bridge): a clean facts document and the descriptor warn nothing, and `bogus`,
  `rate_limits.concurrency.scope=galaxy` and a string `requests` each warn. `git apply --check
  --reverse` passes. The unit test at `tests/unit/proxy/common_utils/test_models_metadata.py` was
  not run because `import litellm` fails without the Rust extension in this checkout.

- Draft PR: https://github.com/BerriAI/litellm/pull/56099
