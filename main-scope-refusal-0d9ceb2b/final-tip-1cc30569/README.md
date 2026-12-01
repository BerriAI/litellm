# Final tip 1cc30569: test-only change on top of 0d9ceb2b

Verification evidence only. `1cc305699daf1943c0571288ea87821c3be4c807` is one commit on `0d9ceb2be78f491cd50030755399633931548876`. Its whole diff is `test_only_diff_0d9ceb2b_to_1cc30569.diff`, 11 lines in the `_drop_grant_generation` helper of `tests/unit/proxy/mcp_server/test_db_credentials.py`. The `litellm/` tree object is `484f1877bdd2aa5c11484b8f8085311b6abf1386` at both commits, so production code is byte-identical. Merge base with main is still `f8d7ea422d124b5b25f1d6eba3c19578c5738ac8`.

Same container image, environment, Rust bridge artifact, database and scripts as the parent directory. Nothing was built or installed.

## Run at 1cc30569

- `tests/unit/proxy/mcp_server/test_db_credentials.py` in full: 188 passed, `test_db_credentials.log`.
- Gates against the merge base, `gates/`: ruff format on changed files, MCP operation boundary, ruff on `litellm`, ruff on `tests`, strict ruff delta, type discipline delta, test quality delta, circular imports and the two migration checks all exit 0. No rule grew.
- Refusal matrix through the gateway, 2 workers plus Redis, gateway and fixture restarted on this tip: `refusal_bodies_2workers.json`. `caller_bodies_final_vs_candidate.txt` compares the 14 caller responses with `0d9ceb2b` and with the baseline, 0 different from either. The note `['admin:x']` is saved after the refusal for all 7 operations.
- Grant races, 45 rows: `grant_checks_raw.log`. `grant_checks_0d9ceb2b_vs_1cc30569.diff` is the whole difference from the `0d9ceb2b` run, one row (H5 on the grant with neither field), where two concurrent refusals store the same two scopes in the other order. That order is not fixed by either refusal winning first. Row I4 is unchanged on all three shapes.

## Not rerun at 1cc30569

The sign-in after a refusal (section 5 of the parent README) was tested at `0d9ceb2b` and is kept under that label. The same holds for the two mapped files with coverage, the baseline sensitivity of the 26 new cases, and the wider MCP unit directory. Production code is identical, and the changed helper lives in `test_db_credentials.py`, which was rerun in full. The canonical basedpyright delta gate and the OpenAPI docs gate were not run here, as before.
