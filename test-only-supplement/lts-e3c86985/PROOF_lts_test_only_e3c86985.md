# LTS pagination, test-only tip `e3c86985`: verification supplement

Candidate `e3c86985ff87488e641b41eba7c4c6f9f2382426` on `litellm_backport_mcp_pagination_lts_1_108_x`, base `3961ecf4edb94aebe06069afb3422c1d922ce155`, previous tip `5c378d0509914200cf089107a5a86b54b20f08ea`

## Scope of the new commits

Three commits on top of `5c378d05`, touching only `tests/unit/proxy/_experimental/mcp_server/test_catalog.py` (126 insertions, 96 deletions). `git diff 5c378d05 e3c86985 -- litellm` is empty, so production code is byte-identical to `5c378d05`. See `results/diff_scope.txt`

Because production is unchanged, the live evidence recorded at `5c378d05` (`lts-pagination/`, `cross-worker/`) was not rerun. No live gateway was started for this supplement

The intermediate tips `2eb749cb` and `1f456a50` are superseded. `1f456a50` had the same test counts as below and an interrupted gate run, which is not reported as a result

## Tests

Files run: `tests/unit/proxy/_experimental/mcp_server/test_catalog.py` and `tests/unit/proxy/_experimental/mcp_server/test_state_tokens.py`, `pytest -q -n 0 -p no:cacheprovider --timeout=300`

| Run | Result | Log |
|---|---|---|
| Base `3961ecf4`, base tests | 72 passed | `results/base.pytest.log` |
| Head `e3c86985`, head tests | 95 passed | `results/head.pytest.log` |
| Head `test_catalog.py` on base source | 8 failed, 68 passed | `results/sensitivity.pytest.log` |

All 8 failures are `test_continuation_returns_the_next_page_while_the_client_ip_keeps_the_same_visible_servers` (4 catalogs times 2 changed-IP cases), raised by production `catalog.py` with "Pagination scope or snapshot changed; start a fresh listing". The visibility and caller rejection tests pass on base, as expected

Coverage at head from these two files (`results/head.report.txt`): `catalog.py` 65%, `state_tokens.py` 100%

## Gates at `e3c86985`, base `3961ecf4`

| Gate | Exit |
|---|---|
| ruff format, changed `litellm` file (`catalog.py`) | 0 |
| MCP operation boundary | 0 |
| ruff, `litellm` | 0 |
| ruff, `tests` | 0 |
| strict ruff rule counts | 0 |
| type discipline | 0 |
| test quality | 0 |
| circular imports | 0 |
| OpenAPI docs | 0 |
| basedpyright type check | 0 |
| import safety | 0 |

Per-gate logs are in `results/gates/`. Tool versions are in `results/gates/gate_versions.txt`. A format check of the test file itself was not run, since CI's format step only covers changed `litellm` files

## Not verified here

Live behavior at `e3c86985` (not rerun, production identical to `5c378d05`). GitHub CI status
