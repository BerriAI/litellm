# Source of the captured fixtures

The harness tests are the top-level `harness::` module of the suite; the two `--skip` filters
leave out the `harness::` modules of `api_http` and `sandbox_runner`, which the substring filter
`harness::` also matches.

| File | Command (repository root, `release-fast` profile) | Date | `git rev-parse HEAD` |
|---|---|---|---|
| `libtest_list.txt` | `cargo test --profile release-fast --test test_suite harness:: -- --skip api_http::harness:: --skip sandbox_runner::harness:: --list` | 2026-12-03 | 25e8cc458073b6ddb64426747c28a002e87862dd |
| `libtest_run.txt` | `cargo test --profile release-fast --test test_suite harness:: -- --skip api_http::harness:: --skip sandbox_runner::harness::` | 2026-12-03 | 25e8cc458073b6ddb64426747c28a002e87862dd |
