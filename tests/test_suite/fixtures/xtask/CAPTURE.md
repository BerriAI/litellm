# Capture of the real tool outputs

The tests below read output files that only a real run can produce. They are captured once, at
the checkpoint where the test suite is built, and committed here together with `SOURCE.md`.
Until then the tests that read them fail with a message naming this file.

| Fixture | Read by | Capture command (from the repository root) |
|---|---|---|
| `libtest_list.txt` | `xtask::parity::results_parsing::the_captured_list_output_names_every_harness_test` | `cargo test --release --test test_suite harness:: -- --skip api_http::harness:: --skip sandbox_runner::harness:: --list > tests/test_suite/fixtures/xtask/libtest_list.txt` |
| `libtest_run.txt` | `xtask::parity::results_parsing::the_captured_run_output_accounts_for_the_listed_tests` | `cargo test --release --test test_suite harness:: -- --skip api_http::harness:: --skip sandbox_runner::harness:: > tests/test_suite/fixtures/xtask/libtest_run.txt` |
| `llvm_cov_summary.json` | `xtask::coverage_gate::the_captured_llvm_cov_summary_is_readable_and_names_the_gated_paths` | `cargo llvm-cov --no-report --release --test test_suite`, then `cargo llvm-cov report --json --summary-only > tests/test_suite/fixtures/xtask/llvm_cov_summary.json` |

`SOURCE.md` records, for each file, the command above, the date and the output of
`git rev-parse HEAD`. A fixture is never edited by hand and never replaced by constructed text.
