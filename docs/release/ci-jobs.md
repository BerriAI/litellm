# CI jobs for the strict release gate

The CI platform and runner are not chosen yet (plan decision OD-3, user question U1). This page only describes the four jobs and the commands they call, so any platform can run them. No platform configuration file exists, and none is added until the user names a platform.

Status of the commands. `xtask zero-python` exists. `xtask strict-scan`, `xtask release-gate` and `xtask replay-gate` are specified by the P12 plan (Tasks 7 to 9 and 25 to 26) and are not in the tree yet. Until they land, a job that names them cannot run.

## Rules that hold for every job

Every cargo command uses `--profile release-fast`. The only test entry is `cargo test --profile release-fast --test test_suite`. The runner is Linux x86_64, because the G7 and G8 samplers read `/proc` and the adr_007 baseline is a Linux topology.

Nobody adds a parameter to `release-gate` to make a job pass. A failing job is fixed in the code, the recordings or the environment. A waiver goes through `docs/parity/waivers.toml` and its approver rules, never through a flag.

The coverage tooling is pinned to exact versions so two runs measure the same thing. The pinned version of `cargo-llvm-cov` is not chosen yet and stays empty here until the user confirms it. The `llvm-tools-preview` component is already listed in `rust-toolchain.toml`, so it follows the pinned toolchain channel. The platform job definition must install both from a downloaded file whose SHA-256 is checked, never from a piped remote script.

## strict-release

Runs once per cut-over attempt, on the commit that is proposed for release.

```
xtask release-gate --profile cutover --rc-report <file> --runs <dir>...
```

It needs PostgreSQL and Redis (`LITELLM_TEST_PG_ADMIN_URL`, `LITELLM_TEST_REDIS_URL`), every live variable listed in `tests/test_suite/ENVIRONMENT.md`, and the artifact directories of the canary runs. The `cutover` profile fails on any open row of appendix A, any stale artifact, any live debt and any missing rehearsal or drill record. It writes `docs/release/rc/<date>/report.json` and exits non-zero on any failure.

## canary

Runs every night on the release candidate branch.

```
xtask release-gate --profile rc
```

This is the same command that `strict-release` consumes, run in full. It runs the whole suite once with `LITELLM_TEST_MODE=release`, so a missing credential fails the run and there is no state where the canary is green while a live case is absent. The `rc` profile reports open rows and does not fail on them, but every structural problem still fails. The artifact directory `dist/release/<run-id>/` holds `list.txt`, `run.txt`, `skipped.tsv` and `report.json`, and is kept for at least 7 days. The schedule and the credentials and budget for the live cases come from the user (U1 and U5).

Freshness of evidence at cut-over is 72 hours for ordinary live cases and 7 days for the asynchronous families with a 24 hour window (batch, fine-tune, video). A family that needs 24 hours can only run weekly, so how the 7 day tier is scheduled is an open decision for the design owner (plan decision D12). It is written back into design section 11 when decided.

## record

Not a gate. It produces replay samples.

```
LITELLM_TEST_MODE=record cargo test --profile release-fast --test test_suite
```

`record` is as strict as `release` about missing dependencies. The difference is what the live cases do. In `release` mode the replay upstream serves the stored exchanges. In `record` mode the live cases call the real provider and the gateway keeps every outbound request and the raw upstream response. One batch is one provider on one dedicated credential in one closed window (adr_010 section 3). The output is imported with `xtask replay-import`, scanned with `xtask replay-scan`, and reviewed by someone other than the recorder before it counts.

## pre-commit

Cheap checks that run on the staged tree.

```
xtask zero-python --staged
xtask strict-scan
```

The first rejects any Python file, interpreter reference or Python packaging in the staged files. The second rejects `#[ignore]`, environment reads outside the allowlist and live cases that never reach a live call, so a skip cannot pass as success.
