# Drill records

One TOML file per drill session, named `<yyyy-mm-dd>.toml` after its `date`, committed next to the evidence it names. The runbook is `docs/release/dr-drills.md`.

Top-level fields: `source_tip` (the last commit that changed a source path, decision D10), `environment` (the disposable environment the drills ran in) and `date` (a quoted `"yyyy-mm-dd"` string). Each drill is one `[[drills]]` table with `case` (the full test id, `e2e::drills::...`) and `artifact` (a committed file of the repository, relative path, no `..`: the timeline, the `ledger-check` output or the result file of the run). Unknown keys are refused.

`xtask release-gate` reads every record. A record whose `source_tip` is no longer valid for `HEAD` covers nothing (it is counted as stale). The cases listed in `docs/parity/required_drills.toml` must each be covered by a valid record. Missing coverage blocks the cut-over profile and is only reported in the rc profile. A malformed record, or one whose artifact is missing, fails in both profiles.

This directory holds no record yet. The first one is written when the drills run in a disposable environment.
