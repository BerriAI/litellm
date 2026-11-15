# Rehearsal records

One TOML file per rehearsal run, named `<yyyy-mm-dd>.toml`, committed next to the captured exchanges it refers to. The procedure is in `docs/release/rehearsal-procedure.md`.

A record has these top-level fields. `source_tip` is the last commit that changed a source path. `environment` names the staging environment. `date` is the day the rehearsal ran. Each rehearsed pair is one `[[families]]` table with `family`, `provider`, `lifecycle_steps` (the steps that actually ran, for example `create`, `use`, `query`, `poll`, `cancel`, `delete`, plus the failure steps) and `test_ids` (the test ids of the live cases that produced it).

A record is accepted only when every pair that appendix A.1 requires is present, every required lifecycle step is listed for it, and every test id was green in the `record` mode run of the same source tip. A record that misses any of these is incomplete and blocks the cut-over.

This directory holds no record yet. The first one is written when the rehearsal runs.
