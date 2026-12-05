# Replay recording schedule

This page holds the scheduling formula, the check command and, below, the dated table. The parity freeze date and the target cut-over date were given by user ruling 58 (2026-12-05: `D_freeze` 2026-12-31, `D_cut` 2027-01-29), and the two duration estimates by user ruling 66 (2026-12-05: `T_review` 5 days, `T_live` 7 days); this settles plan decision OD-7 and user question U7. The formulas below are evaluated once in the section "Dated schedule". The section "Calendar (ruling 58, evaluated 2026-12-05)" holds a second evaluation with the same two dates, written by the ops-evidence lane. All times are UTC.

**[合并待裁定 2026-12-05]** The two evaluations differ and neither is chosen here. "Dated schedule" takes `D_cut` as the cut-over window 2027-01-29T00:00Z and `t0` from `D_freeze` = 2026-12-31, so `t0` >= 2026-12-31T00:00Z, `t1` <= 2027-01-21T00:00Z and `T_record` <= 21 days. "Calendar" takes `D_cut` as the cut-over gate run 2027-01-28T00:00Z and the freeze as taking effect at 2027-01-01T00:00Z, so `t0` >= 2027-01-01T00:00Z and `t1` <= 2027-01-25T00:00Z - `T_review` (2027-01-20T00:00Z with ruling 66), and it still says `T_review` and `T_live` are not recorded, which ruling 66 has since settled. The coordinator or the user picks one reading and the other section is then rewritten to match.

## Inputs

The parity freeze date `D_freeze` is the day after which new upstream capabilities no longer enter the gate (design section 13). The target cut-over date is `D_cut`. Both come from the user.

The fixed numbers come from adr_010 and are not changed here. Every cell must have been recorded within 90 days before the cut-over run. The provider export of a batch is read no earlier than 72 hours after the end of the batch window. Each batch keeps a quiet period of 10 minutes on both sides of its window.

Two durations are estimates that the team supplies and records. `T_review` is the time to import, scan and review the batches of the last recording round. `T_live` is the time the user needs to provide the Keycloak and Ollama environments and to run their live backfill (plan task 40b, the user decided these cases must be verified before cut-over).

## Formulas

For a batch with window `[t0, t1]` on one dedicated credential, the window must satisfy these conditions.

The earliest allowed start is `t0 >= max(D_freeze, D_cut - 90 days)`. A recording older than that is stale at cut-over, and a recording before the freeze date is made against a moving target.

The latest allowed end is `t1 <= D_cut - 72 hours - T_review`. The export cannot be read earlier than `t1 + 72 hours`, and the import and review that follow must finish before the cut-over run.

The batch occupies `[t0 - 10 minutes, t1 + 10 minutes]` on its credential, and no other traffic may use that credential in that time. Two batches on the same credential must not overlap once these margins are added. Batches on different credentials may run at the same time.

The recording period is feasible only if `D_freeze + T_record + 72 hours + T_review <= D_cut`, where `T_record` is the length of the longest chain of batches that share a credential. If the cut-over date is more than 90 days after the freeze date, the earliest start moves to `D_cut - 90 days`, and recording before that day is wasted work.

The Keycloak and Ollama backfill must start no later than `D_cut - T_live`, and it must finish before the strict release run starts.

The nightly canary keeps live cases fresh for 72 hours, and the asynchronous families for 7 days (plan decision D12). The last canary run that counts for the cut-over must start no earlier than 72 hours before the strict release run, or 7 days for the asynchronous families.

## Dated schedule

**[用户裁定 2026-12-05：T_review 5 天，T_live 7 天]**, with user ruling 58 (`D_freeze` 2026-12-31, `D_cut` 2027-01-29). All times are UTC. Each date means 00:00 UTC of that day, so `D_cut` is 2027-01-29T00:00Z.

| Rule | Formula | Evaluated |
|---|---|---|
| Earliest batch start | `t0 >= max(D_freeze, D_cut - 90 days)` | `D_cut - 90 days` = 2026-10-31, so `t0 >= max(2026-12-31, 2026-10-31)` = **2026-12-31T00:00Z** |
| Latest batch end | `t1 <= D_cut - 72 hours - T_review` | 2027-01-29 - 3 days - 5 days = **2027-01-21T00:00Z** |
| Feasibility | `D_freeze + T_record + 72 hours + T_review <= D_cut` | `D_cut - D_freeze` = 29 days, so `T_record <= 29 - 3 - 5` = **21 days** for the longest chain of batches on one credential |
| Keycloak and Ollama backfill (task 40b) | start no later than `D_cut - T_live`, finish before the strict release run starts | 2027-01-29 - 7 days = start no later than **2027-01-22T00:00Z** |
| Last counting canary run | start no earlier than 72 hours before the strict release run (7 days for the asynchronous families, plan decision D12) | relative to the strict run start `S`: canary start `>= S - 72 hours`, or `>= S - 7 days` for the asynchronous families; `S` itself is not fixed by the rulings and must leave the run finished before `D_cut` |

The 10 minute quiet margins sit inside these bounds: a batch with `t1` at the latest end occupies its credential until 2027-01-21T00:10Z, and its provider export is read no earlier than 2027-01-24T00:00Z.

## Checks

The replay gate evaluates the freshness rules against a date.

```
xtask replay-gate --as-of <date>
```

The command is specified by P12 Task 26 and is not in the tree yet. With `--as-of` set to the planned cut-over date it must report every cell whose newest batch would be older than 90 days on that day, and every batch whose provider export is missing or was read before the 72 hour wait. Until then the same facts are read from the `manifest.toml` of each batch under `tests/test_suite/fixtures/replay/`.

## Execution

The batch procedure is the one in `tests/test_suite/fixtures/replay/README.md`, which P3 Task 33 creates and this plan does not repeat. In short, a batch runs with `LITELLM_TEST_MODE=record`, is imported with `xtask replay-import`, passes `xtask replay-scan`, and gets its reconciliation record in `manifest.toml`. Accounts with a discount or a non-USD currency are reconciled as adr_010 section 5 says, by recording the price page and the date it was checked.

A provider whose credentials or usage export are not available keeps its cell missing in the replay gate, and that blocks the cut-over. Nothing is skipped silently.

## Calendar (ruling 58, evaluated 2026-12-05)

Inputs: `D_freeze` = 2026-12-31, the last day on which upstream capabilities may enter the gate, so the freeze takes effect at 2027-01-01T00:00Z. The cut-over window is 2027-01-29. The formulas above measure from the cut-over run (`xtask release-gate --profile cutover`), which is planned for **2027-01-28T00:00Z**, one day before the window, so that a failed gate postpones the window instead of shortening it. Below, `D_cut` means that run. If the run moves, every bound that depends on `D_cut` moves with it.

Derived recording window:
- Earliest batch start `t0` = max(`D_freeze`, `D_cut` - 90 days) = max(2027-01-01T00:00Z, 2026-10-30) = **2027-01-01T00:00Z**. The 90-day rule does not bind: the oldest possible batch is 27 days old at the cut-over run.
- Latest batch end `t1` = `D_cut` - 72 hours - `T_review` = **2027-01-25T00:00Z - `T_review`**.
- Feasibility: `T_record + T_review <= 24 days` (2027-01-01 to 2027-01-25), where `T_record` is the longest chain of batches on one credential.
- `T_review` and `T_live` are team estimates that are not recorded yet, and they are not guessed here. A planner who needs a concrete last batch date writes the estimate and its owner into this section first.
- Each batch keeps 10 minutes of quiet time on both sides. The provider export of a batch is read no earlier than `t1` + 72 hours.

Dated schedule (latest dates unless the row says "not before"):

| Date (UTC) | Step | Rule |
|---|---|---|
| 2026-12-31 | Parity freeze. The last triage of upstream capabilities is written into appendix A. Nothing new enters the gate after this day | design 13, ruling 58 |
| not before 2027-01-01 | First replay batch window opens | adr_010 section 3, `t0 >= D_freeze` |
| 2027-01-25 - `T_review` | Last replay batch window closes | `t1 <= D_cut - 72 h - T_review` |
| `t1` + 72 h | Provider usage export of the last batch read (O2) | adr_010 section 5 |
| 2027-01-28 | Import, scan and review of every batch done (`replay-import`, `replay-scan`, manifest reconciliation) | before the cut-over run |
| before the bench, drills and rehearsal | Release candidate source tip fixed: the last commit that changes a source path. A later source change makes every bench verdict, drill record and rehearsal record stale | adr_050 decision 4 |
| 2027-01-27 | Benchmark verdict (G1 to G9, three runs each), the three drills of `docs/parity/required_drills.toml` and the staging rehearsal, recorded on the release candidate tip and committed | `docs/release/drills/README.md`, `docs/release/rehearsal-procedure.md` |
| 2027-01-25 | Every live debt environment of `docs/parity/live_debts.toml` (groups G1 to G26) in place, so the nightly rc runs from this day on run those cases on the release candidate tip | live-debt stage: each debt passes in a run on a valid source tip |
| 2027-01-28 - `T_live` | Keycloak and Ollama live backfill starts at the latest, and it ends before the cut-over run | plan Task 40b |
| not before 2027-01-21 | Nightly rc runs that count for the 7-day asynchronous families | plan D12 |
| not before 2027-01-25 | Nightly rc runs that count for the 72-hour families | plan D12 |
| 2027-01-28 | `xtask release-gate --profile cutover --rc-report <file> --runs <dir>...` exits 0; report under `docs/release/rc/<date>/` | adr_050 decisions 5 and 6 |
| 2027-01-29 | Cut-over window (`docs/release/cutover-runbook.md`, T-0) | ruling 58 |

The replay part is checked with `xtask replay-gate --as-of 2027-01-28T00:00:00Z`: it reports every cell whose newest batch would be older than 90 days on that day, and every batch whose export is missing or was read before the 72 hour wait.
