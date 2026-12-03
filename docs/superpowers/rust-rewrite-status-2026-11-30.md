# LiteLLM Rust rewrite: remaining work (2026-11-30)

The counts below are estimates. The item names are real.

## 1. Merge state

main is at `cfdec1043d` (merges plus the fix commit `fix: reconcile merged tracks`). `cargo check --profile release-fast --workspace --all-targets` is clean. The test suite has not been run on main. These are merged into main (each branch is 0 commits ahead of main):

| Branch | Note |
|---|---|
| `feature/rust-rewrite` (A) | fast-forward, includes Runner `e4a72f6db0`, A2, P7 |
| `feature/rust-rewrite-trackb` (B) | merge `e4ba017a7b` |
| `feature/rust-rewrite-trackc` (C) | merge `c31cf1c500` |
| `rust-rewrite-trackd` (D) | merge `a87280cdad` |
| `p12-xtask` (P12) | merge `38a11cf3b7` |

Not merged: the Runner follow-up (7 uncommitted files in `.worktrees/rust-rewrite-runner`).

The Python source tree was removed by line A (zero-python). The reference lives in history at `a713ed6bab`: read it with `git show a713ed6bab:<path>`.

## 2. In progress (about 4 items)

| # | Item | State |
|---|---|---|
| 1 | Runner follow-up commit | all 10 mutants killed, agent is making the commit |
| 2 | Merge the Runner branch into main | waits on item 1 |
| 3 | Run the test suite on main (`sandbox_runner::` and wider) | not started |
| 4 | Cloudflare chat against the merged `cloudflare.toml` | live test owed (paths moved under `/ai/v1`) |

The 6 merge compile errors are fixed in `cfdec1043d`.

## 3. Closeout after the merge (5 items)

1. Run the `sandbox_runner::` and other filtered tests on main.
2. One final plain `--release` confirmation.
3. Revert the sqlx-prepare profile in `xtask/src/db.rs` to release-fast.
4. Spot-check P12's narrowed strict_scan rule.
5. Update the memory notes `rust-rewrite-resume-2026-11-29.md` and the stale orchestration note.

## 4. Blocked by dependencies (about 25 items)

- Task 26, needs P7 Task 37.
- Task 28b, needs P7 Task 24b (ledger line 51).
- MCP assembly package, P7 Tasks 21, 22, 30, 31, 32, 40 (6 items). A is now in main, so it can start once main compiles.
- Built against the Python reference with fake servers, live cases recorded as debt (about 17 items):
  - docker, terraform, vsix, helm render, kubeconform
  - real CLI images, vendor credentials
  - B: G6c, MCP hooks wiring (E-T61-3)
  - C: llvm-cov, live acceptance
  - D: source mutants for `release_check.rs`
  - Keycloak groups
  - no real-runner end to end: D-P9T25-ORPHAN-TURN, D-P9T25-SCOPE
  - D-P9T21-CONSUMER, D-P9T22-TURNTIME

## 5. Held, not to be done (about 20 items)

- UD-39, UD-41, UD-33, UD-36, UD-43
- UD-44 Tasks 3, 4, 5
- Member/Viewer Read(Prompts) authz
- strands_decider
- A2A agent-card mapping
- P8 Task 70, two buffered-stream tests
- P10 console agent
- P12 Task 2a status tables, `n_min`, replay format (no reference, not fabricated)
- D4 vsix packaging (no `@vscode/vsce` install)

## 6. Blockers and resources

- Main compiles under release-fast (`cargo check`). The MCP assembly package can start. Tests on main have not run.
- Runner: N5 rerun plus the commit, one recompile cycle is about 15 to 35 minutes.
- Resources are not a blocker: free memory about 40%, disk about 93.6% (stop gate 96%).
- Merged main has not been verified under `--release`.
- No decisions needed from the user.
