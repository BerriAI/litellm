# Go-live checklist

Draft. The parity freeze is 2026-12-31 and the cut-over day is 2027-01-29 (ruling 58, calendar in `docs/release/replay-schedule.md`). The maintenance window and the notification channel are not given yet. Each item is one check with the evidence that proves it. Items that `xtask release-gate --profile cutover` computes are named by their field in `docs/release/cutover-runbook.md`, and they are ticked only from that command's output, never by hand.

## Gates

1. Appendix A is fully accepted or waived. Evidence is `no_open_rows` true.
2. The zero Python gate passes. Evidence is `python_free_path` true.
3. The strict release run passed, including every provider, the official SDK contract tests, the fault injection and the benchmarks with synchronous commit. Evidence is `gates_green` true.
4. Offline replay passed and every cell is within 90 days. Evidence is `replay_fresh` true.
5. The staging rehearsal of the stateful families and the disaster recovery drills are recorded on the release candidate tip. Evidence is `drills_recorded` true.
6. Benchmarks G1 to G9 are conforming and pass three times. Evidence is `bench_conforming` true.
7. Every artifact is valid for the source tip. Evidence is `artifacts_valid` true.
8. No live acceptance debt remains. This includes the Keycloak and Ollama cases. Evidence is `live_debts_cleared` true.
9. The versions follow the GA rule. Evidence is `version_ga` true. [用户裁定 2026-12-06：ruling 90] The bump to 1.0.0 is committed before the release candidate tip is frozen, so the benchmark, drill and rehearsal records are made on the 1.0.0 tip.

## Environment and people

10. Organizations, teams, models, credentials and license files exist in the new system and the internal gray period is done. Evidence is the audit rows of the setup steps.
11. The approver list is filled in `docs/parity/approvers.toml`. A strict run fails while it is empty. Since 2026-12-05 it names the user alone (ruling 57). Evidence is a non-empty file reviewed by the project owner.
12. The recorder, the reviewer and the approver of each batch and each waiver are listed people. With one listed approver that person may hold every role (ruling 57, adr_050 decision 7). With two or more listed approvers the three roles are three different people. Evidence is the batch manifests and `waivers.toml`.
13. The maintenance window and the notification channel are agreed with the user. Evidence is the posted announcement.
14. The on-call roster for the 14 day on-call period is named and has read `docs/release/oncall-handbook.md`.

## Window

15. Every instance answers `GET /health/ready` with 200 and every check ready.
16. The trial Python LiteLLM instances are stopped in the window.
17. Clients are switched to the new entry point. This is the point of no return.
18. The first 30 minutes show no baseline alert and no uncertain operation older than the on-call threshold.

## After

19. On-call mode ran for 14 days with the on-call thresholds, and the end of the period is recorded.
20. The break-glass credential was rotated and no `master_key` audit row exists after the rotation.
21. The cleanup attestation is complete for every environment. Evidence is `xtask post-cutover-check` exiting 0, run after T-0; the launch is not closed before it passes. [用户裁定 2026-12-06：ruling 90] It is not a release-gate field.
