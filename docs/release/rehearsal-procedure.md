# Staging rehearsal of stateful families

Source of truth for the method is adr_010 section 8. This page turns it into steps. It does not change a field, a threshold or a waiver rule. Replay covers the stateless families. Everything that holds state across exchanges is accepted by this rehearsal, as design section 13 gate 4 requires.

The record loader (`replay_gate::load_rehearsal`) and the completeness check (`replay_gate::check_rehearsal`, run by `xtask replay-gate --rehearsal <file> [--record-run <dir>]`) read the record format below.

## What is rehearsed

The stateful families are Responses continuation and background, WebSocket Responses, realtime and Live, MCP sessions, files, vector stores and their search, RAG, assistants and runs, containers, evals, skills, batches, fine-tuning, video and passthrough sessions.

For every pair of a stateful family and a provider that declares that family natively in appendix A.1, at least one complete lifecycle runs. A lifecycle is create, use, query, continue or poll, cancel, and delete or expire. It also includes the failure steps that the design section 11 table lists for that family. A family with no provider that declares it natively has no pair and is covered by its own row in appendix A.

## Preconditions

The staging environment runs the release candidate commit, the one named as the source tip in the record. Real provider credentials are in place for every provider in the rehearsed pairs. The run uses `LITELLM_TEST_MODE=record`, so every exchange is kept. The recorder, the reviewer and the approver of any waiver come from `docs/parity/approvers.toml`. While that file names one person (ruling 57, the user is the sole approver for every role), that person holds all three roles. With two or more names they are three different people (adr_050 decision 7).

Test spend goes through the gateway's own billing and budgets, with a budget set for the rehearsal organization.

## Steps

1. Create a rehearsal organization, team and keys in staging. Record their ids in the rehearsal record.
2. For one `(family, provider)` pair, run the lifecycle through the gateway with the live cases of the test suite in `record` mode. Keep the test ids that ran.
3. Run the failure steps of that family from the section 11 table against the same pair.
4. Check the comparison fields below against the captured exchanges.
5. Check the terminal states of the state machines in design sections 8.18.6 and 8.15 for every resource that was created.
6. Repeat steps 2 to 5 for every pair.
7. Write the rehearsal record (see `docs/release/rehearsals/README.md`) and commit it together with the captured exchanges under review.
8. The reviewer signs the record by approving the commit. A single call exchange captured here may join the replay set only after the normal review of adr_010 section 3.

## Comparison fields

Live output is not deterministic, so content values are not compared. The rehearsal compares these fields, with the same pass and fail rules as the replay gate.

F1 to F4 as in adr_010 section 4, which are the routing attempts and headers, the outbound match, the status and the error type and code. F5 without the content values, which means the set of JSON paths and the lengths, but not text or arguments. F6 against the usage the provider reported in the same captured exchange. F7 as the exact sum of the cost lines over that usage. F8 against the settlement basis that design section 8.18.3 assigns to the family. F9 items a, c, d, e and f for streams. F10 is not part of the rehearsal comparison. The terminal states of the state machines are checked as well.

Any deviation is fixed, or waived through one of the two anchors in adr_010 section 7. There is no third anchor.

## Failure and rerun

A failed pair is fixed and the whole pair is rerun on a new source tip. Rerunning only the failed step is not enough, because the lifecycle is the unit. The record always names the source tip it was made on, and an artifact is valid only while the diff from that tip to `HEAD` touches nothing except `docs/parity/`, `docs/bench/results/`, `docs/release/` and `tests/test_suite/fixtures/replay/` (plan decision D10).
