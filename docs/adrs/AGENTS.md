# Architecture decision records for the Rust gateway

This folder records decisions about the Rust gateway: one short `adr_NNN_short_title.md` per decision that is hard to reverse or that a new contributor would reasonably question, with Context, Decision, Alternatives Considered, and Consequences, superseded by a new ADR instead of edited once accepted. The design document (`docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`, §14) lists its ADRs under its own numbers; the number in this folder is the one that continues the existing sequence, and each ADR states its design number in Context

Read the ADRs here before you build a new way to move data between the endpoints, the provider transformations, and cost tracking or logging. A PR that makes a decision of that kind adds its ADR in the same PR
