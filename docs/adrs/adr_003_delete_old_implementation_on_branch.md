# ADR 003: The rewrite branch deletes the old implementation

Status: Accepted

## Context

Design §14 ADR-009; design §5.1. Applied in Phase 0 on `feature/rust-rewrite`; the repository check is `xtask zero-python` (`xtask/`).

The rewrite replaces about 1.03 million lines of Python and a 73-crate Rust core with a new workspace whose layering and abstractions differ from both. Keeping the old code beside the new in the branch leaves two implementations of every feature, which invites porting code across by copy instead of by the design, and leaves Python files in a repository that must end with none (§2.4)

## Decision

Phase 0 deletes everything in the branch except `LICENSE`, `docs/superpowers/`, and `docs/adrs/`: `litellm/`, `litellm-rust/`, `ui/`, `enterprise/`, `tests/`, `gateway/`, the rest of `docs/`, and the helm, terraform, and Docker files. Reference code is read from the `main` checkout, not kept in the branch

Two data files survive in new homes. `model_prices_and_context_window.json` moves to `crates/infra-catalog/data/` as the embedded snapshot source. `provider_endpoints_support.json` is not kept, since the capability declarations of the adapters and design appendix A.1 replace it. The `.githooks` hook that syncs the price file is rewritten as shell or a Rust `xtask`, never Python

`enterprise/` stays unported and is not a reference for rewriting: its license forbids copying, porting, or line-by-line comparison (§2.4), so the abilities marked `[ENT]` are designed from public documentation and black-box behavior

## Alternatives Considered

**Keep the old code in the branch until cut-over**. Two live copies of each feature drift, and the branch never passes the zero-Python scan

**Move the old code to an `archive/` directory**. It keeps the Python files and the license problem in the tree and still tempts copy-porting

**A separate repository for the rewrite**. It loses the shared history and the design and ADR documents that already live here

## Consequences

Benefits:

- The branch contains one implementation, and the zero-Python scan can pass from the first Phase 0 commit
- The design, not the old code, is the source of truth for structure

Costs:

- Reading the old behavior needs a second checkout of `main`
- Anything the deletion drops that the design does not replace is lost from the branch and has to be recovered from `main` deliberately
