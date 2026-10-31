# ADR 006: Full replacement of Python LiteLLM, with zero Python

Status: Accepted

## Context

Design §14 ADR-028; design §1, §2.4, and §13. Enforced by `xtask zero-python` (`xtask/`); the parity check `xtask parity` (design §11) is planned and not yet implemented. No domain module implements this decision.

LiteLLM was a Python code base of about 1.03 million lines plus a Rust core replacing routes one at a time through `catalog.py` rules. At the baseline only three paths ran in Rust and the rest were `PYTHON_ONLY`, with the inference path built around abstractions for a Python host. Continuing that way means two systems to run, two sets of semantics for billing and routing, and no end state

## Decision

The project replaces Python LiteLLM in one cut-over, not by gradual substitution. The new system reaches full capability parity first, with design appendix A as the only authoritative list, and each row marked accepted or not applicable with a reviewed reason (`xtask parity`, planned). Cut-over is one-way: the old system is taken offline and removed, and no path back to Python remains

Zero Python covers the gateway's own repository, build, test, tooling, deployment, and operations, and `xtask zero-python` checks it. The repository holds no `.py`, `pyproject.toml`, `requirements*.txt`, `poetry.lock`, `Pipfile`, `tox.ini`, `.python-version`, or `*.ipynb`. Builds and tests run in images with no Python interpreter, the SDK contract tests use the official Node SDK, code generation and scripts are Rust (`xtask`) or shell, and container images use a Python-free base. User workloads that run in the isolated sandbox runner (§8.23), such as a Python MCP server or user code in a code interpreter, are outside this rule, since the gateway process never executes them. Documentation gives no Python usage examples or `config.yaml` compatibility notes

Cut-over gates, all required: the parity matrix, the zero-Python gate, the strict release mode (all providers, SDK contract tests, fault injection, load), offline replay of recorded request and response pairs, and the organizations, models, and keys in place. Parity is frozen at upstream commit `a713ed6bab` (2026-10-31), with a quarterly triage of later upstream features. There is no historical data to migrate. Rollback happens inside the Rust system: version, feature switch, or configuration, and stopping before the no-return point is an abort of the rollout, not a return to Python

## Alternatives Considered

**Continue the strangler pattern route by route**. It keeps the Python host abstractions and two billing and routing semantics alive indefinitely

**Ship a partial-parity version and keep Python for the rest**. It fails the zero-Python gate and needs a router in front of two systems

**Keep Python for tooling and tests only**. A Python interpreter in the build image and a Python test path would undo the "no Python in the repository, build, or test" check

## Consequences

Benefits:

- One system, one set of billing and routing semantics, and a repository the scan can verify
- Parity has a checkable definition, since the matrix is a single list

Costs:

- The cut-over is large and late, with no incremental production feedback on the full system
- A parity miss found after the cut-over is fixed forward in Rust, since there is no Python to fall back to
- Upstream Python keeps moving, so the frozen baseline and the quarterly triage decide what counts
