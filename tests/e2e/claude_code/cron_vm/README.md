# Claude Code compatibility-matrix populator

The populator runs daily in a scheduled Devin session, the automation
"Refresh the Claude Code compatibility matrix on the docs". It replaced
the Render cron job `litellm-compat-matrix`, which stopped publishing on
2026-10-21. The automation's prompt holds the schedule, the credential
wiring, and the publish steps; this directory holds the script and
helpers it runs.

Each run starts `run_daily.sh` from `main` with `SKIP_PUBLISH=1`, so the
script stops after step 6 below and leaves the matrix at
`~/compatibility-matrix.json`. The session then diffs it against the
published matrix with `check_regressions.py`, opens the
`compat-matrix/<litellm-version>-<claude-code-version>-<UTC-date>` PR on
`BerriAI/litellm-docs`, and turns on squash auto-merge unless a cell
flipped green to red. A flip is rerun once before it is believed, then left
for a human with a Slack message. Steps 7 and 8 below are the script's
own publish path, used only when it runs with a `GITHUB_TOKEN` and
without `SKIP_PUBLISH=1`.

Credentials come from the session, not from this repo: Anthropic and
OpenAI keys from its secrets, Azure Foundry and Vertex from the QA
vault, and Bedrock from an AWS profile on the machine. The
GPT columns need `COMPAT_OPENAI_GPT_CELLS=1` and `COMPAT_MANTLE_CELLS=1`.

The daily run reserves the proxy's `/azure` fallback for Foundry. It
uses `AZURE_AI_API_BASE` and `AZURE_AI_API_KEY` for that route and keeps
`AZURE_API_BASE` and `AZURE_API_KEY` on the Azure OpenAI deployments in
the disposable config. When running pytest against your own proxy, set
`COMPAT_FOUNDRY_PASSTHROUGH=1` if its Azure fallback targets the Foundry
`/anthropic` endpoint. Shared stage proxies can keep the Azure OpenAI fallback.

Full runs require a result for every Claude cell before publishing. A
product failure is a result, as is an explicit `not_applicable`. Use
`SKIP_PUBLISH=1` with `PYTEST_K` for a partial diagnostic run.

## Layout

| File | Purpose |
| --- | --- |
| `run_daily.sh` | The actual cron job. Resolves versions, clones the worktree, installs the Claude Code CLI under test, boots the proxy, runs pytest, builds the JSON, opens (or updates) a docs PR, sweeps stale compat-matrix PRs. |
| `install_claude_code.sh` | Downloads one Claude Code release (`<version> <dest-dir>`) from the vendor's native release channel, verifies it against the sha256 in that release's `manifest.json`, and refuses a binary whose `--version` disagrees. Run by the populator and by the `compat-matrix-image` GitHub workflow. |
| `build_matrix.py` | Tiny Python CLI that wraps `claude_code.matrix_builder.build_from_paths`. Exists only because the bash script needs *some* way to render the per-cell aggregation, and the builder is already Python. |
| `check_regressions.py` | Tiny Python CLI that wraps `claude_code.matrix_builder.find_regressions`. Diffs the freshly built matrix against the currently-published one and exits `3` if any cell flipped green to red, which gates auto-merge. |

## What `run_daily.sh` does

1. **Resolves the latest LiteLLM final release tag** (newest bare
   `vX.Y.Z`, skipping `-rc.N`/`-dev.N` pre-releases) by paging the
   GitHub Releases API (`curl | jq`).
2. **Clones the worktree** at `~/litellm-cron-worktree/` (a
   `--filter=blob:none` clone, so only the checked-out tag's blobs are
   fetched), `git checkout --force <tag>`, then `uv sync --frozen
   --no-install-project` against a uv-managed CPython 3.12 followed by
   `uv pip install --no-build litellm==<version>`, so the proxy under
   test is the published PyPI wheel (what users install) rather than a
   source build: the tag builds a Rust extension through maturin, and
   the run has no C or Rust toolchain. Then **shims the test suite**:
   `tests/e2e/` in the worktree is replaced by the `main` checkout's copy of this
   whole tree, so the cron always runs *today's* tests against the
   latest stable proxy, and pytest runs with `--confcutdir` pointed at
   `claude_code/` so the tree's EKS-harness `conftest.py` (whose imports
   the stable venv doesn't install) is never loaded. The tag's own
   `tests/e2e/` is deliberately not used.
3. **Resolves and installs the Claude Code CLI under test**:
   `tests/e2e/cli_harness/npm_version_resolver.py` (run on the venv, the host may have no
   Python of its own) picks the newest `@anthropic-ai/claude-code` npm
   release published at least 3 days ago, the same buffer the PR gate
   uses, unless `CLAUDE_CODE_VERSION` pins one, and
   `install_claude_code.sh` downloads that release's `linux-x64` binary
   into the run's scratch dir, verified against the release manifest.
4. **Boots the proxy** as a `setsid` background process on port `4100`
   bound to loopback, then polls `/health/liveliness` until it's up.
5. **Runs pytest** on `tests/e2e/claude_code/` with that CLI first on
   `PATH`, `LITELLM_PROXY_URL` pointed at the proxy, and
   `COMPAT_RESULTS_PATH` set so the conftest hook writes the per-test
   results artifact. Test failures become `fail` cells in the JSON, not
   script errors.
6. **Builds `compatibility-matrix.json`** by handing the artifact +
   manifest to `build_matrix.py`.
7. **Opens or updates a docs PR**: `gh repo clone` of `litellm-docs`
   into a tempdir, deterministic head branch
   (`compat-matrix/<litellm-version>-<claude-code-version>-<UTC-date>`),
   `--force` push **directly to `BerriAI/litellm-docs`** (the
   `mateo-berri` token has write access, so this is a same-repo branch,
   not a fork), `gh pr create`. A re-run on the same day fast-forwards
   the existing branch and `gh pr create` no-ops ("a pull request for
   branch ... already exists" is treated as success). If the JSON is
   byte-identical to what `main` already publishes, the push is skipped
   entirely. These PRs are not gated on a second human review.

   **Auto-merge is gated on a regression check**: before enabling
   auto-merge, `check_regressions.py` diffs the new matrix against the
   one currently on `main`. Auto-merge (`gh pr merge --auto --squash`)
   is only enabled when **no cell flipped green to red** — i.e. every
   transition is red to green, green to green, or red to red. A pre-existing red
   cell (e.g. a provider that's out of API credits) is `red to red` and
   does **not** block; only a `pass` to `fail` flip does. When a regression
   is detected the PR is still opened/updated (with a warning banner
   naming the offending cells) but auto-merge is left **off** — and any
   auto-merge a prior same-day run enabled is explicitly disabled — so a
   human reviews before it lands on the public table. The check fails
   *closed*: if it errors, auto-merge is withheld.
8. **Sweeps stale compat-matrix PRs**: once today's PR exists, every
   other open `compat-matrix/*` PR that the publishing account opened
   from a branch on the docs repo itself is closed (and its bot-owned
   branch deleted), so at most one compat-matrix PR is ever open — the
   newest. A contributor's PR under that prefix is never touched.

## Running it by hand

```bash
# No docs PR: the matrix is printed and saved to ~/compatibility-matrix.json.
# PYTEST_K narrows the run to one cell, CLAUDE_CODE_VERSION pins the CLI.
SKIP_PUBLISH=1 PYTEST_K='basic_messaging_streaming and anthropic' \
  LITELLM_REPO="$PWD" tests/e2e/claude_code/cron_vm/run_daily.sh
```

The provider env vars `test_config.yaml` reads must be exported first,
and `DATABASE_URL` must be unset or the proxy tries to start with a
database.

## Gotchas

- **The venv is pinned to Python 3.12 (`CRON_PYTHON_VERSION`).** The
  e2e suite uses PEP 695 `type` aliases, which an older system
  Python can't parse; `run_daily.sh` has uv fetch a managed CPython
  into `~/litellm-cron-worktree/.uv-python/` and syncs the venv against
  it.
- **The proxy port is `4100`, not `4000`.** Kept from the VM days so a
  developer running the script locally next to their own `:4000` proxy
  doesn't collide. Override with `PROXY_PORT=...`.
- **`uv sync --frozen` requires the resolved tag to be tagged on
  GitHub, and the wheel install requires it on PyPI.** If the latest
  stable release was made but not pushed as a git tag, the `git
  checkout` step fails; push the tag, then rerun. PyPI has had every
  stable version days before its GitHub release so far (1.102.0 was
  uploaded 2026-09-20, released on GitHub 2026-09-22), so the
  `--no-build` install failing means the wheel is genuinely missing,
  not late.
- **The Claude Code CLI is chosen per run, not pinned.** Each run
  tests the newest `@anthropic-ai/claude-code` npm release published
  at least 3 days ago, downloaded from
  `https://downloads.claude.ai/claude-code-releases/<version>/linux-x64/claude`
  and verified against the sha256 in that release's `manifest.json`.
  A CLI release that breaks a cell shows up as a green to red flip, which
  withholds auto-merge on that day's docs PR for review. To rerun the
  matrix on one specific CLI, set `CLAUDE_CODE_VERSION` on the run.
