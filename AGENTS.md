Do not write comments unless they are any of:
- absolutely necessary to explain some very complex business logic (in which case, keep it concise and clear)
- used as an input for tools to read and act on. For example:
  - a lint or type checker suppression like `# mutable-ok` or `# pyright: ignore[reportArgumentType]  # <reason>` when introducing a truly unavoidable violation
- a TODO or FIXME
  - Not great to have those, but if it's unavoidable, make sure to include a strong, concise reason for why it's there or, better yet, link to a GitHub issue for the follow-up work

Explanation: The point of this rule is to keep out AI slop comments. AI writes way too many and way too verbose comments. Code comments are, in a way, a violation of DRY code. You must update logic in two locations to change the code, and "hard to change" is literally the definition of tech debt. We should instead aim to write code that is intuitive and clear, even at a glance, to the reader, being both easy to maintain and high performance

Don't assume that the existing code is correct or the right way of doing things / good coding patterns. In fact, there are a lot of bad coding practices, overly complex code, code smells, etc. If something doesn't look right, speak up. Feel free to break existing patterns or question weird existing code to make new code high quality, as in:

- correct
- secure
- performant
- readable
- easy to maintain/change
- modern

In descending order of importance

Fix the root cause, never the symptom. Before writing a fix, trace the failure back to the first place the data or behavior goes wrong and fix it there, so every caller that shares that code is fixed too. Don't patch around it downstream: no special case for the one reported model, provider or endpoint, no `try`/`except` or fallback that hides the error, no retry or sleep that masks a race, no reshaping the output after the fact, and no loosening a test or check so it passes. If the same bug could come from sibling code paths, check them and fix them in the same PR. A workaround is acceptable only when the root cause is out of our reach (a provider bug, an upstream library) or too large for one PR. Then keep it as narrow as possible and say in the PR's Caveats section what the real cause is, with a link to the upstream report or follow-up issue. This is not a license for drive-by refactors: fix the cause with the smallest change that removes it

When adding new features, add meaningful tests. Don't add tests that don't check anything substantial and is there just to make the code coverage pass. Yes, code coverage is important, but I'd rather have no signal whether the code is working than tests that don't fail when code is broken. The goal is to have tests that would fail before the feature was added/if the code was mutated in a way that breaks the feature and succeed only when the feature is fully working. I should run mutation testing and see > 90% kill rate

Same thing for bug fixes. The tests should make it so that this specific bug can never happen again without failing tests (i.e., regression)

Never test structure or implementation details of code, only function of it. A test should catch a change that breaks behavior by accident. If the only way it can fail is someone deliberately undoing the change, don't write it

A test must only fail when litellm code changes. Never pin facts we don't own (a vendor's price, a third party's field, an upstream default, today's date) as literals or as "X must be absent". Assert the invariant our code guarantees instead, e.g. two rows agree, a value is within range, a field is derived from another. If an outside fact is truly load-bearing, cite its source and date next to the assertion so a reader can tell stale from broken

Write every test in English, in any language or framework. That covers `describe` and `it` titles, test function names, docstrings, assertion and error messages, and comments, even when the code under test handles another language. Other languages belong only in test data, like the translated strings a locale test asserts or the non-ASCII input a tokenizer test sends

`tests/unit/` mirrors `litellm/` in a parallel path (see `tests/unit/AGENTS.md`). Name tests `test_<filename>.py`, but always match the existing test file in the directory you touch — many provider dirs use longer descriptive names (e.g. `test_anthropic_chat_transformation.py`) to avoid ambiguity across sibling folders. For bug fixes, extend the existing mapped test file rather than creating a new one. Only create a new test file for a new feature (provider, endpoint, or transformation module) that has no mapped test yet, following that directory's naming convention (or `test_<filename>.py` if you're the first test there). One focused regression test beats many shallow ones

End-to-end tests belong in `tests/e2e/`. A rule about one directory's files, like its harness or which CI runs it, goes in that directory's `AGENTS.md`, never only in a README or here. Read a directory's `AGENTS.md` before editing files in it

When creating PRs, target the repository's current default branch for both internal and external / OSS contributions. Check it with `python3 litellm/scripts/default_branch.py --branch` instead of assuming a branch name or relying on cached `origin/HEAD`

When writing a PR body, treat the comments and imperative instructions inside .github/PULL_REQUEST_TEMPLATE/general.md as rules to follow, not just layout. Agent harnesses may strip HTML comments from copies of that file injected into context, so read .github/PULL_REQUEST_TEMPLATE/general.md from disk before writing a PR body to make sure you see every comment rule. A section you have nothing to put in (Relevant issues, Affected release, Linear ticket, Caveats, QA runbook, and so on) is removed entirely, heading included, never left as an empty title

Same applies for filing bug reports and feature requests, with .github/ISSUE_TEMPLATE/bug_report.yml and .github/ISSUE_TEMPLATE/feature_request.yml, respectively

If you're resolving a linear ticket, in the "## Linear ticket" section of the PR, say "Resolves LIT-1234", replacing "LIT-1234" with the actual ticket id that you're resolving. If you don't have the ticket id, don't make one up or search for it. Just drop the section

Run QA proxies with `python litellm/proxy/proxy_cli.py --config litellm/proxy/dev_config.yaml --num_workers 2 --detailed_debug --reload --use_v2_migration_resolver 2>&1 | tee litellm.log`, and swap its `--config` for a copy of `litellm/proxy/dev_config.yaml` that points both `router_settings` (`redis_host`, `redis_port`) and `general_settings.coordination_redis` (`host`, `port`) at one dedicated Redis instance, with credentials when required, so the workers share router state and spend, budget, and rate-limit counters. Check that two worker PIDs are serving, and use the same worker count and Redis setup for the before and after proof. When the PR is about `--run_gunicorn`, `--run_hypercorn`, or `--run_granian`, which `--reload` does not support, drop `--reload`. When it is about behavior without Redis, drop Redis. When the proxy prints `"workers" flag is ignored when reloading is enabled`, that checkout or its uvicorn reloads only one worker, so drop the two-worker check for it. Say in the proof which part you dropped and why

Simple PRs may skip before/after e2e when the full diff is mechanical and focused checks completely prove it, such as #49030 restoring an existing helper name. Trace affected callers and run relevant tests/static checks at the tip. For a bug fix, establish that the regression catches the original defect. Size alone never qualifies. New behavior, API/provider semantics, auth, billing, persistence, concurrency or uncertain integration risk need live e2e. In Screenshots / Proof of Fix, record `E2E exception at <tip SHA>`, scope, rationale, commands and results. Tests count as proof only for this exception. Reassess changed diffs, retain CI/bot gates, and honor explicit e2e requests (2026-10-28, unnecessary live QA for #49030)

For all other PRs proof must be the end user's actual flow before and after (with the relevant commands and output from the point of entry). For proxy flows you'll need to use a live proxy. Make actual provider calls where applicable. The body alone must let a reviewer rerun it, with the env var names and client code exactly as it was run, the proxy command and config for proxy flows and long blocks collapsed in `<details>`. Pytest alone is not sufficient. For UI or interactive coding tool flows you need to drive that surface and have before/after screenshots embedded with the URLs, clicks, and input fields that a reviewer can reproduce

LLM translation PRs (i.e. those which change how requests/responses/streaming events/tool calls/errors get translated between a LiteLLM endpoint or SDK function and the provider on the other side) will always require live proof. Before you change any code you must trace the affected endpoints, SDK entry points, and provider routes. You must verify access to each of the affected providers and models with a real request and capture the baseline at the merge base. Use a live proxy for the affected endpoints and call the affected LiteLLM SDK entry point for SDK-only paths (including where a QA workflow assumes a proxy). For a bug fix you will need to reproduce the reported failure on that baseline. Raise any missing credentials or deployments as soon as you hit them

Run the after leg through the same entry points at the latest product commit (i.e. the latest commit that changes a file outside of `tests/`, `docs/`, and `.github/` that is not Markdown). Put both the commit hashes, the commands, and the observed outputs in Screenshots / Proof of Fix. Cover all happy paths, failure paths, and edge cases on all affected endpoints, SDK-only paths, and provider routes (including streaming and tool calls where relevant). Shared translation code requires proof from each affected provider even if LiteLLM is sending the same request body to each. Mocks, recorded responses, direct transformation calls, unit tests, and substitute models do not count as proof of the affected provider and model

A PR that drops, reorders, merges, or rebuilds content a provider returned (such as thinking blocks, tool calls, citations, or the text between them) before sending it back needs live proof on that provider's newest released model, on a multi-step conversation with client tools at high reasoning effort, since a rule tuned to how the current model writes its output breaks when the next model writes it differently. Older models passing is not proof. When a PR deletes or loosens a test assertion, the PR body says which one and why the behavior it guarded is no longer wanted (2026-12-23, #55327 kept only the newest thinking block, was proven on one-block turns, flipped the assertion that guarded two-block turns, and returned a 400 on Claude Opus 5.6 and Sonnet 5.6 tool turns)

Finish the proof before you open a ready-for-review PR, mark a draft ready, or ask a bot or maintainer to review. If a required case is blocked then use a draft and record the endpoint or SDK entry point, provider/model, exact blocker, and next step in Screenshots / Proof of Fix. Keep it in draft until that case has live proof

A translation or cost fix is validated on every request shape that makes it to the changed decision (not just the one that's reported). Prior to writing any code, for each request field that the changed branch reads you must list every value that sends it down a different path (including the provider's default if the caller has left the field out), every endpoint and adapter that reaches the branch, and a first turn versus a continued one. A freeform field such as a cache key requires one value per path, not every string. You must run each combination live through the affected entry point before and after as described above and compare what the user pays for and what they see (billed tokens, cached tokens, and output) against the same request sent directly to the provider in the shape that their docs recommend, warming any cache in the same way on both sides. The direct call is the sole yardstick for the outcome and you never use it as a reason to change the wire format the caller sent. You must measure a caching, billing, or other stateful fix on a real conversation of at least 3 turns, started and continued through the same endpoint with the reported prompt, once with the history resent and once with the provider's continuation id where it has one, reading the billed and cached tokens on every turn. An identical request sent twice or a continued turn that only checks the answer proves nothing about a conversation. The PR is marked as ready once every combination bills and behaves exactly as the direct call does (allowing for wording variation in the model output between calls) and any remaining gap is stated as a number in the body. A guard that restricts the fix to the reported shape leaves the other shapes broken. GPT-6.2 prompt caching took 6 PRs in this fashion. #52599 was proven on the identical `store: false` request sent twice and its only continued turn started the chain on `/v1/responses` with no system prompt, used a 45-token prompt, and checked the answer rather than the token counts. #52694 then turned the fix off for the default `store` and #52906 had to turn it back on

If you ever write any human-facing text (pull requests, issues, commit messages, discussion posts, github comments, release notes, docs, etc.), always follow these guidelines to sound less AI-y:
- don't use emojis
- always use the Oxford comma: "keys, teams, and budgets", never "keys, teams and budgets"
- don't use "—". Don't use ";" or ":" unless it would be nonsensical not to. Instead, reach for ",", ".", conjunction words, etc. in descending order of preference: vary among them, weighted toward the front of the list, and skip "," where it would cause a comma splice or the sentence is getting long. Overusing any one of them also feels AI-y. A word cap does not penalize you for adding more sentences
- don't use the pattern "It's not X, it's Y", "You're not X, you're Y", etc.
- unless explicitly asked, don't use bulleted or numbered lists unless it would be nonsensical not to. Instead, prefer prose
- don't use →. Instead, prefer not to use arrows, and if need be, use -> instead
- use plain, simple, everyday engineering language: the common phrase engineers actually say over rare compact phrasing, in grammatically complete sentences. When explicitly asked to use bullets or ordered lists and structure legitimately helps the reader, prefer nested bullets (any depth is fine) over dense lines in a flat structure

Don't hesitate to use values in .env to get needed API keys and other secrets, as long as you never add them to conversation history, commit them, or include them in GitHub issues / PRs

Never commit a literal that looks like a credential, even a fake or placeholder one, in code, tests, docs, PR titles, PR descriptions, or comments. That covers API keys, bearer and basic auth headers, JWTs, private key blocks, and connection strings that carry a password. Secret scanners match on format and cannot tell a placeholder from a real secret, so each one pages the on-call engineer like a real leak. When the value only has to be present, write an obvious non-secret such as `<API_KEY>` or read it from an environment variable. When a test needs secret-shaped input, as redaction and secret detection tests do, build it at runtime by joining parts or generating the key inside the test, so the full literal never sits in a file

Python max line length is 120, not 88

The five lint gates (`litellm/scripts/ruff_strict_gate.py`, `litellm/scripts/type_discipline_gate.py`, `litellm/scripts/test_quality_gate.py`, `litellm/scripts/openapi_docs_gate.py`, `litellm/scripts/type_check_gate.py`) compare each rule's codebase count on your branch against the count at its merge-base with the default branch, and a rule may not grow. There are no budget files to edit or ratchet: when a gate fails, fix the violations the branch introduced or remove at least as many of that rule elsewhere in the tree. The one exception is `reportAny` / `reportExplicitAny`, which share a fixed codebase-wide cap in `ANY_CAPS` in `litellm/scripts/type_check_gate.py` because Any spreads past the lines you touch. A branch may add Anys while the total stays under that cap. Only lower `ANY_CAPS`, and only in its own PR to the default branch, never raise it on a feature branch

Before every push that changes Python, run `make check-light` and fix what it reports. It runs ruff, the strict ruff rules, the type discipline and test quality checkers, basedpyright on the changed `litellm/` files, and `ruff format --check` on only the Python files your branch changed (committed, staged, unstaged, and untracked), compares each rule's count in those files against the merge base, and prints the file and line of anything your change added. It usually takes under a minute where `make check` takes several, apart from the first run, which builds `.venv-typecheck`. It runs only those checks. It can miss an error your change causes in a file you didn't touch, and it skips everything else CI's lint runs, such as the dashboard, OpenAPI, import, MCP operation boundary, and raw HTTP client checks and the `tests/e2e` basedpyright run, so CI's whole-tree gates stay the final word. `make lint-light` runs the same thing. Coding agents run only `make check-light` or `make lint-light` locally and leave `make check` and `make lint` to CI and to a human who asks for them, since each one loads most of a machine's cores for minutes. `make check` reproduces CI's lint locally for that human. It does not run CI's `uv lock --check` or its two `tests/code_coverage_tests/check_migrations_*.py` scripts, so run those directly when you change `pyproject.toml` or a migration. On a branch that targets something other than the default branch, pass the target, e.g. `make check-light BASE_REF=origin/<target branch>` locally

`make check` (f.k.a. `make pre-commit`, which still works identically as an alias) saves its complete output to a log file in .git (overwriting previous logs) and prints that path as its first and last output lines. To inspect a run, read or grep that log instead of re-running the multi-minute checks just to see a different slice

`make check`, `make lint`, `litellm/scripts/pre_commit_lint.sh`, and the standalone lint gates (`litellm/scripts/ruff_strict_gate.py`, `litellm/scripts/type_discipline_gate.py`, `litellm/scripts/type_check_gate.py`) each hold one of 2 machine-wide slots, so when other sessions or worktrees on the same box are already running heavy work, yours prints "all N machine-wide slots are busy" followed by "queueing" and then stays quiet until a slot frees. Give the command a long timeout and let it wait rather than killing it, retrying it, or assuming it hung. Don't change the # of machine-wide slots or make it unlimited by setting `LITELLM_GATE_SLOTS=0`

If you're trying to create a new function that relies on untyped stuff, instead of adding more Any's and pushing `reportAny` / `reportExplicitAny` closer to their cap in `ANY_CAPS`, just validate it in the caller with Pydantic (a model or `TypeAdapter` that returns the typed thing or raises will do) and then pass the now typed variable in

If you get an LIT001 fail, refactor the code to follow functional programming best practices rather than introducing mutable data structures. For example, build values in one shot with comprehensions or generators wrapped in `tuple()` / `MappingProxyType()` / `frozenset()` instead of seeding an empty `list`/`dict`/`set` and mutating it over time. Ideally, `# mutable-ok` is never used. Reach for it only as a genuine last resort when an immutable rewrite is truly impossible, and always pair it with a real reason

Every lint or type suppression must name the exact rule inside brackets and carry a reason comment, e.g. `# pyright: ignore[reportArgumentType]  # stubs lack async overload` or `# noqa: TID251  # <reason>`. `# type: ignore` is banned (LIT009): `[tool.pyright]` in pyproject.toml sets `enableTypeIgnoreComments` to false, so it silently does nothing

Commit and push your work when you're done without asking

When referencing or running models (coding, QA'ing, writing docs, writing tests, etc.), use the latest model in that model family unless otherwise specified. Treat your training knowledge, memories, configs, and tests as stale, and determine the family's latest with model_prices_and_context_window.json or the web

Always pull before starting any work. The checkout or worktree may be sitting on a stale branch

Internal contributors branch a new PR off the repository's current default branch, with a branch name prefixed with litellm_

Do not add `Co-Authored-By: Claude` or any Claude attribution to commit messages. Never use a `claude/` prefix or put a `/` in a branch name. Do not add "Generated with Claude Code" (or any similar attribution) to PR descriptions or comments. Do not create a new PR/branch off the existing PR to fix/add something that is related and could've just been committed directly to the existing PR's branch

When working on a PR, keep the PR description in sync with new commits being made

Before editing an existing PR's description, fetch its live body and edit that. Never push a copy saved earlier in the session or rebuilt from the template, since the author may have updated the description after you last read it

All GitHub comments must be human-readable and 15-25 words max

Monkeypatching attributes of a class to do testing is an anti-pattern. Prefer dependency-injecting things into classes. That way, at unit test time, you can pass a mocked dependency in

Do not put names of customers or customer company names in code, PR descriptions, issue bodies, etc. This means never mention literally any company name. Especially if you're about to say a sentence mentioning that the reason the PR exists was a feature/model/bug fix/etc. requested by a company. That's the indication that you should replace that company name with "the customer". e.g. not "Model request from Acme (Pylon #1234)" but "Model request from a customer (Pylon #1234)". This is because the codebase is public. The only exception is for publicly known providers or vendors such as OpenAI, Anthropic, AWS Bedrock, etc. only IF we're adding support for that provider/vendor in general and NOT if that PR or whatnot was a request by one of them, and they're actually one of our customers.

CI supply-chain safety: Never pipe a remote script into a shell (`curl ... | bash`, `wget ... | sh`). Download the artifact to a file, verify its SHA-256 checksum, then install. Pin every external tool to a specific version with a full URL (not `latest` or `stable`). Verify checksums for all downloaded binaries, using the provider's official `.sha256` / `.sha256sum` sidecar when available. These rules apply to every download in CI

Prisma migrations apply synchronously at proxy boot, before it serves traffic, so a migration must only change schema, never rewrite rows. No `UPDATE`, `DELETE` or `MERGE`, and no `INSERT ... SELECT`: on a spend-log-sized table any of those is minutes of downtime plus a doubled heap that plain autovacuum won't give back. `tests/code_coverage_tests/check_migrations_no_data_rewrites.py` enforces this. When a rewrite is genuinely bounded and has to ship inside the migration, mark the statement `-- data-migration-ok: <what bounds it>`

Follow these coding conventions for new/updated code (a three-line fix in a legacy file shouldn't trigger huge drive-by refactors):

- Composition over inheritance
- Never-nester: early returns over deep nesting
- Don't throw. Model failures as values (One function (e.g., raise_public) maps error union to existing public exception contracts via exhaustive match + assert_never)
- No mutation. Don't reassign variables, global or local. Instead of mutable lists and dicts, prefer tuples, frozen dataclasses (with slots=True), `MappingProxyType`, etc.
  - Annotate every variable with `: Final` (LIT010). A `TypeVar`, `ParamSpec`, `TypeVarTuple`, or `TypeAliasType` is the exception and stays bare, since mypy reads a Final one as a plain variable instead of a type. Unpacking and walrus targets cannot carry the annotation, so they are implicitly final. Don't rebind them. Never rebind or mutate function parameters (LIT011). `self`/`cls` attribute stores are the exception. If rebinding or in-place mutation is truly unavoidable, suppress with `# rebind-ok: <reason>`
  - Qualify every TypedDict field with `ReadOnly[...]` (LIT012), which nests freely with `Required` / `NotRequired` / `Annotated` in any order. If making the key writable is truly unavoidable, suppress with `# writable-ok: <reason>`
  - Comprehensions take at most one `for` clause and one `if` clause (LIT014). Split stacked clauses into a helper generator, a named intermediate, or a plain loop. Suppress with `# comprehension-ok: <reason>` only when unavoidable
  - Every pydantic model must be frozen (LIT015), set via `model_config = ConfigDict(frozen=True)`, a dict-literal `model_config`, an inner `class Config`, or the class keywords. Subclasses inherit it unless they override it. Replace in-place field writes with `model_copy(update=...)`. If making the model mutable is truly unavoidable, suppress with `# frozen-ok: <reason>` on the `class` line
- Use dependency injection
- Fully typed. No `Any` or coarse types like `dict[str, Any]` or just `dict`. Every function parameter must be strongly typed
- Use tagged unions + match
- No monster files or god objects
- No file sprawl: deliberate file and folder structure
- Standard over hand-rolled: use the official SDK or a library where one exists. Where none does, follow industry standards instead of inventing local conventions
- Internal kwargs: name any kwarg LiteLLM code adds to a request `_litellm_*`. `is_litellm_owned_kwarg` then keeps it out of every provider body, with no edit to `all_litellm_params`. Never write internal state into `metadata`, since OpenAI also treats it as an API param. Use `litellm_metadata` or a `ContextVar` instead
- API-fragmentation-aware: when logic must branch on which API surface produced or consumes data (e.g. chat completions vs Anthropic Messages vs Responses API shapes), proactively look for an existing shared helper (e.g. `litellm_core_utils/prompt_templates/factory.py`) before writing per-surface parsing in the new module. If none exists, add one there instead of duplicating the same format-detection logic in every new guardrail/integration
- Model capabilities live in the cost map: do not decide what a model supports from its name in code (substring, prefix or regex checks, per-model allowlists, version comparisons). Add a supports flag to the model's entry in `model_prices_and_context_window.json` and in its bundled backup copy, then read that flag in code through the existing model info lookup. The cost map is the one source of truth, so a new model works by editing it and users do not need to upgrade LiteLLM. Checks on the provider, route or deployment are fine, and so is a name check kept only as the fallback for a model missing from the cost map, when the flag is read first. Name a flag by the cost map flag naming rules in [litellm/cost/AGENTS.md](litellm/cost/AGENTS.md#cost-map-flag-names), such as the provider prefix, like `gemini_`, on a new flag only one provider's models carry
- Current default for new model names: logic that picks behavior from a model-name table (tokenizer, message framing, supported params) gives a provider's model the table does not list yet that provider's current behavior, never its oldest, since providers ship names faster than any table is updated

Follow conventional commits for commit names and PR titles. A PR that breaks a supported public contract carries `!` after the type or scope in its title, like `refactor(proxy)!: remove the TypeSafe pass-through route`, and one sentence starting "Breaking change:", on its own line at the end of the Description section, naming who is affected and what to change before upgrading, followed on the next line by one sentence starting "Compatibility plan:" naming how callers cope: the opt-out setting that keeps the old behavior, a link to migration docs, or the maintainer who reviewed the break (an @ mention). Write all three when opening the PR so reviewers and review bots never have to ask, since an "Intentional product change:" line or a Severe caveat does not replace them. A change counts as breaking only with evidence. Name the previously valid request, response, config key, CLI flag, env var or integration, its before and after behavior and the migration callers or operators need. A PR that fails that bar gets neither `!` nor a "Breaking change:" sentence. Observable differences alone, including provider price refreshes, additive changes that preserve existing contracts, internal refactors and fixes restoring intended behavior, do not qualify. Investigate uncertain compatibility risks without asserting a confirmed break, and keep billing, security and rollout risk assessments separate (2026-11-03, a price correction was mislabeled breaking, and 2026-11-17, #52165 removed a route without the marker)

## Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs**

Before implementing:
- State your assumptions explicitly. If uncertain, ask
- If multiple interpretations exist, present them. Don't pick silently
- If a simpler approach exists, say so. Push back when warranted
- If something is unclear, stop. Name what's confusing. Ask

## Simplicity First

**Minimum code that solves the problem. Nothing speculative**

- No features beyond what was asked
- No abstractions for single-use code
- No "flexibility" or "configurability" that wasn't requested
- No error handling for impossible scenarios
- If you write 200 lines and it could be 50, rewrite it

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify

Before requesting maintainer review, verify the current PR tip passes required CI and code coverage and has acceptable reviews from the review bots on the PR, such as Veria and Bugbot. Inspect warnings and findings, fix actionable issues, and rerun the affected checks and reviewers after changes. Record evidence for any false positive or unavailable review. Never treat a pending or missing bot result as a pass. Do not lower coverage thresholds or raise `ANY_CAPS` to satisfy a check
