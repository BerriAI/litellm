<!-- The whole description's target audience is humans, not AI agents: write it in plain, simple,
     everyday engineering language, extremely parsable and readable at a glance. This goes double for
     the TLDR, User Flow, and Caveats sections
     Drop every section you have nothing to put in, heading included: a bare "## Relevant issues" or
     "## Affected release" with nothing under it must not appear in the final description -->

## Description

<!-- AI agents may write this section. In 1-3 sentences of plain English, explain what the PR does for users and why,
     as if explaining the change to a teammate. When updating an existing PR, keep whatever the author wrote. Keep this heading
     No bullets, tables, or code names here. Caveats come right below this section, and everything else goes inside the Details block
     When the PR breaks a supported public contract (see the conventional commits rule in AGENTS.md),
     add one sentence here, on its own line with a blank line before it, starting "Breaking change:" naming who is affected and what to change before upgrading, then on the next line one sentence starting "Compatibility plan:"
     naming the opt-out setting that keeps the old behavior, a link to migration docs, or the maintainer who reviewed the break (an @ mention), and put `!`
     after the type or scope in the title, e.g. `refactor(proxy)!: ...`. Never add any of these to a PR that does not meet that bar. The advisory "Breaking change advisory" check warns when a `!` title lacks either line -->

[insert 1-3 sentence description here]

## Caveats

<!-- Group caveats under severity subheadings (### Severe, ### High, ### Medium, ### Low), with
     short bullet points inside each, just like the TLDR: one line per bullet, roughly 10 words max
     Call out known limitations, follow-up work, or anything a reviewer should watch out for
     Include only the tiers that have caveats; drop the empty ones
     - Severe: an evidenced rollout hazard inherent to the intended change, requiring operator planning,
       such as downtime, destructive data changes or a supported workflow requiring migration.
       A changed value or auth implementation alone is not such a hazard. For compatibility breaks,
       name the previously valid request/config, before/after behavior and required migration, and
       still add the `!` title and the "Breaking change:" and "Compatibility plan:" sentences, which this caveat does not replace.
       Provider price refreshes and fixes restoring intended behavior are not breaking by themselves.
       Keep billing and security risks assessed separately (2026-11-03, price correction false positive)
     - High: an unintended hole: a correctness, security, data-loss, or backward-compatibility bug,
       unsafe to ship as is
     - Medium: a real gap someone can hit, but with a workaround or a narrow blast radius
     - Low: anything else worth noting: naming, cleanup, an edge case nobody hits
     Nest bullets as deep as helps: hierarchy beats one long line when it makes things clearer to a
     human reader
     If you assumed something instead of testing it, e.g. "only reproduces with X on" or "no
     user-observable behavior difference", list it here too with what breaks if it is wrong
     Keep this section here, top-level and right below the Description section, never inside the Details block
     Drop this section if there are none -->

<details>
<summary>Details</summary>

## TLDR

<!-- Fill in the bullets below and keep each one short and concrete: one line per bullet, roughly 10 words max
     If the PR intentionally changes what existing users see or how a screen behaves, add a line under the bullets that starts "Intentional product change:" describing what changes, why, and what users lose. Reviewers must never have to infer a deliberate UX change from the diff
     That line does not mark the PR as breaking. A change that breaks a supported public contract also needs the `!` title and the "Breaking change:" and "Compatibility plan:" sentences specified in the Description section -->

Problem this solves:

- <blah>
- ...

How it solves it:

- <blah>
- ...

## User Flow

<!-- Two ordered lists, Before and After, walking the same end user through the same task, written strictly from that user's seat
     Read the linked issue, ticket, or customer thread first so the flow reflects the real application and the routes its users actually hit; don't invent a generic scenario
     Lead each list with one plain sentence saying where the flow fails (Before) or succeeds (After), then number the steps
     Keep it tight: aim for 3 to 5 steps per list, one line each, roughly 20 words max, and never pad a shorter flow with filler steps to hit the count. Cover the one path the PR changes and fold variants (case, other field, second endpoint) into a clause on the step they belong to rather than their own steps. The example below is the target length
     Every step is something the user does or observes: the HTTP method and full URL they hit, what they sent, and what visibly came back (status code, error text, the shape of an ID). UI steps name the page URL and what is on screen
     No LiteLLM internals: never name functions, files, DB tables, config classes, hooks, callbacks, or code paths. "The upload hands back an ID that looks like OpenAI's own `file-abc123` instead of the scrambled one the gateway returned" is right, "no managed-file row was registered" is wrong
     Keep the two lists step-for-step identical until they diverge, so the changed step is obvious
     If the bug had a security or authorization consequence, end each list with what another user could or could no longer do
     Regenerate this section, screenshots included, whenever new commits change the PR's behavior, so it never describes an older revision
     If the PR changes what an Admin UI page shows, embed a before and an after screenshot of that page right after its list, taken at the same URL on the same data, with the rows, fields, or controls that changed boxed in red so a reader spots the difference without reading the steps. These are the UI screenshots for Screenshots / Proof of Fix too: embed them once here and have that section's Before and After steps point back to them instead of repeating the images

Example:

Before: a developer whose app streams chat completions gets no token counts back, so their cost dashboard reads zero

1. They send POST https://litellm-domain/v1/chat/completions with `"stream": true` and no `stream_options`
2. The last SSE chunk arrives with `"usage": null`, so their app records 0 prompt and 0 completion tokens
3. They open https://litellm-domain/ui/?page=logs and see the request logged at $0 spend

After: the same request comes back with real token counts, so the dashboard shows real spend

1. The proxy admin sets `always_include_stream_usage: true` and restarts the proxy
2. The developer sends the same POST https://litellm-domain/v1/chat/completions with `"stream": true` and no `stream_options`
3. The last SSE chunk now carries a `usage` object with real prompt and completion token counts
4. https://litellm-domain/ui/?page=logs shows that request at non-zero spend
-->

## Relevant issues

<!-- e.g., "Fixes #000". Drop the section if there is none -->

## Affected release

<!-- Only for a fix to a regression in a released or rc version (perf, memory, crash, or behavior): name the version it regressed in, e.g. "regression in v1.100.0" or "since v1.101.0-rc.1". Add the `backport-stable` label only when the regression is a P0, meaning its Linear ticket is Urgent (a security hole however narrow, data loss, or a crash or outage for every user on that version), because every labeled PR must be cherry-picked onto the baking rc line before the stable can be tagged; every other regression fix ships in the next rc unlabeled. Drop the section otherwise -->

## Linear ticket

<!-- if you are an internal contributor, add "Resolves " followed by the Linear ticket e.g., "Resolves LIT-1234" to link the Linear ticket to the GitHub PR. If you don't have one, drop the section rather than guessing -->

## Pre-Submission checklist

**Please complete all items before asking a LiteLLM maintainer to review your PR**

- [ ] For LLM translation changes, I recorded the live before/after proof for each affected endpoint, SDK-only path, and provider route prior to marking this PR ready or asking for review
- [ ] I have added meaningful tests
- [ ] The handful of test files covering my change pass locally, e.g. `uv run pytest tests/unit/<your_test_file>.py -v`. Leave the suites (`make test-unit-*`, `make test-unit`) to CI: it finishes in ~15 minutes where a laptop takes an hour or more
- [ ] My PR passes all required CI/CD checks (e.g., lint, schema.d.ts sync check, etc.)
- [ ] My PR's scope is as isolated as possible; it only solves 1 specific problem
- [ ] Every automated review on my PR's latest commit has finished, and I have addressed or replied to each of its findings before requesting a maintainer review

## Delays in PR merge?

If you're seeing a delay in your PR being merged, ping the LiteLLM Team on [Slack (#pr-review)](https://join.slack.com/t/litellmossslack/shared_invite/zt-3o7nkuyfr-p_kbNJj8taRfXGgQI1~YyA) or [Discord (#oss-contributions)](https://discord.gg/WaTJpg66fX).

## Screenshots / Proof of Fix

<!-- Include screenshots, screen recordings, or command (e.g., curl) + output demonstrating that your changes work as expected
     Simple PR exception (2026-10-28, #49030). A mechanical change fully proven by focused checks may skip before/after e2e. Follow AGENTS.md's eligibility rule, trace callers, and verify bug-fix regression sensitivity. Record E2E exception at <tip SHA>, scope, rationale, commands and results here. Tests/static checks suffice only for this exception. Keep CI and bot gates, reassess changed diffs, and honor explicit e2e requests. Omit the Before/After scaffold for an exception
     Otherwise proof must be fully e2e, no mocks, with real provider calls where applicable. Pytest alone is insufficient. The following format applies to live proof
     For LLM translation, verify access to each affected provider/model and capture the baseline before editing code, per AGENTS.md
     Before runs at the merge base and After at the latest product commit. Use a live proxy for the affected endpoints and the affected LiteLLM SDK entry point for SDK-only paths. Give each affected path and provider route its own case even for shared translation code. Include streaming and tool calls where applicable
     If a required case is blocked, keep the PR in draft and record the endpoint or SDK entry point, provider/model, exact blocker, and next step here. Leave the translation QA box unchecked
     Remove the translation QA checkbox only if the PR does not change LLM translation
     Show just the latest proof. Before uses the merge base. After uses the tested tip or (for LLM translation) the latest product commit as per the above. Rerun the affected QA after the behavior has changed. Verified neutral diffs can carry proof with the tested SHA, current tip, equivalence reason, and focused checks as per AGENTS.md and /qa
     Use matching Before/After case headings with numbered commands and observed output. Put shared setup above them. For one case, omit case headings
     A reviewer must be able to rerun every case from the body alone. Give the env var names (never the values) and the client code or curl exactly as it was run. For proxy cases you must also give the proxy start command and the config.yaml. Wrap any block longer than about 20 lines in a collapsed <details> with a one-line summary

### Before (<hash>)

#### <case 1>

1. ...
2. ...

#### <case 2>

1. ...

### After (<hash>)

#### <case 1>

1. ...
2. ...

#### <case 2>

1. ...

     For bug fixes: Before shows the reproduction, After shows the same steps passing
     For new features: Before shows the capability missing, After shows it working end-to-end
     If the change applies to all three LLM endpoints (/v1/responses, /v1/chat/completions, /v1/messages), make each endpoint its own case, not just one
     For UI changes: before/after screenshots under the same headings
     If the main use case runs through a coding tool like Claude Code or Codex, drive that tool interactively the way the user does (never `claude -p`, `codex exec`, or curl on its own) and embed before/after screenshots of its pane under the same headings; curl replays and headless runs can follow as extra cases, never as the only proof -->

## Validation Suite

This section is for internal LiteLLM contributors only. If you're an external contributor, remove this section from your PR and share your test results under Screenshots / Proof of Fix

<!-- Keep one checkbox per skill. Replace the row when a new run finishes.
     Example: - [x] /qa PASSED on <full tested SHA>
     Put each finished skill's proof immediately below its checkbox in a
     plain <details> block with GitHub's default Details label.
     Use the commit the run tested. A passing pre-merge run must cover the latest
     production-code-changing commit or later. Leave the box unchecked until the skill passes.
     Comment @litellm-stampbot when Bugbot reports Low Risk at the current commit
     or when the Validation Suite and the Bugbot and Veria reviews pass.
     Stampbot reads Bugbot and Veria results from GitHub and comments if approval is blocked.
     The post-merge audit records the tested merge commit. The nightly gauntlet records the tested PR head -->

- [ ] /live-pr-risk Pending
- [ ] /qa Pending
- [ ] /caveats Pending
- [ ] /audit Pending after merge
- [ ] /gauntlet Pending nightly review

## Type

<!-- Select the type of Pull Request -->
<!-- Keep only the necessary ones -->

🆕 New Feature
🐛 Bug Fix
🧹 Refactoring
📖 Documentation
🚄 Infrastructure
✅ Test

## QA runbook

<!-- Only needed when your PR edits tests/e2e; delete this section otherwise

For each e2e test you added or changed, list the manual steps a reviewer can follow to reproduce it by hand against a live proxy, mapping 1:1 to what the test asserts: one top-level bullet per test giving its pytest node id followed by what it proves in plain words, then a nested "- [ ]" checklist where each item is a concrete action (route, request body, expected response) and the final item is the sanity-check step shown in the examples. Note environment prerequisites (provider credentials, config flags) and any nuances a manual run will hit. See PRs #32914 and #32963 for full examples

Example checklists:

- tests/e2e/quota_management/ratelimit/test_rate_limit_e2e.py::TestKeyRateLimits::test_rpm_limit_blocks_over_limit - a key allowed 2 requests a minute serves exactly 2 and refuses the 3rd
  - [ ] Generate a limited key: curl -X POST http://localhost:4000/key/generate -H "Authorization: Bearer $LITELLM_MASTER_KEY" -d '{"rpm_limit": 2}'
  - [ ] Send three /v1/chat/completions requests with that key inside one minute
  - [ ] Expect the first two to return 200 and the third to return 429 naming the rpm limit
  - [ ] Sanity check: this test makes sense to add and is not hand-wavey (e.g., assert actual expected spend instead of just spend > 0) or potentially flaky

- tests/e2e/management/test_management_e2e.py::TestModelRoutes::test_model_create_appears_in_ui - a deployment created through the API shows up on the Admin UI models page
  - [ ] POST /model/new with the master key, a bedrock model, and aws_region_name (needs STORE_MODEL_IN_DB=True and AWS credentials)
  - [ ] Open http://localhost:4000/ui/?page=models and expect a deployment row showing the returned model id
  - [ ] Sanity check: this test makes sense to add and is not hand-wavey (e.g., assert actual expected spend instead of just spend > 0) or potentially flaky
-->

## Final Attestation

- [ ] The tests check the right things, including the edge cases, and regressions in the respective real-world customer use-cases are not possible after this PR

</details>
