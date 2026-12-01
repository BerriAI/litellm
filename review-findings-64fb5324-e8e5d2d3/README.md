# Review findings on the #51788 code in the combined OAuth backports, reproduced

Stable `64fb53241c3244010178bfb34249eb592b0cc813`, LTS `e8e5d2d3c6fe5498012358876f007a7ada3894b7`. Verification only, no source edits. Product functions were run against a task-owned database with a synthetic grant row that is deleted afterwards. The token endpoint and the upstream MCP client are fakes, all token values are literals like `fake-access-1`

| Finding | Result | File |
|---|---|---|
| Token refresh drops `needs_scopes` without new consent | reproduced on both lines | `stable_64fb5324.txt`, `lts_e8e5d2d3.txt` |
| Concurrent `record_oauth_scope_refusal` calls keep only one scope | reproduced on both lines, 20 of 20 ungated rounds | same files |
| Refusals on prompts and resources operations never record `needs_scopes` | reproduced on both lines, tools listing as control records it | `finding4_*.txt` |
| A wider request finishes on a narrower grant | intended #51788 behavior. Provider-side refusal of an ungranted scope was not exercised live | n/a |

Main fixed the first two after #51788, in #52809 (`23129b0f`) and #53200 (`db902088`). Neither is in the backports, see `main_followups.txt`. The third has the same three `_note_scope_refusal` call sites on main at `7a001b58`, so it is not fixed there

Scripts: `review_findings_repro.py <db module>`, `review_finding4_repro.py <mcp_server package>`, run with the checkout on `PYTHONPATH` and `DATABASE_URL` pointing at a disposable database
