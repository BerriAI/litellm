import json
from typing import Final

from litellm.proxy.spend_tracking.lens_tool_events import (
    Commit,
    Edit,
    PrCreated,
    Push,
    event_json,
    harness_from_user_agent,
    parse_push,
    remote_path,
    tool_events,
)
from litellm.proxy.spend_tracking.lens_tool_events import (
    TestRun as TestRunEvent,
)

_PUSH_OUTPUT: Final = """remote:
To github.com:acme/app.git
 * [new branch]      feat/x -> feat/x
 ! [rejected]        main -> main (fetch first)
 * [new tag]         v1 -> v1
"""


def _chat(name: str, arguments: dict[str, object], output: str) -> list[dict[str, object]]:
    return [
        {"role": "user", "content": "ship it"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": output},
    ]


def test_remote_path_strips_hosts_and_git_relays():
    assert remote_path("https://github.com/acme/app.git") == "acme/app"
    assert remote_path("git@github.com:acme/app.git") == "acme/app"
    assert remote_path("http://127.0.0.1:8080/api/internal/git/acme/app") == "acme/app"


def test_push_output_keeps_new_branches_and_skips_rejected_and_tags():
    assert parse_push(_PUSH_OUTPUT) == (Push(repo="acme/app", branch="feat/x"),)


def test_chat_shell_push_yields_one_push_event():
    events: Final = tool_events(_chat("Bash", {"command": "git push -u origin feat/x"}, _PUSH_OUTPUT), None)
    assert events == (Push(repo="acme/app", branch="feat/x"),)


def test_anthropic_tool_result_after_last_assistant_only():
    messages: Final = [
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t0", "name": "Bash", "input": {"command": "git commit -m a"}}],
        },
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t0", "content": "[feat/x 1a2b3c4] a"}]},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "pytest -q"}}],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "3 passed", "is_error": False}],
        },
    ]
    assert tool_events(messages, None) == (TestRunEvent(passed=True),)


def test_responses_input_reads_only_trailing_outputs():
    items: Final = [
        {
            "type": "function_call",
            "call_id": "a",
            "name": "shell",
            "arguments": json.dumps({"command": ["git", "commit", "-m", "x"]}),
        },
        {"type": "function_call_output", "call_id": "a", "output": "[feat/y 1a2b3c4] x"},
        {"type": "message", "role": "assistant", "content": "done"},
        {
            "type": "function_call",
            "call_id": "b",
            "name": "shell",
            "arguments": json.dumps({"command": "gh pr create --fill"}),
        },
        {"type": "function_call_output", "call_id": "b", "output": "https://github.com/acme/app/pull/12"},
    ]
    assert tool_events(None, items) == (PrCreated(repo="acme/app", number=12),)


def test_mcp_open_pull_request_links_its_head_branch():
    events: Final = tool_events(
        _chat("mcp__gh__open_pull_request", {"head": "feat/z"}, "Opened https://github.com/acme/app/pull/7"), None
    )
    assert events == (PrCreated(repo="acme/app", number=7), Push(repo="acme/app", branch="feat/z"))


def test_edit_event_counts_lines():
    events: Final = tool_events(
        _chat("Edit", {"file_path": "a.py", "old_string": "x", "new_string": "y\nz"}, "ok"), None
    )
    assert events == (Edit(added=2, removed=1, ext="py"),)


def test_event_json_shapes():
    assert event_json(Commit(branch="b")) == {"type": "commit", "branch": "b"}
    assert event_json(TestRunEvent(passed=False)) == {"type": "test_run", "pass": False}


def test_harness_from_user_agent():
    assert harness_from_user_agent("claude-cli/2.1.0 (external, cli)") == "claude-code"
    assert harness_from_user_agent("codex_cli_rs/0.40") == "codex"
    assert harness_from_user_agent("Custom/1.0") == "custom"


def _call(user_agent: str | None, messages: list[dict[str, object]]) -> dict[str, object]:
    headers: Final = {"user-agent": user_agent} if user_agent else {}
    return {"messages": messages, "litellm_params": {"proxy_server_request": {"headers": headers}}}


def _spend_row(session_id: str | None) -> dict[str, object]:
    return {"session_id": session_id, "metadata": json.dumps({"spend_logs_metadata": {"owner": "kept"}})}


def test_session_request_from_an_agent_gets_lens_facts():
    from litellm.proxy.spend_tracking.spend_tracking_utils import _with_lens_session_facts

    messages: Final = _chat("Bash", {"command": "git push -u origin feat/x"}, _PUSH_OUTPUT)
    row: Final = _with_lens_session_facts(_spend_row("s1"), _call("claude-cli/2.1.0", messages))
    stored: Final = json.loads(row["metadata"])["spend_logs_metadata"]
    assert stored == {
        "owner": "kept",
        "lens": {
            "v": 1,
            "harness": "claude-code",
            "events": [{"type": "push", "repo": "acme/app", "branch": "feat/x"}],
        },
    }


def test_rows_without_a_session_or_agent_signal_are_untouched(monkeypatch):
    from litellm.proxy.spend_tracking.spend_tracking_utils import _with_lens_session_facts

    assert _with_lens_session_facts(_spend_row(None), _call("claude-cli/2.1.0", [])) == _spend_row(None)
    assert _with_lens_session_facts(_spend_row("s1"), _call(None, [])) == _spend_row("s1")
    monkeypatch.setenv("LITELLM_LENS_OUTCOMES", "false")
    assert _with_lens_session_facts(_spend_row("s1"), _call("claude-cli/2.1.0", [])) == _spend_row("s1")
