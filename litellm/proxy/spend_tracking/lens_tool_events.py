"""What an agent did on one request, read from the tool results it sends back.

Agents return each tool result to the model on their next request, and that
request passes through the gateway. Only the results added since the last
model turn are read, so a long history is never rescanned. The events land on
the request's own spend log under ``spend_logs_metadata.lens``. No command text
or tool output is stored.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from pathlib import PurePosixPath
from typing import Final, TypeAlias

from pydantic import TypeAdapter

from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping

_JSON_VALUE: Final = TypeAdapter(object)
SHELL_TOOLS: Final = frozenset(("bash", "shell", "exec_command", "local_shell", "run_shell_command", "terminal"))
EDIT_TOOLS: Final = frozenset(("edit", "write", "multiedit", "apply_patch", "str_replace_editor", "create_file"))
PR_CREATE_TOOLS: Final = ("create_pull_request", "open_pull_request")

_GIT_PUSH: Final = re.compile(r"\bgit\b[^|;&\n]*\bpush\b")
_GIT_COMMIT: Final = re.compile(r"\bgit\b[^|;&\n]*\bcommit\b")
_GH_PR_CREATE: Final = re.compile(r"\bgh\s+pr\s+create\b")
_TEST_RUN: Final = re.compile(
    r"\b(pytest|npm (run )?test|pnpm test|yarn test|go test|cargo test|vitest|jest|bun test)\b"
)
_PUSH_TO: Final = re.compile(r"^To (\S+)\s*$", re.M)
_PUSH_BLOCK: Final = re.compile(r"(?=^To \S+\s*$)", re.M)
_PUSH_REF: Final = re.compile(
    r"^\s*[ +*=!-]?\s*(?:\[new branch\]|\[new tag\]|\S+\.\.\.?\S+|\S+)\s+(\S+)\s+->\s+(\S+)", re.M
)
_PR_URL: Final = re.compile(r"https://github\.com/([\w.-]+/[\w.-]+)/pull/(\d+)")
_COMMIT_LINE: Final = re.compile(r"^\[([^\s\]]+)(?: \(root-commit\))? [0-9a-f]{7,}\]", re.M)
_EXIT_CODE: Final = re.compile(r"(?:Exit code:?|exit code:?|Process exited with code)\s*(\d+)")
_TEST_FAILED: Final = re.compile(r"\b\d+ failed\b|FAILED|FAIL\b")
_PATCH_FILE: Final = re.compile(r"\*\*\* (?:Add|Update) File: (\S+)")
_URL_HOST: Final = re.compile(r"^[a-z+]+://[^/]+/")
_SCP_HOST: Final = re.compile(r"^(?:[\w.-]+@)?[\w-]+(?:\.[\w-]+)+:(?!//)")
_GIT_RELAY: Final = re.compile(r"^.*?/api/internal/git/")


@dataclass(frozen=True, slots=True)
class Push:
    repo: str
    branch: str


@dataclass(frozen=True, slots=True)
class Commit:
    branch: str


@dataclass(frozen=True, slots=True)
class Edit:
    added: int
    removed: int
    ext: str | None


@dataclass(frozen=True, slots=True)
class TestRun:
    passed: bool


@dataclass(frozen=True, slots=True)
class PrCreated:
    repo: str
    number: int


ToolEvent: TypeAlias = Push | Commit | Edit | TestRun | PrCreated


@dataclass(frozen=True, slots=True)
class _ToolResult:
    name: str
    arguments: object
    output: str
    is_error: bool


def remote_path(url: str) -> str:
    """The remote's path without scheme, host or ``.git``, so GitHub, GitLab
    subgroups and git relays such as ``/api/internal/git/<org>/<repo>`` compare by suffix."""
    without_url_host: Final = _URL_HOST.sub("", url)
    without_scp_host: Final = _SCP_HOST.sub("", without_url_host)
    without_relay: Final = _GIT_RELAY.sub("", "/" + without_scp_host)
    return without_relay.strip("/").removesuffix(".git")


def _shipped_ref(match: re.Match[str]) -> str | None:
    line: Final = match.group(0)
    destination: Final = match.group(2)
    if "rejected" in line or "[new tag]" in line or destination.startswith("refs/tags/"):
        return None
    return destination.removeprefix("refs/heads/")


def _block_pushes(block: str) -> tuple[Push, ...]:
    target: Final = _PUSH_TO.search(block)
    if target is None:
        return ()
    repo: Final = remote_path(target.group(1))
    branches: Final = (_shipped_ref(ref) for ref in _PUSH_REF.finditer(block[target.end() :]))
    return tuple(Push(repo=repo, branch=branch) for branch in branches if branch)


def parse_push(output: str) -> tuple[Push, ...]:
    return tuple(chain.from_iterable(_block_pushes(block) for block in _PUSH_BLOCK.split(output)))


def _base_name(name: str) -> str:
    lowered: Final = name.lower()
    return re.split(r"__|-|\.", lowered)[-1]


def _json_or_text(arguments: object) -> object:
    if not isinstance(arguments, str):
        return arguments
    try:
        return _JSON_VALUE.validate_json(arguments)
    except ValueError:
        return arguments


def _command(arguments: object) -> str:
    decoded: Final = _json_or_text(arguments)
    if isinstance(decoded, str):
        return decoded
    fields: Final = as_str_mapping(decoded)
    if fields is None:
        return ""
    for key in ("command", "cmd", "script"):
        value = fields.get(key)
        parts = as_object_list(value)
        if parts is not None:
            return " ".join(str(part) for part in parts)
        if isinstance(value, str):
            return value
    action: Final = fields.get("action")
    return _command(action) if as_str_mapping(action) is not None else ""


def _fields(arguments: object) -> Mapping[str, object]:
    decoded: Final = _json_or_text(arguments)
    if isinstance(decoded, str):
        return {"_raw": decoded}
    return as_str_mapping(decoded) or {}


def _text_field(fields: Mapping[str, object], *keys: str) -> str:
    return next((value for key in keys if isinstance(value := fields.get(key), str) and value), "")


def _line_count(text: str) -> int:
    return len(text.splitlines())


def _patch_counts(patch: str) -> tuple[int, int, str]:
    lines: Final = patch.splitlines()
    added: Final = sum(1 for line in lines if line.startswith("+") and not line.startswith("+++"))
    removed: Final = sum(1 for line in lines if line.startswith("-") and not line.startswith("---"))
    files: Final = (match.group(1) for line in lines if (match := _PATCH_FILE.match(line)))
    return added, removed, next(files, "")


def _multiedit_counts(fields: Mapping[str, object]) -> tuple[int, int]:
    edits: Final = tuple(as_str_mapping(edit) or {} for edit in as_object_list(fields.get("edits")) or ())
    return (
        sum(_line_count(_text_field(edit, "new_string")) for edit in edits),
        sum(_line_count(_text_field(edit, "old_string")) for edit in edits),
    )


def edit_event(name: str, fields: Mapping[str, object]) -> Edit | None:
    tool: Final = _base_name(name)
    path: Final = _text_field(fields, "file_path", "path", "filePath")
    counts: Final = _edit_counts(tool, fields, path)
    if counts is None:
        return None
    added, removed, target = counts
    return Edit(added=added, removed=removed, ext=PurePosixPath(target).suffix.lstrip(".") or None)


def _edit_counts(tool: str, fields: Mapping[str, object], path: str) -> tuple[int, int, str] | None:
    match tool:
        case "edit" | "str_replace_editor":
            return (
                _line_count(_text_field(fields, "new_string", "newString", "new_str")),
                _line_count(_text_field(fields, "old_string", "oldString", "old_str")),
                path,
            )
        case "multiedit":
            multi_added, multi_removed = _multiedit_counts(fields)
            return multi_added, multi_removed, path
        case "write" | "create_file":
            return _line_count(_text_field(fields, "content")), 0, path
        case "apply_patch":
            patch_added, patch_removed, patched = _patch_counts(_text_field(fields, "input", "patch", "_raw"))
            return patch_added, patch_removed, path or patched
        case _:
            return None


def _test_passed(output: str, is_error: bool) -> bool:
    exit_code: Final = _EXIT_CODE.search(output)
    return not (is_error or (exit_code is not None and exit_code.group(1) != "0") or _TEST_FAILED.search(output))


def _pr_urls(output: str) -> Iterator[tuple[str, int]]:
    for match in _PR_URL.finditer(output):
        yield match.group(1), int(match.group(2))


def _shell_events(result: _ToolResult) -> Iterator[ToolEvent]:
    command: Final = _command(result.arguments)
    if _GIT_PUSH.search(command) or (not command and _PUSH_TO.search(result.output)):
        yield from parse_push(result.output)
    if _GH_PR_CREATE.search(command):
        yield from (PrCreated(repo=repo, number=number) for repo, number in _pr_urls(result.output))
    if _GIT_COMMIT.search(command):
        yield from (Commit(branch=match.group(1)) for match in _COMMIT_LINE.finditer(result.output))
    if "*** Begin Patch" in command:
        patch_edit: Final = edit_event("apply_patch", {"input": command})
        if patch_edit is not None:
            yield patch_edit
    if _TEST_RUN.search(command):
        yield TestRun(passed=_test_passed(result.output, result.is_error))


def _pr_tool_events(result: _ToolResult) -> Iterator[ToolEvent]:
    head: Final = _text_field(_fields(result.arguments), "head", "branch", "headBranch")
    for repo, number in _pr_urls(result.output):
        yield PrCreated(repo=repo, number=number)
        if head:
            yield Push(repo=repo, branch=head)


def classify(result: _ToolResult) -> tuple[ToolEvent, ...]:
    tool: Final = _base_name(result.name)
    if tool in SHELL_TOOLS or (not result.name and result.output):
        return tuple(_shell_events(result))
    if tool in EDIT_TOOLS:
        edit: Final = None if result.is_error else edit_event(result.name, _fields(result.arguments))
        return () if edit is None else (edit,)
    if tool.endswith(PR_CREATE_TOOLS):
        return tuple(_pr_tool_events(result))
    return ()


def _text(content: object) -> str:
    if isinstance(content, str):
        return content
    parts: Final = as_object_list(content)
    if parts is not None:
        return "\n".join(_text(part) for part in parts)
    fields: Final = as_str_mapping(content)
    if fields is None:
        return "" if content is None else str(content)
    return _text(fields.get("text") or fields.get("content") or fields.get("output") or "")


def _messages(value: object) -> tuple[Mapping[str, object], ...]:
    return tuple(message for item in as_object_list(value) or () if (message := as_str_mapping(item)) is not None)


def _message_calls(message: Mapping[str, object]) -> Iterator[tuple[str, tuple[str, object]]]:
    for block in _messages(message.get("content")):
        if block.get("type") == "tool_use":
            yield str(block.get("id")), (str(block.get("name") or ""), block.get("input"))
    for call in _messages(message.get("tool_calls")):
        function = as_str_mapping(call.get("function")) or {}
        yield str(call.get("id")), (str(function.get("name") or ""), function.get("arguments"))


def _assistant_calls(messages: Sequence[Mapping[str, object]]) -> Mapping[str, tuple[str, object]]:
    assistants: Final = (message for message in messages if message.get("role") == "assistant")
    return dict(chain.from_iterable(_message_calls(message) for message in assistants))


def _after_last_assistant(messages: Sequence[Mapping[str, object]]) -> Sequence[Mapping[str, object]]:
    last: Final = max(
        (index for index, message in enumerate(messages) if message.get("role") == "assistant"), default=-1
    )
    return messages[last + 1 :]


def _message_results(message: Mapping[str, object], calls: Mapping[str, tuple[str, object]]) -> Iterator[_ToolResult]:
    if message.get("role") == "tool":
        name, arguments = calls.get(str(message.get("tool_call_id")), ("", None))
        yield _ToolResult(name=name, arguments=arguments, output=_text(message.get("content")), is_error=False)
        return
    for block in _messages(message.get("content")):
        if block.get("type") != "tool_result":
            continue
        name, arguments = calls.get(str(block.get("tool_use_id")), ("", None))
        yield _ToolResult(
            name=name, arguments=arguments, output=_text(block.get("content")), is_error=block.get("is_error") is True
        )


def _chat_results(messages: Sequence[Mapping[str, object]]) -> Iterator[_ToolResult]:
    """Chat and Anthropic Messages shapes: everything after the last assistant
    turn is new. Claude Code can append reminder messages after the tool
    results, so the results are not always in the final message."""
    calls: Final = _assistant_calls(messages)
    for message in _after_last_assistant(messages):
        yield from _message_results(message, calls)


def _response_call(item: Mapping[str, object]) -> tuple[str, tuple[str, object]] | None:
    call_id: Final = str(item.get("call_id"))
    match item.get("type"):
        case "function_call":
            return call_id, (str(item.get("name") or ""), item.get("arguments"))
        case "custom_tool_call":
            return call_id, (str(item.get("name") or ""), {"input": item.get("input")})
        case "local_shell_call":
            return call_id, ("local_shell", item.get("action"))
        case _:
            return None


def _trailing_outputs(items: Sequence[Mapping[str, object]]) -> Sequence[Mapping[str, object]]:
    first_output: Final = next(
        (index for index in range(len(items), 0, -1) if not str(items[index - 1].get("type", "")).endswith("_output")),
        0,
    )
    return items[first_output:]


def _responses_results(items: Sequence[Mapping[str, object]]) -> Iterator[_ToolResult]:
    """Responses API input: only the trailing ``*_output`` items are new, since
    Codex resends earlier call and output pairs with no assistant item between them."""
    calls: Final = dict(call for item in items if (call := _response_call(item)) is not None)
    for item in _trailing_outputs(items):
        name, arguments = calls.get(str(item.get("call_id")), ("", None))
        yield _ToolResult(name=name, arguments=arguments, output=_text(item.get("output")), is_error=False)


def new_tool_results(messages: object, responses_input: object) -> tuple[_ToolResult, ...]:
    chat: Final = _messages(messages)
    if chat:
        return tuple(_chat_results(chat))
    return tuple(_responses_results(_messages(responses_input)))


def tool_events(messages: object, responses_input: object) -> tuple[ToolEvent, ...]:
    found: Final = chain.from_iterable(classify(result) for result in new_tool_results(messages, responses_input))
    return tuple(dict.fromkeys(found))


def event_json(event: ToolEvent) -> Mapping[str, object]:
    match event:
        case Push(repo=repo, branch=branch):
            return {"type": "push", "repo": repo, "branch": branch}
        case Commit(branch=branch):
            return {"type": "commit", "branch": branch}
        case Edit(added=added, removed=removed, ext=ext):
            return {"type": "edit", "added": added, "removed": removed, "ext": ext}
        case TestRun(passed=passed):
            return {"type": "test_run", "pass": passed}
        case PrCreated(repo=repo, number=number):
            return {"type": "pr_created", "repo": repo, "number": number}


def harness_from_user_agent(user_agent: str) -> str:
    lowered: Final = user_agent.lower()
    known: Final = (
        ("claude-cli", "claude-code"),
        ("claude-code", "claude-code"),
        ("codex", "codex"),
        ("opencode", "opencode"),
    )
    return next((name for marker, name in known if marker in lowered), lowered.split("/")[0])
