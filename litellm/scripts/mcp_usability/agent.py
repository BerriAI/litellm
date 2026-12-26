"""Run the read-only tasks as a Claude Code-style agent against a set of MCP connections."""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

import httpx2
import jsonschema
from mcp import types
from mcp_usability.catalogs import ToolSpec
from mcp_usability.connections import ClientTool, Connection, match_upstream
from mcp_usability.surface import anthropic_tool
from mcp_usability.tasks import AgentTask

Profile = Literal["eager", "tool_search"]
PROFILES: Final[tuple[Profile, ...]] = ("eager", "tool_search")
MAX_TURNS: Final = 10
PROXY_DISCOVERY_TOOLS: Final = frozenset(("search_tools", "get_tool_schema"))
PROXY_CALL_TOOL: Final = "call_tool"
EXECUTOR_DISCOVERY_TOOLS: Final = frozenset(("search", "describe", "skills"))
EXECUTOR_PATH: Final = r"tools(?:\.|\[\")([\w-]+)(?:\.|\"\]\.)(\w+)"
EXECUTOR_PROGRAM_CALL: Final = re.compile(EXECUTOR_PATH + r"\s*\(")
ANTHROPIC_URL: Final = "https://api.anthropic.com/v1/messages"
SYSTEM_PROMPT: Final = (
    "You are an engineering assistant. Answer the user's question using the available MCP tools. "
    "All tools are read-only for this task. When you have the answer, reply with it in one or two sentences."
)


@dataclass(frozen=True)
class ToolCall:
    visible_name: str
    upstream: str | None
    schema_valid: bool
    is_error: bool
    discovery: bool = False


@dataclass(frozen=True)
class TaskRun:
    task_id: str
    arm: str
    model: str
    profile: Profile
    success: bool
    calls: tuple[ToolCall, ...]
    prompt_tokens: int
    latency_s: float
    expected: str
    error: str | None = None
    answer: str = ""

    @property
    def first_action(self) -> ToolCall | None:
        return next((call for call in self.calls if not call.discovery), None)

    @property
    def first_tool_correct(self) -> bool:
        return self.first_action is not None and self.first_action.upstream == self.expected

    @property
    def first_args_valid(self) -> bool:
        return self.first_action is not None and self.first_action.schema_valid

    @property
    def retries(self) -> int:
        return sum(1 for call in self.calls if call.is_error)


def _system(connections: Sequence[Connection]) -> list[dict[str, object]]:
    sections: Final = [
        f"## {connection.name}\n{connection.instructions}" for connection in connections if connection.instructions
    ]
    text: Final = SYSTEM_PROMPT + ("\n\n# MCP Server Instructions\n\n" + "\n\n".join(sections) if sections else "")
    return [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]


def _tools(connections: Sequence[Connection], profile: Profile) -> list[dict[str, object]]:
    defined: Final = [
        {**anthropic_tool(tool), **({"defer_loading": True} if profile == "tool_search" else {})}
        for connection in connections
        for tool in connection.tools
    ]
    if profile == "tool_search":
        return [{"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"}, *defined]
    return defined


def _schema_valid(schema: object, arguments: object) -> bool:
    try:
        jsonschema.validate(arguments, schema)
    except jsonschema.ValidationError:
        return False
    return True


def _result_text(result: types.CallToolResult) -> str:
    texts: Final = [block.text for block in result.content if isinstance(block, types.TextContent)]
    return "\n".join(texts) or json.dumps(result.structured_content)


async def _invoke(tool: ClientTool, connection: Connection, arguments: dict[str, object]) -> tuple[str, bool]:
    try:
        result = await connection.session.call_tool(tool.mcp_name, arguments)
    except Exception as error:  # noqa: BLE001 - the agent sees any transport failure as a tool error
        return f"Error calling tool: {error}", True
    return _result_text(result), result.is_error


def answers(task: AgentTask, text: str) -> bool:
    normalized: Final = re.sub(r"(?<=\d)[,\u202f ](?=\d{3}\b)", "", text).lower()
    return all(re.search(rf"(?<![\d.]){re.escape(token.lower())}(?!\d)", normalized) for token in task.answer_tokens)


def _learn_proxy_ids(text: str, proxied: dict[str, tuple[str, ToolSpec]]) -> None:
    try:
        parsed: Final = json.loads(text)
    except json.JSONDecodeError:
        return
    for entry in parsed if isinstance(parsed, list) else [parsed]:
        if isinstance(entry, dict) and isinstance(entry.get("tool_id"), str) and isinstance(entry.get("name"), str):
            upstream = match_upstream(entry["name"], None)
            if upstream is not None:
                proxied[entry["tool_id"]] = upstream


def _executor_target(path: str) -> tuple[str, ToolSpec] | None:
    found: Final = re.fullmatch(EXECUTOR_PATH, path.strip())
    return match_upstream(found[2], found[1].replace("-", "_")) if found else None


def _executor_input(value: object) -> object:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value or {}


def _executor_failed(text: str) -> bool:
    return '"ok":false' in text.replace(" ", "") or '"isError":true' in text.replace(" ", "")


def _record_executor(tool: ClientTool, arguments: dict[str, object], text: str, is_error: bool) -> ToolCall:
    if tool.mcp_name in EXECUTOR_DISCOVERY_TOOLS:
        return ToolCall(tool.visible_name, None, True, is_error, discovery=True)
    failed: Final = is_error or _executor_failed(text)
    if tool.mcp_name == "call":
        calls = arguments.get("calls")
        first = (calls[0] if calls else {}) if isinstance(calls, list) else calls
        target = _executor_target(str(first.get("path", ""))) if isinstance(first, dict) else None
        return ToolCall(
            tool.visible_name,
            f"{target[0]}/{target[1].name}" if target is not None else None,
            target is not None and _schema_valid(target[1].input_schema, _executor_input(first.get("input"))),
            failed,
        )
    used = next(
        (
            match_upstream(name, slug.replace("-", "_"))
            for slug, name in EXECUTOR_PROGRAM_CALL.findall(str(arguments.get("code", "")))
            if slug != "search"
        ),
        None,
    )
    return ToolCall(tool.visible_name, f"{used[0]}/{used[1].name}" if used is not None else None, not failed, failed)


def _record(
    tool: ClientTool,
    arguments: dict[str, object],
    text: str,
    is_error: bool,
    proxied: dict[str, tuple[str, ToolSpec]],
) -> ToolCall:
    if tool.upstream is None and tool.connection == "executor":
        return _record_executor(tool, arguments, text, is_error)
    if tool.upstream is None and tool.mcp_name in PROXY_DISCOVERY_TOOLS:
        _learn_proxy_ids(text, proxied)
        return ToolCall(tool.visible_name, None, True, is_error, discovery=True)
    if tool.upstream is None and tool.mcp_name == PROXY_CALL_TOOL:
        target = proxied.get(str(arguments.get("tool_id")))
        inner = arguments.get("arguments") or {}
        return ToolCall(
            tool.visible_name,
            f"{target[0]}/{target[1].name}" if target is not None else None,
            target is not None and _schema_valid(target[1].input_schema, inner),
            is_error,
        )
    upstream: Final = f"{tool.upstream[0]}/{tool.upstream[1].name}" if tool.upstream is not None else None
    schema: Final = tool.upstream[1].input_schema if tool.upstream is not None else tool.tool.input_schema
    return ToolCall(tool.visible_name, upstream, _schema_valid(schema, arguments), is_error)


async def run_task(
    client: httpx2.AsyncClient,
    model: str,
    arm: str,
    profile: Profile,
    connections: Sequence[Connection],
    task: AgentTask,
) -> TaskRun:
    tools_by_name: Final = {
        tool.visible_name: (tool, connection) for connection in connections for tool in connection.tools
    }
    messages: Final[list[dict[str, object]]] = [{"role": "user", "content": task.prompt}]
    calls: Final[list[ToolCall]] = []
    proxied: Final[dict[str, tuple[str, ToolSpec]]] = {}
    started: Final = time.monotonic()
    prompt_tokens = 0
    final_text = ""
    error: str | None = None
    for _ in range(MAX_TURNS):
        response = await client.post(
            ANTHROPIC_URL,
            json={
                "model": model,
                "max_tokens": 1024,
                "system": _system(connections),
                "tools": _tools(connections, profile),
                "messages": messages,
            },
        )
        if response.status_code != 200:
            error = f"HTTP {response.status_code}: {response.text[:300]}"
            break
        body = response.json()
        usage = body.get("usage", {})
        prompt_tokens += sum(
            int(usage.get(key) or 0)
            for key in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
        )
        content = body["content"]
        messages.append({"role": "assistant", "content": content})
        final_text = " ".join(block.get("text", "") for block in content if block.get("type") == "text")
        calls.extend(
            ToolCall(block["name"], None, True, False, discovery=True)
            for block in content
            if block.get("type") == "server_tool_use"
        )
        uses = [block for block in content if block.get("type") == "tool_use"]
        if not uses:
            break
        results = []
        for use in uses:
            arguments = use.get("input") or {}
            entry = tools_by_name.get(use["name"])
            if entry is None:
                calls.append(ToolCall(use["name"], None, False, True))
                results.append(
                    {"type": "tool_result", "tool_use_id": use["id"], "content": "Unknown tool", "is_error": True}
                )
                continue
            tool, connection = entry
            text, is_error = await _invoke(tool, connection, arguments)
            calls.append(_record(tool, arguments, text, is_error, proxied))
            results.append({"type": "tool_result", "tool_use_id": use["id"], "content": text, "is_error": is_error})
        messages.append({"role": "user", "content": results})
    return TaskRun(
        task_id=task.task_id,
        arm=arm,
        model=model,
        profile=profile,
        success=error is None and answers(task, final_text),
        answer=final_text,
        calls=tuple(calls),
        prompt_tokens=prompt_tokens,
        latency_s=time.monotonic() - started,
        expected=f"{task.server}/{task.tool}",
        error=error,
    )


def anthropic_client() -> httpx2.AsyncClient:
    return httpx2.AsyncClient(
        headers={
            "x-api-key": os.environ["ANTHROPIC_API_KEY"],
            "anthropic-version": "2023-06-01",
            "anthropic-beta": "advanced-tool-use-2025-11-20",
        },
        timeout=httpx2.Timeout(180),
    )


async def run_all(
    models: Sequence[str],
    arms: dict[str, tuple[Sequence[Connection], Sequence[Profile]]],
    tasks: Sequence[AgentTask],
    repetitions: int,
    concurrency: int,
) -> list[TaskRun]:
    limit: Final = asyncio.Semaphore(concurrency)
    async with anthropic_client() as client:

        async def bounded(arm: str, model: str, profile: Profile, task: AgentTask) -> TaskRun:
            async with limit:
                return await run_task(client, model, arm, profile, arms[arm][0], task)

        return list(
            await asyncio.gather(
                *(
                    bounded(arm, model, profile, task)
                    for arm, (_, profiles) in arms.items()
                    for model in models
                    for profile in profiles
                    for task in tasks
                    for _ in range(repetitions)
                )
            )
        )
