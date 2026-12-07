import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import { DataTable } from "@/components/shared/DataTable";

import type { LogEntry } from "../types";
import { getRequestLogsTableColumns } from "./RequestLogsTableColumns";

const { copyToClipboardMock } = vi.hoisted(() => ({ copyToClipboardMock: vi.fn() }));

vi.mock("@/utils/dataUtils", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/utils/dataUtils")>()),
  copyToClipboard: copyToClipboardMock,
}));

const logEntry = (overrides: Partial<LogEntry>): LogEntry => ({
  request_id: "req-1",
  api_key: "key-1",
  team_id: "team-1",
  model: "gpt-4o",
  model_id: "model-1",
  call_type: "acompletion",
  spend: 0,
  total_tokens: 10,
  prompt_tokens: 5,
  completion_tokens: 5,
  startTime: "2026-07-07T09:50:13Z",
  endTime: "2026-07-07T09:50:14Z",
  cache_hit: "false",
  messages: [],
  response: {},
  ...overrides,
});

const noopDeps = { onKeyHashClick: vi.fn(), onSessionClick: vi.fn() };

describe("Customer column", () => {
  it("shows recognized customer names instead of IDs", () => {
    renderRows([
      logEntry({
        metadata: {
          user_api_key_customer_org_id: "org-id",
          user_api_key_customer_org_alias: "Org display",
          user_api_key_customer_member_id: "member-id",
          user_api_key_customer_member_alias: "Member display",
        },
      }),
    ]);
    const cell = screen.getByRole("cell", { name: /Member display/ });
    expect(cell).toHaveTextContent("Org display");
    expect(cell).toHaveTextContent("Recognized");
    expect(cell).not.toHaveTextContent("member-id");
  });

  it("shows a legacy customer as asserted", () => {
    renderRows([logEntry({ end_user: "legacy-customer" })]);
    expect(screen.getByRole("cell", { name: /legacy-customer.*Asserted/ })).toHaveTextContent("legacy-customer");
  });
});

function renderRows(rows: LogEntry[], deps = noopDeps) {
  render(
    <DataTable
      data={rows}
      columns={getRequestLogsTableColumns(deps)}
      getRowId={(row) => row.request_id}
      size="compact"
    />,
  );
}

describe("Request client", () => {
  it.each([
    ["Antigravity/1.5.23", "Antigravity"],
    ["claude-cli/2.0.0", "Claude Code"],
    ["codex_cli_rs/1.0.0", "Codex"],
    ["GeminiCLI/1.0.0", "Gemini CLI"],
    ["Cursor/1.0.0", "Cursor"],
    ["some-client/1.0.0", "Unknown client"],
  ])("identifies %s as %s on an API key request", (userAgent, client) => {
    renderRows([logEntry({ metadata: { user_agent: userAgent, authenticated_with_virtual_key: true } })]);

    expect(screen.getByRole("cell", { name: new RegExp(`${client} API key`) })).toBeInTheDocument();
  });

  it("uses the server call type to identify an Antigravity subscription request", () => {
    renderRows([
      logEntry({
        call_type: "antigravity_subscription_list_price_estimate",
        metadata: { user_agent: "Cursor/1.0.0" },
      }),
    ]);

    expect(screen.getByRole("cell", { name: /Antigravity Subscription/ })).toBeInTheDocument();
  });

  it("identifies a client by its logged User-Agent tag", () => {
    renderRows([
      logEntry({ request_tags: ["User-Agent: agy/1.5.23"], metadata: { authenticated_with_virtual_key: true } }),
    ]);

    expect(screen.getByRole("cell", { name: /Antigravity API key/ })).toBeInTheDocument();
  });

  it("labels a row with no virtual-key proof as Gateway", () => {
    renderRows([logEntry({ metadata: { user_agent: "agy/1.5.23" } })]);

    expect(screen.getByRole("cell", { name: /Antigravity\s*Gateway/ })).toBeInTheDocument();
  });

  it("shows an unknown subscription price rather than zero", () => {
    renderRows([
      logEntry({
        call_type: "antigravity_subscription_list_price_estimate",
        metadata: { subscription_price_unknown: true },
      }),
    ]);

    expect(screen.getByRole("cell", { name: "Unknown, no price mapping" })).toBeInTheDocument();
  });
});

describe("Cost column", () => {
  it("renders '-' for zero spend with no tooltip, so hovering never shows a contradictory $0", async () => {
    const user = userEvent.setup();
    renderRows([logEntry({ request_id: "req-zero", spend: 0 })]);

    for (const dash of screen.getAllByText("-")) {
      await user.hover(dash);
    }
    expect(screen.queryByText("$0")).not.toBeInTheDocument();
  });

  it("shows the full-precision raw value in the tooltip for a real spend", async () => {
    const user = userEvent.setup();
    renderRows([logEntry({ request_id: "req-spend", spend: 0.00012345678 })]);

    await user.hover(screen.getByText("$0.000123"));
    expect(await screen.findByText("$0.00012345678")).toBeInTheDocument();
  });

  it("shows the summed session total, not the representative call's spend, for a multi-round session", () => {
    renderRows([
      logEntry({
        request_id: "req-session",
        spend: 0.01,
        session_id: "sess-1",
        session_total_count: 3,
        session_total_spend: 0.06,
      }),
    ]);

    expect(screen.getByText("$0.060000")).toBeInTheDocument();
    expect(screen.queryByText("$0.010000")).not.toBeInTheDocument();
    expect(screen.getByText("session total")).toBeInTheDocument();
  });

  it("does not label the per-call spend a session total when the aggregate is unavailable", () => {
    const rowWithoutAggregate: Partial<LogEntry> = {
      request_id: "req-session-no-aggregate",
      spend: 0.01,
      session_id: "sess-1",
      session_total_count: 3,
    };
    renderRows([logEntry(rowWithoutAggregate)]);

    expect(screen.getByText("$0.010000")).toBeInTheDocument();
    expect(screen.queryByText("session total")).not.toBeInTheDocument();
  });
});

describe("Duration column", () => {
  const sessionRow: Partial<LogEntry> = {
    request_id: "req-session-duration",
    request_duration_ms: 1200,
    session_id: "sess-1",
    session_total_count: 3,
  };

  it("shows the summed session duration, not the representative call's duration, for a multi-round session", () => {
    const aggregatedRow: Partial<LogEntry> = { ...sessionRow, session_total_duration_ms: 5400 };
    renderRows([logEntry(aggregatedRow)]);

    expect(screen.getByText("5.40")).toBeInTheDocument();
    expect(screen.queryByText("1.20")).not.toBeInTheDocument();
    expect(screen.getByText("session total")).toBeInTheDocument();
  });

  it("does not label the per-call duration a session total when the aggregate is unavailable", () => {
    renderRows([logEntry(sessionRow)]);

    expect(screen.getByText("1.20")).toBeInTheDocument();
    expect(screen.queryByText("session total")).not.toBeInTheDocument();
  });

  it("shows the call's own duration for a single-call session", () => {
    const singleCallRow: Partial<LogEntry> = {
      ...sessionRow,
      request_id: "req-single-duration",
      session_id: "sess-2",
      session_total_count: 1,
      session_total_duration_ms: 1200,
    };
    renderRows([logEntry(singleCallRow)]);

    expect(screen.getByText("1.20")).toBeInTheDocument();
  });
});

describe("Internal User column", () => {
  const emailById: Record<string, string> = { "106514937785257944828": "alice@example.com" };
  const deps = { ...noopDeps, resolveUserEmail: (userId: string) => emailById[userId] };

  it("shows the user's email instead of the raw id, with both in the tooltip", async () => {
    const user = userEvent.setup();
    renderRows([logEntry({ request_id: "req-known-user", user: "106514937785257944828" })], deps);

    const emailCell = screen.getByText("alice@example.com");
    expect(screen.queryByText("106514937785257944828")).not.toBeInTheDocument();
    await user.hover(emailCell);
    expect(await screen.findByText("alice@example.com (106514937785257944828)")).toBeInTheDocument();
  });

  it("shows the email stored in the log metadata when the user list has no entry for that user", async () => {
    const user = userEvent.setup();
    renderRows(
      [
        logEntry({
          request_id: "req-sso-user",
          user: "okta|abc123",
          metadata: { user_api_key_user_email: "sso-user@example.com" },
        }),
      ],
      deps,
    );

    const emailCell = screen.getByText("sso-user@example.com");
    expect(screen.queryByText("okta|abc123")).not.toBeInTheDocument();
    await user.hover(emailCell);
    expect(await screen.findByText("sso-user@example.com (okta|abc123)")).toBeInTheDocument();
  });

  it("prefers the user list email over the one stored in the log metadata", () => {
    renderRows(
      [
        logEntry({
          request_id: "req-renamed-user",
          user: "106514937785257944828",
          metadata: { user_api_key_user_email: "old@example.com" },
        }),
      ],
      deps,
    );

    expect(screen.getByText("alice@example.com")).toBeInTheDocument();
    expect(screen.queryByText("old@example.com")).not.toBeInTheDocument();
  });

  it("falls back to the raw id when no email is known for the user", () => {
    renderRows([logEntry({ request_id: "req-unknown-user", user: "unknown-user-id" })], deps);

    expect(screen.getByText("unknown-user-id")).toBeInTheDocument();
  });
});

describe("Tokens column", () => {
  const sessionRow: Partial<LogEntry> = {
    request_id: "req-session-tokens",
    total_tokens: 10,
    prompt_tokens: 7,
    completion_tokens: 3,
    session_id: "sess-1",
    session_total_count: 3,
  };

  it("shows the summed session token usage, not the representative call's tokens, for a multi-round session", () => {
    const aggregatedRow: Partial<LogEntry> = {
      ...sessionRow,
      session_total_tokens: 60,
      session_total_prompt_tokens: 42,
      session_total_completion_tokens: 18,
    };
    renderRows([logEntry(aggregatedRow)]);

    const tokensCell = screen.getByRole("cell", { name: /\(42\+18\)/ });
    expect(tokensCell).toHaveTextContent("60");
    expect(tokensCell).toHaveTextContent("session total");
    expect(screen.queryByText("10")).not.toBeInTheDocument();
    expect(screen.queryByText("(7+3)")).not.toBeInTheDocument();
  });

  it("falls back to the call's own tokens with no session label when the backend sent no session token sums", () => {
    renderRows([logEntry(sessionRow)]);

    const tokensCell = screen.getByRole("cell", { name: /\(7\+3\)/ });
    expect(tokensCell).toHaveTextContent("10");
    expect(tokensCell).not.toHaveTextContent("session total");
  });
});

describe("Type column", () => {
  it("shows the conversation badge and composition even when an MCP call represents the conversation", async () => {
    const user = userEvent.setup();
    const mcpRepresentative = {
      request_id: "req-mcp-rep",
      call_type: "call_mcp_tool",
      session_id: "sess-edge",
      session_total_count: 3,
      session_llm_count: 2,
      mcp_tool_call_count: 1,
      session_agent_count: 0,
    };
    renderRows([logEntry(mcpRepresentative)]);

    expect(screen.queryByText("MCP")).not.toBeInTheDocument();
    await user.hover(screen.getByText("3"));
    expect(await screen.findByText("2 LLM • 1 MCP")).toBeInTheDocument();
  });

  it("keeps the plain MCP badge for a single MCP call", () => {
    renderRows([logEntry({ request_id: "req-mcp-solo", call_type: "call_mcp_tool", session_total_count: 1 })]);

    expect(screen.getByText("MCP")).toBeInTheDocument();
  });

  it("marks a batch cost row with the Batch badge instead of LLM", () => {
    renderRows([logEntry({ request_id: "batch_1_batch_cost", call_type: "aretrieve_batch" })]);

    expect(screen.getByText("Batch")).toBeInTheDocument();
    expect(screen.queryByText("LLM")).not.toBeInTheDocument();
  });

  it("keeps the Batch label on the grouped create-plus-cost session instead of a row count", () => {
    const groupedCostRow: Partial<LogEntry> = {
      request_id: "batch_1_batch_cost",
      call_type: "aretrieve_batch",
      session_id: "batch_1",
      session_total_count: 2,
    };
    renderRows([logEntry(groupedCostRow)]);

    expect(screen.getByText("Batch")).toBeInTheDocument();
    expect(screen.queryByText("2")).not.toBeInTheDocument();
  });
});

describe("batch rows", () => {
  const batchRow = (overrides: Partial<LogEntry>): LogEntry =>
    logEntry({
      request_id: "batch_abc123_batch_cost",
      call_type: "aretrieve_batch",
      ...overrides,
    });

  it("rolls partial failures into the status badge instead of reporting blanket Success", async () => {
    const user = userEvent.setup();
    renderRows([batchRow({ metadata: { batch_successful_requests: 2, batch_failed_requests: 1 } })]);

    expect(screen.queryByText("Success")).not.toBeInTheDocument();
    await user.hover(screen.getByText("2/3 succeeded"));
    expect(await screen.findByText("1 of 3 batch requests failed")).toBeInTheDocument();
  });

  it("keeps the Success badge when every batch request succeeded", () => {
    renderRows([batchRow({ metadata: { batch_successful_requests: 3, batch_failed_requests: 0 } })]);

    expect(screen.getByText("Success")).toBeInTheDocument();
  });

  it("keeps the Failure badge when the batch row itself failed, whatever the counts say", () => {
    renderRows([batchRow({ metadata: { status: "failure", batch_successful_requests: 2, batch_failed_requests: 1 } })]);

    expect(screen.getByText("Failure")).toBeInTheDocument();
    expect(screen.queryByText("2/3 succeeded")).not.toBeInTheDocument();
  });

  it("shows the provider batch id, not the synthetic _batch_cost request id", () => {
    renderRows([batchRow({ metadata: { batch_successful_requests: 1, batch_failed_requests: 0 } })]);

    expect(screen.getByText("batch_abc123")).toBeInTheDocument();
    expect(screen.queryByText("batch_abc123_batch_cost")).not.toBeInTheDocument();
    expect(screen.getByText("batch cost")).toBeInTheDocument();
  });

  it("leaves ordinary request ids untouched", () => {
    renderRows([logEntry({ request_id: "chatcmpl-42", litellm_call_id: "chatcmpl-42" })]);

    expect(screen.getByText("chatcmpl-42")).toBeInTheDocument();
    expect(screen.queryByText("batch cost")).not.toBeInTheDocument();
  });
});

describe("Request ID column", () => {
  it("shows only the request id in the cell and the x-litellm-call-id in its tooltip when they differ", async () => {
    const user = userEvent.setup();
    renderRows([logEntry({ request_id: "chatcmpl-9", litellm_call_id: "call-uuid-9" })]);

    expect(screen.getByText("chatcmpl-9")).toBeInTheDocument();
    expect(screen.queryByText("call-uuid-9")).not.toBeInTheDocument();

    await user.hover(screen.getByText("chatcmpl-9"));
    expect(await screen.findByText("x-litellm-call-id: call-uuid-9")).toBeInTheDocument();
  });

  it("copies the x-litellm-call-id from the tooltip without opening the row", async () => {
    const user = userEvent.setup();
    const onRowClick = vi.fn();
    render(
      <DataTable
        data={[logEntry({ request_id: "chatcmpl-9", litellm_call_id: "call-uuid-9" })]}
        columns={getRequestLogsTableColumns(noopDeps)}
        getRowId={(row) => row.request_id}
        size="compact"
        onRowClick={onRowClick}
      />,
    );

    await user.hover(screen.getByText("chatcmpl-9"));
    fireEvent.click(await screen.findByRole("button", { name: "Copy x-litellm-call-id" }));

    expect(copyToClipboardMock).toHaveBeenCalledWith("call-uuid-9");
    expect(onRowClick).not.toHaveBeenCalled();
  });

  it("keeps the plain id tooltip when request id and call id are the same", async () => {
    const user = userEvent.setup();
    renderRows([logEntry({ request_id: "same-id-7", litellm_call_id: "same-id-7" })]);

    await user.hover(screen.getByText("same-id-7"));
    await waitFor(() => expect(screen.getAllByText("same-id-7")).toHaveLength(2));
    expect(screen.queryByText(/x-litellm-call-id/)).not.toBeInTheDocument();
  });

  it("keeps the plain id tooltip when the row carries no call id", async () => {
    const user = userEvent.setup();
    renderRows([logEntry({ request_id: "chatcmpl-no-call", litellm_call_id: null })]);

    await user.hover(screen.getByText("chatcmpl-no-call"));
    await waitFor(() => expect(screen.getAllByText("chatcmpl-no-call")).toHaveLength(2));
    expect(screen.queryByText(/x-litellm-call-id/)).not.toBeInTheDocument();
  });
});

describe("Model column", () => {
  it("keeps a long conversation's inline cell to the latest call's model", () => {
    const conversationCall: Partial<LogEntry> = {
      request_id: "req-session",
      model: "gpt-5.6",
      session_id: "sess-1",
      session_total_count: 4,
      session_models: ["claude-sonnet-5", "gemini-3-pro", "gpt-5.6", "o4-mini"],
    };
    renderRows([logEntry(conversationCall)]);

    expect(screen.getByText("gpt-5.6")).toBeInTheDocument();
    for (const otherModel of ["claude-sonnet-5", "gemini-3-pro", "o4-mini"]) {
      expect(screen.queryByText(otherModel)).not.toBeInTheDocument();
    }
  });

  it("reveals the conversation's other models in the hover popup", async () => {
    const user = userEvent.setup();
    const conversationCall: Partial<LogEntry> = {
      request_id: "req-session",
      model: "gpt-5.6",
      session_id: "sess-1",
      session_total_count: 3,
      session_models: ["claude-sonnet-5", "gpt-5.6"],
    };
    renderRows([logEntry(conversationCall)]);

    await user.hover(screen.getByText("+1"));

    expect(await screen.findByText("claude-sonnet-5")).toBeInTheDocument();
  });

  it("flags a conversation whose model list was capped by the server", async () => {
    const user = userEvent.setup();
    const cappedCall: Partial<LogEntry> = {
      request_id: "req-capped",
      model: "gpt-5.6",
      session_id: "sess-2",
      session_total_count: 30,
      session_models: ["claude-sonnet-5", "gpt-5.6"],
      session_models_truncated: true,
    };
    renderRows([logEntry(cappedCall)]);

    await user.hover(screen.getByText("+1"));

    expect(await screen.findByText("More models not shown")).toBeInTheDocument();
  });

  it("keeps a single call's own model and shows no overflow marker", () => {
    renderRows([logEntry({ request_id: "req-single", model: "gpt-5.6" })]);

    expect(screen.getByText("gpt-5.6")).toBeInTheDocument();
    expect(screen.queryByText(/^\+\d+$/)).not.toBeInTheDocument();
  });
});

describe("row action cells", () => {
  it("reports the key hash through the injected dependency rather than a row field", async () => {
    const user = userEvent.setup();
    const deps = { onKeyHashClick: vi.fn(), onSessionClick: vi.fn() };
    renderRows([logEntry({ request_id: "req-key", metadata: { user_api_key: "sk-hash-9" } })], deps);

    await user.click(screen.getByText("sk-hash-9"));
    expect(deps.onKeyHashClick).toHaveBeenCalledWith("sk-hash-9");
  });

  it("reports the clicked row from the session cell, so two rows sharing a session id stay distinguishable", async () => {
    const user = userEvent.setup();
    const deps = { onKeyHashClick: vi.fn(), onSessionClick: vi.fn() };
    renderRows(
      [
        logEntry({ request_id: "req-key-a", session_id: "sess-42", api_key: "key-a" }),
        logEntry({ request_id: "req-key-b", session_id: "sess-42", api_key: "key-b" }),
      ],
      deps,
    );

    await user.click(screen.getAllByText("sess-42")[1]);
    expect(deps.onSessionClick).toHaveBeenCalledWith(expect.objectContaining({ request_id: "req-key-b" }));
  });
});

describe("sortable headers", () => {
  it("exposes sort controls only for the backend-sortable fields", () => {
    renderRows([logEntry({})]);

    for (const field of ["startTime", "spend", "request_duration_ms", "ttft_ms", "model", "total_tokens"]) {
      expect(screen.getByTestId(`sort-trigger-${field}`)).toBeInTheDocument();
    }
    for (const field of ["request_id", "session_id", "status", "type", "end_user"]) {
      expect(screen.queryByTestId(`sort-trigger-${field}`)).not.toBeInTheDocument();
    }
  });
});

describe("TTFT column", () => {
  it("renders '-' when the completion start equals the end time, since TTFT is meaningless there", () => {
    renderRows([
      logEntry({
        request_id: "req-nonstream",
        endTime: "2026-07-07T09:50:14Z",
        completionStartTime: "2026-07-07T09:50:14Z",
      }),
    ]);

    expect(screen.queryByText("1.00")).not.toBeInTheDocument();
  });

  it("renders seconds when streaming produced a real first token", () => {
    renderRows([
      logEntry({
        request_id: "req-stream",
        startTime: "2026-07-07T09:50:13Z",
        endTime: "2026-07-07T09:50:16Z",
        completionStartTime: "2026-07-07T09:50:14Z",
      }),
    ]);

    expect(screen.getByText("1.00")).toBeInTheDocument();
  });
});

describe("Request outcome", () => {
  it("shows a failed agent outcome even when metadata has no status", () => {
    renderRows([logEntry({ call_type: "asend_message", status: "failure", session_total_count: 4 })]);
    expect(screen.getByText("Failure")).toBeInTheDocument();
    expect(screen.queryByText("Success")).not.toBeInTheDocument();
  });

  it("prefers the recorded outcome over stale metadata", () => {
    renderRows([logEntry({ status: "success", metadata: { status: "failure" } })]);
    expect(screen.getByText("Success")).toBeInTheDocument();
    expect(screen.queryByText("Failure")).not.toBeInTheDocument();
  });
});
