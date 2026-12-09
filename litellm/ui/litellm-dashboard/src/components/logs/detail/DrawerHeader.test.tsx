import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import { render } from "../../../../tests/test-utils";
import type { LogEntry } from "../types";
import { DrawerHeader } from "./DrawerHeader";
import { copyToClipboard } from "@/utils/dataUtils";

vi.mock("@/utils/dataUtils", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/utils/dataUtils")>()),
  copyToClipboard: vi.fn(),
}));

const logEntry = (overrides: Partial<LogEntry>): LogEntry =>
  ({
    request_id: "170d64ea-69f0-431a-be72-332f8f78c18a",
    api_key: "key-1",
    team_id: "team-1",
    model: "gpt-4o",
    model_id: "model-1",
    custom_llm_provider: "openai",
    call_type: "acompletion",
    spend: 0.01,
    total_tokens: 10,
    prompt_tokens: 5,
    completion_tokens: 5,
    startTime: "2026-07-07T09:50:13Z",
    endTime: "2026-07-07T09:50:14Z",
    cache_hit: "false",
    messages: [],
    response: {},
    ...overrides,
  }) as LogEntry;

const header = (log: LogEntry, isSidebarCollapsed: boolean) => (
  <DrawerHeader
    log={log}
    onClose={vi.fn()}
    onPrevious={vi.fn()}
    onNext={vi.fn()}
    isSidebarCollapsed={isSidebarCollapsed}
    onToggleSidebar={vi.fn()}
    statusLabel="Failure"
    statusColor="error"
    environment="default"
  />
);

const renderHeader = (log: LogEntry, isSidebarCollapsed: boolean) => render(header(log, isSidebarCollapsed));

const expandToggle = () => screen.getByLabelText("Expand trace sidebar");

describe("DrawerHeader sidebar toggle", () => {
  it("keeps the summary current when the selected request changes", () => {
    const { rerender } = renderHeader(logEntry({ spend: 0.002, request_duration_ms: 1000 }), false);

    expect(screen.getByText("$0.00200000")).toBeVisible();
    expect(screen.getByText("1.000 s")).toBeVisible();

    rerender(header(logEntry({ spend: 0.003, request_duration_ms: 2000, total_tokens: 20 }), false));

    expect(screen.getByText("$0.00300000")).toBeVisible();
    expect(screen.getByText("2.000 s")).toBeVisible();
    expect(screen.getByText("20 (5 prompt tokens + 5 completion tokens)")).toBeVisible();
    expect(screen.queryByText("$0.00200000")).not.toBeInTheDocument();
  });

  it("stays out of the header while the sidebar owns it", () => {
    renderHeader(logEntry({}), false);

    expect(screen.queryByLabelText("Expand trace sidebar")).not.toBeInTheDocument();
    expect(screen.queryByLabelText("Collapse trace sidebar")).not.toBeInTheDocument();
  });

  it("shares the model row once the sidebar is collapsed", () => {
    renderHeader(logEntry({}), true);

    const row = expandToggle().parentElement as HTMLElement;
    expect(within(row).getByText("gpt-4o")).toBeInTheDocument();
  });

  it("shows the x-litellm-call-id with its own copy button when it differs from the request id", () => {
    renderHeader(logEntry({ request_id: "chatcmpl-h", litellm_call_id: "call-h" }), false);

    expect(screen.getByText("chatcmpl-h")).toBeInTheDocument();
    expect(screen.getByText("call-h")).toBeInTheDocument();
    expect(screen.getByText("x-litellm-call-id:")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Copy Request ID" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Copy x-litellm-call-id" })).toBeInTheDocument();
  });

  it("omits the x-litellm-call-id line and button when the ids match", () => {
    renderHeader(logEntry({ request_id: "same-h", litellm_call_id: "same-h" }), false);

    expect(screen.queryByText("x-litellm-call-id:")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Copy x-litellm-call-id" })).not.toBeInTheDocument();
  });

  it("falls back to the request id row when the log names no model", () => {
    renderHeader(logEntry({ model: "", custom_llm_provider: "" }), true);

    const row = expandToggle().parentElement as HTMLElement;
    expect(within(row).getByText("170d64ea-69f0-431a-be72-332f8f78c18a")).toBeInTheDocument();
  });
});

describe("DrawerHeader copying", () => {
  it.each([true, false])("confirms both ids only when copying succeeds (%s)", async (success) => {
    const user = userEvent.setup();
    Object.defineProperty(navigator, "clipboard", { value: undefined, configurable: true });
    vi.mocked(copyToClipboard).mockReset().mockResolvedValue(success);
    renderHeader(logEntry({ request_id: "request-copy", litellm_call_id: "call-copy" }), false);

    const requestButton = screen.getByRole("button", { name: "Copy Request ID" });
    const callButton = screen.getByRole("button", { name: "Copy x-litellm-call-id" });
    await user.click(requestButton);
    await user.click(callButton);

    expect(copyToClipboard).toHaveBeenNthCalledWith(1, "request-copy");
    expect(copyToClipboard).toHaveBeenNthCalledWith(2, "call-copy");
    expect(requestButton).toHaveAccessibleName(success ? "Copied!" : "Copy Request ID");
    expect(callButton).toHaveAccessibleName(success ? "Copied!" : "Copy x-litellm-call-id");
  });
});
