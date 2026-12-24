import { beforeEach, describe, expect, it, vi } from "vitest";
import { act, fireEvent, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { renderWithProviders } from "../../../../../tests/test-utils";
import { createMCPServer, testMCPToolsListRequest } from "@/components/networking";
import { ApiError } from "@/lib/http/client";
import { toast } from "@/lib/toast";
import CreateMCPServer from "./CreateMCPServer";
import { groupsForNewServer } from "./mcpAccess";
import { selectOption } from "./testUtils";

vi.mock("@/components/networking", () => ({
  createMCPServer: vi.fn(),
  registerMCPServer: vi.fn(),
  getProxyBaseUrl: vi.fn().mockReturnValue("http://localhost:4000"),
  testMCPToolsListRequest: vi.fn().mockResolvedValue({ tools: [], error: null }),
}));

vi.mock("@/lib/toast", () => ({ toast: { success: vi.fn(), fromError: vi.fn() } }));

const modal = (access: { addsByRole: boolean; canAddServer: boolean }) => (
  <CreateMCPServer
    userRole="Internal User"
    addsDirectly={access.canAddServer}
    editable={groupsForNewServer(access)}
    accessToken="access-token"
    onCreateSuccess={vi.fn()}
    isModalVisible
    setModalVisible={vi.fn()}
    availableAccessGroups={[]}
  />
);

const sharingControls = () => [
  screen.getByRole("switch", { name: /all litellm keys/i }),
  screen.getByPlaceholderText("Select existing groups or type to create new ones"),
  screen.getByPlaceholderText("Enter header names (e.g., Authorization, X-Custom-Header)"),
];

const locked = (control: HTMLElement) =>
  control.matches(":disabled") || control.getAttribute("aria-disabled") === "true";

beforeEach(() => vi.clearAllMocks());

describe("CreateMCPServer for a role", () => {
  it.each([
    { isFullAdmin: false, name: "locks what no role may set on a new server" },
    { isFullAdmin: true, name: "leaves every choice to a proxy admin" },
  ])("$name", async ({ isFullAdmin }) => {
    renderWithProviders(modal({ addsByRole: !isFullAdmin, canAddServer: true }));

    expect(screen.getByRole("heading", { name: "Add New MCP Server" })).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: /Permission Management/ }));
    sharingControls().forEach((control) => expect(locked(control)).toBe(!isFullAdmin));
    expect(locked(screen.getByRole("switch", { name: /internal network only/i }))).toBe(false);
  });

  it("asks for a review from someone who may not add", () => {
    renderWithProviders(modal({ addsByRole: false, canAddServer: false }));

    expect(screen.getByRole("heading", { name: /review/i })).toBeInTheDocument();
  });

  it("says what to do next when the server refuses the add", async () => {
    const refusal = "Only a proxy admin can do this. No role includes it.";
    vi.mocked(createMCPServer).mockRejectedValue(new ApiError(refusal, 403, { detail: { error: refusal } }));
    renderWithProviders(modal({ addsByRole: true, canAddServer: true }));

    await selectOption("Transport Type", "Streamable HTTP");
    fireEvent.change(screen.getAllByRole("textbox")[0], { target: { value: "tides" } });
    fireEvent.change(await screen.findByPlaceholderText("https://your-mcp-server.com"), {
      target: { value: "https://example.com/mcp" },
    });
    await selectOption("Authentication", "None");
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Add MCP Server" }));
    });

    await waitFor(() => expect(toast.fromError).toHaveBeenCalled());
    const [message, options] = vi.mocked(toast.fromError).mock.calls[0];
    expect(message).toContain(refusal);
    expect(options?.description).toContain("Try another name, or ask a proxy admin to add this server.");
  });

  it.each([
    { isFullAdmin: false, sends: false, name: "leaves what was typed for OAuth out of a role's test" },
    { isFullAdmin: true, sends: true, name: "keeps a proxy admin's test as it was" },
  ])("$name after a change of sign-in type", async ({ isFullAdmin, sends }) => {
    renderWithProviders(modal({ addsByRole: !isFullAdmin, canAddServer: true }));

    await selectOption("Transport Type", "Streamable HTTP");
    fireEvent.change(await screen.findByPlaceholderText("https://your-mcp-server.com"), {
      target: { value: "https://example.com/mcp" },
    });
    await selectOption("Authentication", "OAuth");
    const typed: readonly [string, string][] = [
      ["Enter client ID", "client-1"],
      ["Enter client secret", "stub-value"],
      ["https://example.com/oauth/token", "https://example.com/token"],
    ];
    typed.forEach(([placeholder, value]) =>
      fireEvent.change(screen.getByPlaceholderText(placeholder), { target: { value } }),
    );
    await selectOption("Authentication", "None");

    await waitFor(() => expect(testMCPToolsListRequest).toHaveBeenCalled());
    const [, config] = vi.mocked(testMCPToolsListRequest).mock.calls.at(-1)!;
    expect("credentials" in config).toBe(sends);
    expect(config.token_url !== undefined).toBe(sends);
  });

  it.each([
    { isFullAdmin: false, after: 2, asks: 0 },
    { isFullAdmin: true, after: 0, asks: 2 },
  ])(
    "says when tools of an OAuth server can be loaded to a proxy admin: $isFullAdmin",
    async ({ isFullAdmin, after, asks }) => {
      renderWithProviders(modal({ addsByRole: !isFullAdmin, canAddServer: true }));

      await selectOption("Transport Type", "Streamable HTTP");
      fireEvent.change(await screen.findByPlaceholderText("https://your-mcp-server.com"), {
        target: { value: "https://example.com/mcp" },
      });
      await selectOption("Authentication", "OAuth");

      const later = await screen.findAllByText(/before the server is saved|Complete required fields/);
      expect(later).toHaveLength(2);
      expect(screen.queryAllByText("Tools can't be loaded before the server is saved")).toHaveLength(after);
      expect(screen.queryAllByText(/Complete required fields/)).toHaveLength(asks);
    },
  );

  it.each([
    { isFullAdmin: false, notices: 1 },
    { isFullAdmin: true, notices: 0 },
  ])("says which settings are read only when the adder is a proxy admin: $isFullAdmin", ({ isFullAdmin, notices }) => {
    renderWithProviders(modal({ addsByRole: !isFullAdmin, canAddServer: true }));

    expect(screen.queryAllByText(/Your roles cover some of these settings/)).toHaveLength(notices);
  });
});
