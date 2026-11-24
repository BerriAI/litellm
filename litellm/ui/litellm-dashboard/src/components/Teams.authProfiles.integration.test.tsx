import { act, fireEvent, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders, testQueryClient } from "../../tests/test-utils";
import {
  fetchMCPAccessGroups,
  fetchMCPServers,
  fetchMCPToolsets,
  getDefaultTeamSettings,
  getGuardrailsList,
  getPoliciesList,
  teamCreateCall,
} from "./networking";
import Teams from "./Teams";

const session = vi.hoisted(() => ({ userRole: "Admin" }));

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({
    token: "test-token",
    accessToken: "test-token",
    userId: "user-123",
    userEmail: "user@example.com",
    userRole: session.userRole,
    premiumUser: false,
    disabledPersonalKeyCreation: null,
    showSSOBanner: false,
  }),
}));

vi.mock("@/app/(dashboard)/hooks/accessGroups/useAccessGroups", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/app/(dashboard)/hooks/accessGroups/useAccessGroups")>()),
  useAccessGroups: () => ({ data: [], isLoading: false, isError: false }),
}));

vi.mock("./networking", async (importOriginal) => {
  const actual = await importOriginal<typeof import("./networking")>();
  return {
    ...actual,
    teamCreateCall: vi.fn(),
    fetchMCPServers: vi.fn(),
    fetchMCPToolsets: vi.fn(),
    fetchMCPAccessGroups: vi.fn(),
    getGuardrailsList: vi.fn(),
    getPoliciesList: vi.fn(),
    getDefaultTeamSettings: vi.fn(),
  };
});

const deployServer = {
  server_id: "srv-1",
  server_name: "deploy",
  additional_auth: [{ id: "deploy-bots", auth_type: "api_key" }],
};
const deployOps = {
  toolset_id: "deploy-ops",
  toolset_name: "deploy-ops",
  tools: [{ server_id: "srv-1", tool_name: "ship" }],
};

const openCreateModal = async () => {
  renderWithProviders(<Teams accessToken="test-token" userID="user-123" userRole={session.userRole} />);
  act(() => {
    fireEvent.click(screen.getAllByRole("button", { name: /create team/i })[0]);
  });
  expect(await screen.findByLabelText(/team name/i)).toBeInTheDocument();
};

const openMcpSection = async () => {
  fireEvent.click(await screen.findByText("MCP Settings"));
  await screen.findByRole("combobox", { name: /Select MCP servers or access groups/i });
};

const submit = async () => {
  fireEvent.change(screen.getByLabelText(/team name/i), { target: { value: "Closed Sections Team" } });
  const buttons = screen.getAllByRole("button", { name: /create team/i });
  fireEvent.click(buttons[buttons.length - 1]);
  await waitFor(() => expect(teamCreateCall).toHaveBeenCalled());
  return vi.mocked(teamCreateCall).mock.calls[0][1] as Record<string, unknown>;
};

const select = async (option: RegExp) => {
  await userEvent.click(await screen.findByRole("combobox", { name: /Select MCP servers or access groups/i }));
  await userEvent.click(await screen.findByRole("option", { name: option }));
  await userEvent.keyboard("{Escape}");
};

const chooseDeployProfile = async () => {
  await userEvent.click(await screen.findByLabelText("deploy"));
  await userEvent.click(await screen.findByRole("option", { name: "deploy-bots" }));
};

describe("Teams create form auth profiles", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    testQueryClient.clear();
    session.userRole = "Admin";
    vi.mocked(teamCreateCall).mockResolvedValue({ team_id: "team-1" });
    vi.mocked(fetchMCPServers).mockResolvedValue([deployServer] as never);
    vi.mocked(fetchMCPToolsets).mockResolvedValue([deployOps] as never);
    vi.mocked(fetchMCPAccessGroups).mockResolvedValue([]);
    vi.mocked(getGuardrailsList).mockResolvedValue({ guardrails: [] });
    vi.mocked(getPoliciesList).mockResolvedValue({ policies: [] });
    vi.mocked(getDefaultTeamSettings).mockResolvedValue({ values: {} });
  });

  it("sends no grant key when the picker is left alone", async () => {
    await openCreateModal();
    await openMcpSection();
    await select(/deploy \(srv-1\)/);

    const payload = await submit();

    expect(payload.object_permission).toStrictEqual({ mcp_servers: ["srv-1"] });
  });

  it.each([
    { name: "a directly selected server", option: /deploy \(srv-1\)/, expected: { mcp_servers: ["srv-1"] } },
    { name: "a server reached through a toolset", option: /deploy-ops/, expected: { mcp_toolsets: ["deploy-ops"] } },
  ])("sends the profile chosen for $name in object_permission", async ({ option, expected }) => {
    await openCreateModal();
    await openMcpSection();
    expect(screen.queryByLabelText("deploy")).not.toBeInTheDocument();
    await select(option);
    await chooseDeployProfile();

    const payload = await submit();

    expect(payload.object_permission).toStrictEqual({ ...expected, mcp_auth_profiles: { "srv-1": "deploy-bots" } });
    expect(payload).not.toHaveProperty("mcp_auth_profiles");
  });

  it("offers servers that are open to every key", async () => {
    vi.mocked(fetchMCPServers).mockResolvedValue([{ ...deployServer, allow_all_keys: true }] as never);
    await openCreateModal();
    await openMcpSection();

    expect(await screen.findByLabelText("deploy")).toBeInTheDocument();
  });

  it("gives a server still awaiting review no picker row", async () => {
    vi.mocked(fetchMCPServers).mockResolvedValue([{ ...deployServer, approval_status: "pending_review" }] as never);
    await openCreateModal();
    await openMcpSection();
    await select(/deploy \(srv-1\)/);

    expect(screen.queryByLabelText("deploy")).not.toBeInTheDocument();
    expect(screen.queryByText("Auth profile per server")).not.toBeInTheDocument();
  });
});
