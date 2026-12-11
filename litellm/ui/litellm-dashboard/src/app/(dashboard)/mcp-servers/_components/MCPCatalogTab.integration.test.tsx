import { beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, renderWithProviders, screen, testQueryClient, waitFor, within } from "@/../tests/test-utils";
import {
  createMCPAccessRequest,
  fetchMCPCatalog,
  teamListCall,
  type MCPCatalogResponse,
} from "@/components/networking";
import { MCPCatalogTab } from "./MCPCatalogTab";

vi.mock("@/components/networking", () => ({
  createMCPAccessRequest: vi.fn(),
  fetchMCPCatalog: vi.fn(),
  teamListCall: vi.fn(),
}));

const catalog: MCPCatalogResponse = {
  team_id: null,
  total: 1,
  servers: [
    {
      server_id: "lookup",
      server_name: "Document Lookup",
      alias: "docs",
      description: "Search internal documents",
      owner: "catalog-owner",
      tool_names: ["search", "retrieve"],
      transport: "http",
      auth_type: "oauth2",
      access_status: "not_granted",
      pending_request_id: null,
      personal_request_pending: false,
      pending_request_team_ids: [],
    },
  ],
};

describe("MCPCatalogTab", () => {
  beforeEach(() => {
    testQueryClient.clear();
    vi.resetAllMocks();
    vi.mocked(fetchMCPCatalog).mockResolvedValue(catalog);
    vi.mocked(teamListCall).mockResolvedValue([]);
  });

  it("shows the unfiltered catalog and submits a personal access request", async () => {
    renderWithProviders(<MCPCatalogTab accessToken="personal-session" userId="developer" isProxyAdmin={false} />);
    expect(await screen.findByRole("heading", { name: "Document Lookup" })).toBeInTheDocument();
    expect(screen.getByText("Search internal documents")).toBeInTheDocument();
    expect(screen.getByText("catalog-owner")).toBeInTheDocument();
    expect(screen.getByText("retrieve")).toBeInTheDocument();
    expect(screen.getByText("Not Granted")).toBeInTheDocument();
    expect(screen.getByRole("combobox", { name: "Filter by team" })).toHaveDisplayValue("All (My access + teams)");
    expect(fetchMCPCatalog).toHaveBeenCalledWith("personal-session", { search: undefined, only_ungranted: false });
    fireEvent.click(screen.getByRole("button", { name: "Request Access" }));
    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByText("Request access to Document Lookup.")).toBeInTheDocument();
    expect(within(dialog).queryByRole("combobox", { name: "Request for" })).not.toBeInTheDocument();
    fireEvent.change(within(dialog).getByLabelText("Reason (optional)"), { target: { value: "Need document lookup" } });
    vi.mocked(fetchMCPCatalog).mockResolvedValue({
      ...catalog,
      servers: [
        {
          ...catalog.servers[0],
          access_status: "pending",
          pending_request_id: "pending-request",
          personal_request_pending: true,
        },
      ],
    });
    fireEvent.click(within(dialog).getByRole("button", { name: "Send Request" }));
    expect(await screen.findByText("Pending Approval")).toBeInTheDocument();
    expect(createMCPAccessRequest).toHaveBeenCalledWith("personal-session", {
      server_id: "lookup",
      team_id: undefined,
      reason: "Need document lookup",
    });
    expect(screen.queryByRole("button", { name: "Request Access" })).not.toBeInTheDocument();
  });

  it("lets a developer request personal access while their team's request is pending", async () => {
    vi.mocked(fetchMCPCatalog).mockResolvedValue({
      ...catalog,
      servers: [
        {
          ...catalog.servers[0],
          access_status: "pending",
          pending_request_id: "pending-team-request",
          personal_request_pending: false,
          pending_request_team_ids: ["platform"],
        },
      ],
    });
    renderWithProviders(<MCPCatalogTab accessToken="personal-session" userId="developer" isProxyAdmin={false} />);
    expect(await screen.findByText("Pending Approval")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Request Access" }));
    const dialog = await screen.findByRole("dialog");
    fireEvent.click(within(dialog).getByRole("button", { name: "Send Request" }));
    await waitFor(() =>
      expect(createMCPAccessRequest).toHaveBeenCalledWith("personal-session", {
        server_id: "lookup",
        team_id: undefined,
        reason: undefined,
      }),
    );
  });

  it("offers only teams without pending requests when a personal request is pending", async () => {
    vi.mocked(teamListCall).mockResolvedValue([
      { team_id: "platform", team_alias: "Platform", admins: ["developer"] },
      { team_id: "other", team_alias: "Other", admins: ["developer"] },
    ]);
    vi.mocked(fetchMCPCatalog).mockResolvedValue({
      ...catalog,
      servers: [
        {
          ...catalog.servers[0],
          access_status: "pending",
          personal_request_pending: true,
          pending_request_team_ids: ["platform"],
        },
      ],
    });
    renderWithProviders(<MCPCatalogTab accessToken="team-session" userId="developer" isProxyAdmin={false} />);
    fireEvent.click(await screen.findByRole("button", { name: "Request Access" }));
    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByRole("combobox", { name: "Request for" })).toHaveDisplayValue("Other");
    expect(within(dialog).queryByRole("option", { name: "Myself" })).not.toBeInTheDocument();
    expect(within(dialog).queryByRole("option", { name: "Platform" })).not.toBeInTheDocument();
  });

  it("filters by any visible team and preselects only administered teams for requests", async () => {
    vi.mocked(teamListCall).mockResolvedValue([
      { team_id: "platform", team_alias: "Platform", members_with_roles: [{ user_id: "developer", role: "admin" }] },
      { team_id: "other", team_alias: "Other", members_with_roles: [{ user_id: "developer", role: "user" }] },
    ]);
    renderWithProviders(<MCPCatalogTab accessToken="team-session" userId="developer" isProxyAdmin={false} />);
    expect(await screen.findByRole("option", { name: "Platform" })).toBeInTheDocument();
    expect(screen.getByRole("option", { name: "Other" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Request Access" }));
    const defaultDialog = await screen.findByRole("dialog");
    expect(within(defaultDialog).getByRole("combobox", { name: "Request for" })).toHaveDisplayValue("Myself");
    fireEvent.click(within(defaultDialog).getByRole("button", { name: "Cancel" }));
    fireEvent.change(screen.getByRole("combobox", { name: "Filter by team" }), { target: { value: "platform" } });
    await waitFor(() =>
      expect(fetchMCPCatalog).toHaveBeenCalledWith("team-session", expect.objectContaining({ team_id: "platform" })),
    );
    fireEvent.click(await screen.findByRole("button", { name: "Request Access" }));
    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByRole("combobox", { name: "Request for" })).toHaveDisplayValue("Platform");
    expect(within(dialog).queryByRole("option", { name: "Other" })).not.toBeInTheDocument();
    fireEvent.click(within(dialog).getByRole("button", { name: "Send Request" }));
    await waitFor(() =>
      expect(createMCPAccessRequest).toHaveBeenCalledWith("team-session", {
        server_id: "lookup",
        team_id: "platform",
        reason: undefined,
      }),
    );
  });
});
