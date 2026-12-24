import { beforeEach, describe, expect, it, vi } from "vitest";
import { screen } from "@testing-library/react";

import * as networking from "@/components/networking";

import { renderWithProviders, testQueryClient } from "../../../../tests/test-utils";
import { AccessCard } from "./AccessCard";
import { keyAccess } from "./keyOverviewSections";

vi.mock("@/components/networking");
const accessGroupsQuery = vi.hoisted(() => ({ data: undefined as unknown }));
vi.mock("@/app/(dashboard)/hooks/accessGroups/useAccessGroups", () => ({
  useAccessGroups: () => accessGroupsQuery,
}));
vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({ accessToken: "test-token" }),
}));

const renderAccessCard = (
  mcpToolPermissions: Record<string, string[]> | null,
  otherGrants: { mcp_toolsets?: string[]; mcp_access_groups?: string[] } = {},
  accessGroupIds: string[] = [],
) =>
  renderWithProviders(
    <AccessCard
      models={[]}
      team={null}
      access={keyAccess({ mcp_servers: ["server-1"], mcp_tool_permissions: mcpToolPermissions, ...otherGrants })}
      accessGroupScope={{ groupIds: accessGroupIds, teamId: "team-1", keyToken: "key-hash" }}
      accessGroupNames={undefined}
    />,
  );

describe("AccessCard MCP servers", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    testQueryClient.clear();
    vi.mocked(networking.fetchMCPServers).mockResolvedValue([
      { server_id: "server-1", server_name: "notes", alias: "notes" },
    ]);
    vi.mocked(networking.fetchMCPToolsets).mockResolvedValue([]);
    accessGroupsQuery.data = undefined;
  });

  it("marks a server whose tool list is explicitly empty as allowing no tools", async () => {
    renderAccessCard({ "server-1": [] });

    expect(await screen.findByText("notes, no tools allowed")).toBeInTheDocument();
  });

  it("does not claim no tools are allowed when a toolset on the key grants tools on the server", async () => {
    vi.mocked(networking.fetchMCPToolsets).mockResolvedValue([
      { toolset_id: "toolset-1", toolset_name: "readers", tools: [{ server_id: "server-1", tool_name: "list_notes" }] },
    ]);
    renderAccessCard({ "server-1": [] }, { mcp_toolsets: ["toolset-1"] });

    expect(await screen.findByText("Toolsets readers")).toBeInTheDocument();
    expect(screen.getByText("notes, 0 tools")).toBeInTheDocument();
    expect(screen.queryByText(/no tools allowed/)).not.toBeInTheDocument();
  });

  it("does not claim no tools are allowed when an access group the key owns grants tools on the server", async () => {
    accessGroupsQuery.data = [
      {
        access_group_id: "group-1",
        access_mcp_server_ids: ["server-1"],
        mcp_tool_permissions: { "server-1": ["list_notes"] },
        assigned_team_ids: [],
        assigned_key_ids: ["key-hash"],
      },
    ];
    renderAccessCard({ "server-1": [] }, {}, ["group-1"]);

    expect(await screen.findByText("notes, 0 tools")).toBeInTheDocument();
    expect(screen.queryByText(/no tools allowed/)).not.toBeInTheDocument();
  });

  it("still marks the server as allowing no tools when the key's access group is owned by someone else", async () => {
    accessGroupsQuery.data = [
      {
        access_group_id: "group-1",
        access_mcp_server_ids: ["server-1"],
        mcp_tool_permissions: null,
        assigned_team_ids: ["team-2"],
        assigned_key_ids: [],
      },
    ];
    renderAccessCard({ "server-1": [] }, {}, ["group-1"]);

    expect(await screen.findByText("notes, no tools allowed")).toBeInTheDocument();
  });

  it.each([
    ["a toolset that only covers another server", { mcp_toolsets: ["toolset-1"] }],
    ["an access group tag", { mcp_access_groups: ["group-1"] }],
  ])("still marks the server as allowing no tools when the key also has %s", async (_case, otherGrants) => {
    vi.mocked(networking.fetchMCPToolsets).mockResolvedValue([
      { toolset_id: "toolset-1", toolset_name: "readers", tools: [{ server_id: "server-2", tool_name: "list_notes" }] },
    ]);
    renderAccessCard({ "server-1": [] }, otherGrants);

    expect(await screen.findByText("notes, no tools allowed")).toBeInTheDocument();
  });

  it("shows a server with no tool list as a plain unrestricted badge", async () => {
    renderAccessCard(null);

    expect(await screen.findByText("notes")).toBeInTheDocument();
    expect(screen.queryByText(/no tools allowed/)).not.toBeInTheDocument();
  });

  it("shows the tool count for a server restricted to some tools", async () => {
    renderAccessCard({ "server-1": ["list_notes", "create_note"] });

    expect(await screen.findByText("notes, 2 tools")).toBeInTheDocument();
  });
});
