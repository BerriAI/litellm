import { beforeEach, describe, expect, it, vi } from "vitest";
import { screen } from "@testing-library/react";

import * as networking from "@/components/networking";

import { renderWithProviders, testQueryClient } from "../../../../tests/test-utils";
import { AccessCard } from "./AccessCard";
import { keyAccess } from "./keyOverviewSections";

vi.mock("@/components/networking");
vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({ accessToken: "test-token" }),
}));

const renderAccessCard = (
  mcpToolPermissions: Record<string, string[]> | null,
  otherGrants: { mcp_toolsets?: string[]; mcp_access_groups?: string[] } = {},
) =>
  renderWithProviders(
    <AccessCard
      models={[]}
      team={null}
      access={keyAccess({ mcp_servers: ["server-1"], mcp_tool_permissions: mcpToolPermissions, ...otherGrants })}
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
  });

  it("marks a server whose tool list is explicitly empty as allowing no tools", async () => {
    renderAccessCard({ "server-1": [] });

    expect(await screen.findByText("notes, no tools allowed")).toBeInTheDocument();
  });

  it.each([
    ["a toolset", { mcp_toolsets: ["toolset-1"] }],
    ["an access group", { mcp_access_groups: ["group-1"] }],
  ])("does not claim no tools are allowed when %s can still grant tools on the server", async (_case, otherGrants) => {
    renderAccessCard({ "server-1": [] }, otherGrants);

    expect(await screen.findByText("notes, 0 tools")).toBeInTheDocument();
    expect(screen.queryByText(/no tools allowed/)).not.toBeInTheDocument();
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
