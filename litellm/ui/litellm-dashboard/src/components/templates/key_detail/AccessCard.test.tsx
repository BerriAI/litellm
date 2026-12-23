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

const renderAccessCard = (mcpToolPermissions: Record<string, string[]> | null) =>
  renderWithProviders(
    <AccessCard
      models={[]}
      team={null}
      access={keyAccess({ mcp_servers: ["server-1"], mcp_tool_permissions: mcpToolPermissions })}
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
