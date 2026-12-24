import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import MCPServerPermissions from "./MCPServerPermissions";
import * as networking from "../networking";
import { ALL_PROXY_MCP_SERVERS_SENTINEL, NO_MCP_SERVERS_SENTINEL } from "../mcp_tools/constants";

vi.mock("../networking");

describe("MCPServerPermissions", () => {
  const mockAccessToken = "test-token";
  const mockServerId1 = "3e64bed6-57e1-4247-ad5a-4b1a47ae6583";
  const mockServerId2 = "server-456";
  const mockServerName1 = "DW_MCP";
  const mockServerName2 = "Test Server";

  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("should display MCP servers with their aliases and IDs", async () => {
    /**
     * Tests that MCP servers are displayed with their correct aliases and truncated IDs.
     * This verifies the basic rendering of server information.
     */
    const mockServers = [
      {
        server_id: mockServerId1,
        server_name: mockServerName1,
        alias: mockServerName1,
      },
      {
        server_id: mockServerId2,
        server_name: mockServerName2,
        alias: mockServerName2,
      },
    ];

    vi.mocked(networking.fetchMCPServers).mockResolvedValue(mockServers);

    render(
      <MCPServerPermissions
        mcpServers={[mockServerId1, mockServerId2]}
        mcpAccessGroups={[]}
        mcpToolPermissions={{}}
        accessToken={mockAccessToken}
      />,
    );

    // Wait for servers to load and display
    await waitFor(() => {
      expect(screen.getByText(/DW_MCP/)).toBeInTheDocument();
    });

    await waitFor(() => {
      expect(screen.getByText(/Test Server/)).toBeInTheDocument();
    });

    // Verify the count badge shows correct number
    expect(screen.getByText("2")).toBeInTheDocument();

    // Verify API was called
    expect(networking.fetchMCPServers).toHaveBeenCalledWith(mockAccessToken);
  });

  it("should display expandable tool permissions for servers when they exist", async () => {
    /**
     * Tests that tool permissions can be expanded/collapsed by clicking the server row
     * and that the tool count is displayed correctly.
     */
    const mockServers = [
      {
        server_id: mockServerId1,
        server_name: mockServerName1,
        alias: mockServerName1,
      },
    ];

    const mockToolPermissions = {
      [mockServerId1]: ["read_wiki_structure", "read_wiki_contents", "ask_question"],
    };

    vi.mocked(networking.fetchMCPServers).mockResolvedValue(mockServers);

    render(
      <MCPServerPermissions
        mcpServers={[mockServerId1]}
        mcpAccessGroups={[]}
        mcpToolPermissions={mockToolPermissions}
        accessToken={mockAccessToken}
      />,
    );

    // Wait for server to load
    await waitFor(() => {
      expect(screen.getByText(/DW_MCP/)).toBeInTheDocument();
    });

    // Verify tool count is shown
    expect(screen.getByText("3")).toBeInTheDocument();
    expect(screen.getByText("tools")).toBeInTheDocument();

    // Tools should NOT be visible initially (collapsed state)
    expect(screen.queryByText("read_wiki_structure")).not.toBeInTheDocument();
    expect(screen.queryByText("read_wiki_contents")).not.toBeInTheDocument();
    expect(screen.queryByText("ask_question")).not.toBeInTheDocument();

    // Click the server row to expand
    await userEvent.click(screen.getByText(/DW_MCP/));

    // Now tools should be visible
    await waitFor(() => {
      expect(screen.getByText("read_wiki_structure")).toBeInTheDocument();
      expect(screen.getByText("read_wiki_contents")).toBeInTheDocument();
      expect(screen.getByText("ask_question")).toBeInTheDocument();
    });

    // Click the server row again to collapse
    await userEvent.click(screen.getByText(/DW_MCP/));

    // Tools should be hidden again
    await waitFor(() => {
      expect(screen.queryByText("read_wiki_structure")).not.toBeInTheDocument();
    });
  });

  it("should not display tool permissions section when no tools are configured", async () => {
    /**
     * Tests that the tool permissions section is not shown when
     * mcp_tool_permissions is empty or not provided for a server.
     */
    const mockServers = [
      {
        server_id: mockServerId1,
        server_name: mockServerName1,
        alias: mockServerName1,
      },
    ];

    vi.mocked(networking.fetchMCPServers).mockResolvedValue(mockServers);

    render(
      <MCPServerPermissions
        mcpServers={[mockServerId1]}
        mcpAccessGroups={[]}
        mcpToolPermissions={{}}
        accessToken={mockAccessToken}
      />,
    );

    // Wait for server to load
    await waitFor(() => {
      expect(screen.getByText(/DW_MCP/)).toBeInTheDocument();
    });

    // Verify no tool count is shown (since there are no tools)
    expect(screen.queryByText(/tool/)).not.toBeInTheDocument();
  });

  it("should show a server whose stored tool list is null as allowing no tools", async () => {
    vi.mocked(networking.fetchMCPServers).mockRejectedValue(new Error("catalog unavailable"));
    const storedPermissions = JSON.parse(JSON.stringify({ [mockServerId1]: null })) as Record<string, string[]>;

    render(
      <MCPServerPermissions
        mcpServers={[mockServerId1]}
        mcpAccessGroups={[]}
        mcpToolPermissions={storedPermissions}
        accessToken={mockAccessToken}
      />,
    );

    expect(await screen.findByText(mockServerId1)).toBeInTheDocument();
    expect(screen.getByText("0 tools (all denied)")).toBeInTheDocument();
  });

  it("should mark a server whose tool list is explicitly empty as denying every tool", async () => {
    vi.mocked(networking.fetchMCPServers).mockResolvedValue([
      { server_id: mockServerId1, server_name: mockServerName1, alias: mockServerName1 },
    ]);

    render(
      <MCPServerPermissions
        mcpServers={[mockServerId1]}
        mcpAccessGroups={[]}
        mcpToolPermissions={{ [mockServerId1]: [] }}
        accessToken={mockAccessToken}
      />,
    );

    expect(await screen.findByText(/DW_MCP/)).toBeInTheDocument();
    expect(screen.getByText("0 tools (all denied)")).toBeInTheDocument();
  });

  it.each([
    ["on that server", mockServerId1, "0 tools"],
    ["only on another server", mockServerId2, "0 tools (all denied)"],
  ])(
    "should label an empty tool list by whether a toolset grants tools %s",
    async (_case, toolsetServerId, expectedLabel) => {
      vi.mocked(networking.fetchMCPServers).mockResolvedValue([
        { server_id: mockServerId1, server_name: mockServerName1, alias: mockServerName1 },
      ]);
      vi.mocked(networking.fetchMCPToolsets).mockResolvedValue([
        {
          toolset_id: "toolset-1",
          toolset_name: "readers",
          tools: [{ server_id: toolsetServerId, tool_name: "list" }],
        },
      ]);

      render(
        <MCPServerPermissions
          mcpServers={[mockServerId1]}
          mcpAccessGroups={["group-1"]}
          mcpToolsets={["toolset-1"]}
          mcpToolPermissions={{ [mockServerId1]: [] }}
          accessToken={mockAccessToken}
        />,
      );

      expect(await screen.findByText("readers")).toBeInTheDocument();
      expect(screen.getByText(expectedLabel, { exact: true })).toBeInTheDocument();
    },
  );

  it("should not call a server all denied when an access group grants tools on it, or cannot be read", async () => {
    vi.mocked(networking.fetchMCPServers).mockResolvedValue([
      { server_id: mockServerId1, server_name: mockServerName1, alias: mockServerName1 },
    ]);
    const props = {
      mcpServers: [mockServerId1],
      mcpToolPermissions: { [mockServerId1]: [] },
      accessToken: mockAccessToken,
    };
    const group = {
      access_group_id: "group-1",
      access_mcp_server_ids: [mockServerId1],
      mcp_tool_permissions: { [mockServerId1]: ["list"] },
      assigned_team_ids: [],
      assigned_key_ids: [],
    };

    const { rerender } = render(<MCPServerPermissions {...props} toolGrantingAccessGroups={[group]} />);
    expect(await screen.findByText("0 tools", { exact: true })).toBeInTheDocument();

    rerender(<MCPServerPermissions {...props} toolGrantingAccessGroups={[]} />);
    expect(await screen.findByText("0 tools (all denied)")).toBeInTheDocument();

    rerender(<MCPServerPermissions {...props} toolGrantingAccessGroups={null} />);
    expect(await screen.findByText("0 tools", { exact: true })).toBeInTheDocument();
  });

  it("should follow the toolset selection when it changes after mount", async () => {
    vi.mocked(networking.fetchMCPServers).mockResolvedValue([
      { server_id: mockServerId1, server_name: mockServerName1, alias: mockServerName1 },
    ]);
    vi.mocked(networking.fetchMCPToolsets).mockResolvedValue([
      { toolset_id: "toolset-1", toolset_name: "readers", tools: [{ server_id: mockServerId1, tool_name: "list" }] },
      { toolset_id: "toolset-2", toolset_name: "others", tools: [{ server_id: mockServerId2, tool_name: "list" }] },
    ]);
    const props = {
      mcpServers: [mockServerId1],
      mcpToolPermissions: { [mockServerId1]: [] },
      accessToken: mockAccessToken,
    };

    const { rerender } = render(<MCPServerPermissions {...props} mcpToolsets={["toolset-1"]} />);
    expect(await screen.findByText("0 tools", { exact: true })).toBeInTheDocument();

    rerender(<MCPServerPermissions {...props} mcpToolsets={["toolset-2"]} />);
    expect(await screen.findByText("0 tools (all denied)")).toBeInTheDocument();

    rerender(<MCPServerPermissions {...props} mcpToolsets={[]} />);
    expect(await screen.findByText("0 tools (all denied)")).toBeInTheDocument();
  });

  it("should display access groups correctly", async () => {
    /**
     * Tests that access groups are displayed with the correct styling
     * and indicator badges.
     */
    const mockAccessGroups = ["production-group", "development-group"];

    vi.mocked(networking.fetchMCPAccessGroups).mockResolvedValue(mockAccessGroups);

    render(
      <MCPServerPermissions
        mcpServers={[]}
        mcpAccessGroups={mockAccessGroups}
        mcpToolPermissions={{}}
        accessToken={mockAccessToken}
      />,
    );

    // Wait for access groups to load
    await waitFor(() => {
      expect(screen.getByText("production-group")).toBeInTheDocument();
    });

    expect(screen.getByText("development-group")).toBeInTheDocument();
    expect(screen.getAllByText("Group")).toHaveLength(2);

    // Verify the count badge shows correct number
    expect(screen.getByText("2")).toBeInTheDocument();
  });

  it("should display both servers and access groups together", async () => {
    /**
     * Tests that both MCP servers and access groups can be displayed
     * simultaneously in the same component.
     */
    const mockServers = [
      {
        server_id: mockServerId1,
        server_name: mockServerName1,
        alias: mockServerName1,
      },
    ];

    const mockAccessGroups = ["production-group"];

    vi.mocked(networking.fetchMCPServers).mockResolvedValue(mockServers);
    vi.mocked(networking.fetchMCPAccessGroups).mockResolvedValue(mockAccessGroups);

    render(
      <MCPServerPermissions
        mcpServers={[mockServerId1]}
        mcpAccessGroups={mockAccessGroups}
        mcpToolPermissions={{}}
        accessToken={mockAccessToken}
      />,
    );

    // Wait for both to load
    await waitFor(() => {
      expect(screen.getByText(/DW_MCP/)).toBeInTheDocument();
    });

    await waitFor(() => {
      expect(screen.getByText("production-group")).toBeInTheDocument();
    });

    // Verify total count is 2 (1 server + 1 access group)
    expect(screen.getByText("2")).toBeInTheDocument();
  });

  it("should display empty state when no servers or access groups are configured", () => {
    /**
     * Tests that the empty state message is shown when there are no
     * MCP servers or access groups to display.
     */
    render(
      <MCPServerPermissions
        mcpServers={[]}
        mcpAccessGroups={[]}
        mcpToolPermissions={{}}
        accessToken={mockAccessToken}
      />,
    );

    // Verify empty state message
    expect(screen.getByText("No MCP servers, access groups, or toolsets configured")).toBeInTheDocument();

    // Verify count badge shows 0
    expect(screen.getByText("0")).toBeInTheDocument();
  });

  it("should handle multiple servers with different tool permissions", async () => {
    /**
     * Tests that multiple servers can each have their own tool permissions
     * displayed correctly without mixing them up.
     */
    const mockServers = [
      {
        server_id: mockServerId1,
        server_name: mockServerName1,
        alias: mockServerName1,
      },
      {
        server_id: mockServerId2,
        server_name: mockServerName2,
        alias: mockServerName2,
      },
    ];

    const mockToolPermissions = {
      [mockServerId1]: ["read_wiki_structure", "read_wiki_contents"],
      [mockServerId2]: ["ask_question"],
    };

    vi.mocked(networking.fetchMCPServers).mockResolvedValue(mockServers);

    render(
      <MCPServerPermissions
        mcpServers={[mockServerId1, mockServerId2]}
        mcpAccessGroups={[]}
        mcpToolPermissions={mockToolPermissions}
        accessToken={mockAccessToken}
      />,
    );

    // Wait for servers to load
    await waitFor(() => {
      expect(screen.getByText(/DW_MCP/)).toBeInTheDocument();
      expect(screen.getByText(/Test Server/)).toBeInTheDocument();
    });

    // Verify both servers show tool counts
    // Server 1 has 2 tools, Server 2 has 1 tool
    const toolCounts = screen.getAllByText(/^\d+$/);
    const toolLabels = screen.getAllByText(/^tools?$/i);
    expect(toolCounts.length).toBeGreaterThan(0);
    expect(toolLabels.length).toBeGreaterThan(0);

    // Expand both servers by clicking their rows
    await userEvent.click(screen.getByText(/DW_MCP/)); // Expand server 1
    await userEvent.click(screen.getByText(/Test Server/)); // Expand server 2

    // Verify server 1 tools are now visible
    await waitFor(() => {
      expect(screen.getByText("read_wiki_structure")).toBeInTheDocument();
      expect(screen.getByText("read_wiki_contents")).toBeInTheDocument();
    });

    // Verify server 2 tools are now visible
    expect(screen.getByText("ask_question")).toBeInTheDocument();
  });

  it("should handle API errors gracefully", async () => {
    /**
     * Tests that the component doesn't crash when API calls fail
     * and falls back to showing server IDs instead of names.
     */
    vi.mocked(networking.fetchMCPServers).mockRejectedValue(new Error("Failed to fetch servers"));

    render(
      <MCPServerPermissions
        mcpServers={[mockServerId1]}
        mcpAccessGroups={[]}
        mcpToolPermissions={{}}
        accessToken={mockAccessToken}
      />,
    );

    // Should still render with server ID (fallback)
    await waitFor(() => {
      expect(screen.getByText(mockServerId1)).toBeInTheDocument();
    });

    // Verify error was logged
    expect(networking.fetchMCPServers).toHaveBeenCalledWith(mockAccessToken);
  });

  it("should not fetch server details when accessToken is not provided", () => {
    /**
     * Tests that the component doesn't attempt to fetch server details
     * when no access token is provided.
     */
    render(
      <MCPServerPermissions
        mcpServers={[mockServerId1]}
        mcpAccessGroups={[]}
        mcpToolPermissions={{}}
        accessToken={null}
      />,
    );

    // API should not be called without token
    expect(networking.fetchMCPServers).not.toHaveBeenCalled();
  });

  it("should name a server a grant references by server name rather than by id", async () => {
    /**
     * The backend accepts a server id, name or alias interchangeably, so a grant written by API
     * or config can name the server. Falling through to the raw string hides which server it is.
     */
    vi.mocked(networking.fetchMCPServers).mockResolvedValue([
      {
        server_id: mockServerId1,
        server_name: "github_mcp",
        alias: "GitHub",
      },
    ]);

    render(
      <MCPServerPermissions
        mcpServers={["github_mcp"]}
        mcpAccessGroups={[]}
        mcpToolPermissions={{}}
        accessToken={mockAccessToken}
      />,
    );

    expect(await screen.findByText(/GitHub/)).toBeInTheDocument();
    expect(screen.queryByText("github_mcp")).not.toBeInTheDocument();
  });

  it("should display tools for a name-keyed allowlist on an id-referenced server", async () => {
    /**
     * The allowlist key and the grant entry can name the same server differently; matching only on
     * server_id renders the server as if it had no tool restrictions at all.
     */
    vi.mocked(networking.fetchMCPServers).mockResolvedValue([
      {
        server_id: mockServerId1,
        server_name: "github_mcp",
        alias: "GitHub",
      },
    ]);

    render(
      <MCPServerPermissions
        mcpServers={[mockServerId1]}
        mcpAccessGroups={[]}
        mcpToolPermissions={{ github_mcp: ["list_issues", "list_prs"] }}
        accessToken={mockAccessToken}
      />,
    );

    await waitFor(() => {
      expect(screen.getByText(/GitHub/)).toBeInTheDocument();
    });

    expect(screen.getByText("2")).toBeInTheDocument();
    expect(screen.getByText("tools")).toBeInTheDocument();

    await userEvent.click(screen.getByText(/GitHub/));

    await waitFor(() => {
      expect(screen.getByText("list_issues")).toBeInTheDocument();
      expect(screen.getByText("list_prs")).toBeInTheDocument();
    });
  });

  it("should display the All Proxy MCP Servers state instead of the raw sentinel string", async () => {
    vi.mocked(networking.fetchMCPServers).mockResolvedValue([]);

    render(
      <MCPServerPermissions
        mcpServers={[ALL_PROXY_MCP_SERVERS_SENTINEL]}
        mcpAccessGroups={[]}
        mcpToolPermissions={{}}
        accessToken={mockAccessToken}
      />,
    );

    expect(await screen.findByText("All Proxy MCP Servers")).toBeInTheDocument();
    expect(screen.getByText("All")).toBeInTheDocument();
    expect(screen.queryByText(ALL_PROXY_MCP_SERVERS_SENTINEL)).not.toBeInTheDocument();
  });

  it("should use the neutral badge variant unless MCP access is blocked", async () => {
    vi.mocked(networking.fetchMCPServers).mockResolvedValue([]);

    const { rerender } = render(
      <MCPServerPermissions
        mcpServers={[]}
        mcpAccessGroups={[]}
        mcpToolPermissions={{}}
        accessToken={mockAccessToken}
      />,
    );
    expect(screen.getByText("0")).toHaveAttribute("data-variant", "secondary");

    rerender(
      <MCPServerPermissions
        mcpServers={[ALL_PROXY_MCP_SERVERS_SENTINEL]}
        mcpAccessGroups={[]}
        mcpToolPermissions={{}}
        accessToken={mockAccessToken}
      />,
    );
    await waitFor(() => expect(screen.getByText("All")).toHaveAttribute("data-variant", "secondary"));

    rerender(
      <MCPServerPermissions
        mcpServers={[NO_MCP_SERVERS_SENTINEL]}
        mcpAccessGroups={[]}
        mcpToolPermissions={{}}
        accessToken={mockAccessToken}
      />,
    );
    await waitFor(() => expect(screen.getByText("Blocked")).toHaveAttribute("data-variant", "destructive"));
  });

  it("lists servers inherited from access groups, counts them, and names the group on hover", async () => {
    const user = userEvent.setup();
    vi.mocked(networking.fetchMCPServers).mockResolvedValue([
      { server_id: mockServerId1, server_name: mockServerName1, alias: mockServerName1 },
    ]);

    render(
      <MCPServerPermissions
        mcpServers={[]}
        mcpAccessGroups={[]}
        mcpToolPermissions={{}}
        inheritedMcpServers={[{ id: mockServerId1, accessGroupNames: ["platform-tools"] }]}
        accessToken={mockAccessToken}
      />,
    );

    const row = await screen.findByText(/DW_MCP/);
    expect(screen.getByText("1")).toBeInTheDocument();
    expect(screen.queryByText("No MCP servers, access groups, or toolsets configured")).not.toBeInTheDocument();
    expect(networking.fetchMCPServers).toHaveBeenCalledWith(mockAccessToken);

    await user.hover(row);
    expect(
      await screen.findByText(`Granted via access group platform-tools. Full ID: ${mockServerId1}`),
    ).toBeInTheDocument();
  });

  it("does not double-list a server that is both granted directly and inherited", async () => {
    const user = userEvent.setup();
    vi.mocked(networking.fetchMCPServers).mockResolvedValue([
      { server_id: mockServerId2, server_name: mockServerName2, alias: mockServerName2 },
    ]);

    render(
      <MCPServerPermissions
        mcpServers={[mockServerId2]}
        mcpAccessGroups={[]}
        mcpToolPermissions={{}}
        inheritedMcpServers={[{ id: mockServerId2, accessGroupNames: ["platform-tools"] }]}
        accessToken={mockAccessToken}
      />,
    );

    const row = await screen.findByText(/Test Server/);
    expect(screen.getAllByText(/Test Server/)).toHaveLength(1);
    expect(screen.getByText("1")).toBeInTheDocument();

    await user.hover(row);
    expect(await screen.findByText(`Full ID: ${mockServerId2}`)).toBeInTheDocument();
  });
});
