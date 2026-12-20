import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, it, expect, vi, beforeEach } from "vitest";
import type { MCPConnectorImportResponse } from "./ImportMCPServers/mapper";
import MCPDiscovery from "./mcp_discovery";
import { fetchDiscoverableMCPServers, installMCPServers } from "@/components/networking";
import type { DiscoverableMCPServer } from "@/components/mcp_tools/types";
import { renderWithProviders } from "../../../../../tests/test-utils";
import { setServerRootPath } from "@/lib/serverRootPath";
import { existsSync, readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { I18nextProvider } from "react-i18next";
import i18n from "@/i18n/i18n";
import zh from "@/i18n/locales/zh-CN.json";

vi.mock("@/components/networking", () => ({
  fetchDiscoverableMCPServers: vi.fn(),
  installMCPServers: vi.fn(),
}));

const githubServer = {
  name: "github",
  title: "GitHub",
  description: "Code hosting",
  category: "Developer Tools",
  icon_url: "",
} as DiscoverableMCPServer;

const slackServer = {
  name: "slack",
  title: "Slack",
  description: "Team chat",
  category: "Communication",
  icon_url: "",
} as DiscoverableMCPServer;

const defaultProps = {
  isVisible: true,
  onClose: vi.fn(),
  onSelectServer: vi.fn(),
  onCustomServer: vi.fn(),
  onInstalled: vi.fn(),
  availableAccessGroups: ["support"],
  accessToken: "tok",
  canInstall: true,
};

describe("MCPDiscovery", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    setServerRootPath("/");
    vi.mocked(fetchDiscoverableMCPServers).mockResolvedValue({
      servers: [githubServer, slackServer],
      categories: ["Developer Tools", "Communication"],
    });
  });

  it.each(["", "/litellm"])("should render available catalog logos under the %s server root", async (root) => {
    const testDirectory = dirname(fileURLToPath(import.meta.url));
    const registry = JSON.parse(
      readFileSync(resolve(testDirectory, "../../../../../../../proxy/mcp_registry.json"), "utf8"),
    ) as { servers: DiscoverableMCPServer[] };
    setServerRootPath(root);
    vi.mocked(fetchDiscoverableMCPServers).mockResolvedValue({
      servers: registry.servers,
      categories: [],
    });

    renderWithProviders(<MCPDiscovery {...defaultProps} />);

    const withLogo = registry.servers.filter((server) => server.icon_url);
    expect(withLogo.length).toBeGreaterThan(registry.servers.length / 2);
    for (const server of withLogo) {
      const source = server.icon_url ?? "";
      expect(source).toMatch(/^\/ui\/assets\/logos\//);
      expect(existsSync(resolve(testDirectory, "../../../../../public", source.slice(4)))).toBe(true);
      expect(await screen.findByRole("img", { name: server.title })).toHaveAttribute("src", `${root}${source}`);
    }
  });

  // Each category name renders twice: once as a filter pill (a button) and once
  // as the heading of its group. Only the heading is not a button.
  const groupHeading = (category: string) => screen.getAllByText(category).filter((el) => el.tagName !== "BUTTON");

  it("lists every discoverable server grouped under its category", async () => {
    render(<MCPDiscovery {...defaultProps} />);

    expect(await screen.findByText("GitHub")).toBeInTheDocument();
    expect(screen.getByText("Slack")).toBeInTheDocument();
    expect(groupHeading("Developer Tools")).toHaveLength(1);
    expect(groupHeading("Communication")).toHaveLength(1);
    expect(screen.getByText("Add MCP Server")).toBeInTheDocument();
  });

  it("filters the list down to the chosen category", async () => {
    render(<MCPDiscovery {...defaultProps} />);
    await screen.findByText("GitHub");

    await userEvent.click(screen.getByRole("button", { name: "Communication" }));

    await waitFor(() => expect(screen.queryByText("GitHub")).not.toBeInTheDocument());
    expect(screen.getByText("Slack")).toBeInTheDocument();
  });

  it("localizes catalog filters and group headings without changing the category used for filtering", async () => {
    const localized = i18n.cloneInstance({ forkResourceStore: true });
    localized.addResourceBundle("zh-CN", "translation", zh);
    await localized.changeLanguage("zh-CN");
    vi.mocked(fetchDiscoverableMCPServers).mockResolvedValue({
      servers: [githubServer, { ...slackServer, category: "Partner Tools" }],
      categories: ["Developer Tools", "Partner Tools"],
    });

    render(
      <I18nextProvider i18n={localized}>
        <MCPDiscovery {...defaultProps} />
      </I18nextProvider>,
    );

    expect(await screen.findByText("GitHub")).toBeInTheDocument();
    expect(groupHeading("开发者工具")).toHaveLength(1);
    expect(groupHeading("Partner Tools")).toHaveLength(1);
    expect(screen.getByRole("button", { name: "Partner Tools" })).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "开发者工具" }));
    expect(screen.getByText("GitHub")).toBeInTheDocument();
    expect(screen.queryByText("Slack")).not.toBeInTheDocument();
  });

  it("filters the list by the search term", async () => {
    render(<MCPDiscovery {...defaultProps} />);
    await screen.findByText("GitHub");

    fireEvent.change(screen.getByPlaceholderText("Search servers..."), { target: { value: "chat" } });

    await waitFor(() => expect(screen.queryByText("GitHub")).not.toBeInTheDocument());
    expect(screen.getByText("Slack")).toBeInTheDocument();
  });

  it("hands the picked server back to the caller", async () => {
    const onSelectServer = vi.fn();
    render(<MCPDiscovery {...defaultProps} onSelectServer={onSelectServer} />);

    await userEvent.click(await screen.findByText("GitHub"));

    expect(onSelectServer).toHaveBeenCalledWith(githubServer);
  });

  it("passes the gateway callback to presets that need a registered OAuth app", async () => {
    const server = {
      ...slackServer,
      transport: "http",
      oauth_client: { setup_url: "https://example.com/setup", scopes: [] },
    };
    const callback = "https://gateway.example.com/team/callback";
    vi.mocked(fetchDiscoverableMCPServers).mockResolvedValue({
      servers: [server],
      categories: [],
      oauth_callback_url: callback,
    });
    const onSelectServer = vi.fn();
    render(<MCPDiscovery {...defaultProps} onSelectServer={onSelectServer} />);
    await userEvent.click(await screen.findByRole("button", { name: "Slack" }));
    expect(onSelectServer).toHaveBeenCalledWith({
      ...server,
      oauth_client: { ...server.oauth_client, redirect_uri: callback },
    });
  });

  it("labels deployments that require a server URL before the admin selects one", async () => {
    const preset = { ...githubServer, self_hosted: true, http_setup_url: "https://example.com/setup" };
    vi.mocked(fetchDiscoverableMCPServers).mockResolvedValue({ servers: [preset], categories: [preset.category] });
    const onSelectServer = vi.fn();
    render(<MCPDiscovery {...defaultProps} onSelectServer={onSelectServer} />);
    const choice = await screen.findByRole("button", { name: preset.title });
    expect(choice).toHaveTextContent("Your server URL required");
    await userEvent.click(choice);
    expect(onSelectServer).toHaveBeenCalledWith(preset);
  });

  it("offers a custom-server escape hatch", async () => {
    const onCustomServer = vi.fn();
    render(<MCPDiscovery {...defaultProps} onCustomServer={onCustomServer} />);

    await userEvent.click(await screen.findByRole("button", { name: "+ Custom Server" }));

    expect(onCustomServer).toHaveBeenCalled();
  });

  it("surfaces a fetch failure", async () => {
    vi.mocked(fetchDiscoverableMCPServers).mockRejectedValue(new Error("registry down"));

    render(<MCPDiscovery {...defaultProps} />);

    expect(await screen.findByText(/Failed to load servers: registry down/)).toBeInTheDocument();
  });

  it("offers the custom-server link when nothing matches", async () => {
    vi.mocked(fetchDiscoverableMCPServers).mockResolvedValue({ servers: [], categories: [] });

    render(<MCPDiscovery {...defaultProps} />);

    expect(await screen.findByText(/No servers found/)).toBeInTheDocument();
  });

  it("keeps the wide dialog width the antd modal had", async () => {
    render(<MCPDiscovery {...defaultProps} />);
    await screen.findByText("GitHub");

    const dialog = document.querySelector("[data-slot='dialog-content']");
    const width = Array.from(dialog?.classList ?? []).filter((c) => c.includes("max-w-"));

    expect(width).toContain("sm:max-w-[1000px]");
    expect(width).not.toContain("sm:max-w-md");
  });

  // The close button is absolutely positioned, so it is out of flow and the header
  // row lays out as if it were not there. Without a reserved margin the custom-server
  // action sits underneath it. jsdom has no layout engine, so this pins the class.
  it("keeps the custom-server action clear of the close button", async () => {
    render(<MCPDiscovery {...defaultProps} />);
    await screen.findByText("GitHub");

    expect(document.querySelector("[data-slot='dialog-close']")).toHaveClass("absolute");
    expect(screen.getByRole("button", { name: "+ Custom Server" })).toHaveClass("mr-8");
  });

  it("does not fetch while hidden", () => {
    render(<MCPDiscovery {...defaultProps} isVisible={false} />);

    expect(fetchDiscoverableMCPServers).not.toHaveBeenCalled();
  });

  describe("adding several servers at once", () => {
    const hosted = (name: string, title: string, category: string) =>
      ({
        name,
        title,
        description: title,
        category,
        transport: "http",
        url: `https://${name}.example/mcp`,
      }) as DiscoverableMCPServer;
    const notion = hosted("notion", "Notion", "Productivity");
    const linear = hosted("linear", "Linear", "Productivity");
    const sentry = hosted("sentry", "Sentry", "Developer Tools");
    const gitlab = { ...hosted("gitlab", "GitLab", "Productivity"), self_hosted: true };

    const tick = async (...titles: string[]) => {
      for (const title of titles) await userEvent.click(await screen.findByRole("checkbox", { name: title }));
    };

    beforeEach(() => {
      vi.mocked(fetchDiscoverableMCPServers).mockResolvedValue({
        servers: [notion, linear, sentry, gitlab],
        categories: ["Productivity", "Developer Tools"],
        proxy_base_url_configured: true,
      });
    });

    it("sends every ticked server for admins only, then refreshes and closes", async () => {
      vi.mocked(installMCPServers).mockResolvedValue({
        imported: [
          { name: "notion", alias: "notion", server_id: "1" },
          { name: "sentry", alias: "sentry", server_id: "2" },
        ],
        skipped: [],
        errors: [],
      });
      render(<MCPDiscovery {...defaultProps} />);
      await tick("Notion", "Sentry");
      await userEvent.click(screen.getByRole("button", { name: "Add 2 servers" }));

      await waitFor(() => expect(defaultProps.onClose).toHaveBeenCalled());
      expect(installMCPServers).toHaveBeenCalledExactlyOnceWith("tok", {
        servers: ["notion", "sentry"],
        access_groups: [],
        allow_all_keys: false,
      });
      expect(defaultProps.onInstalled).toHaveBeenCalledOnce();
      expect(defaultProps.onSelectServer).not.toHaveBeenCalled();
    });

    it("stays open with the reason for each server that was not added", async () => {
      vi.mocked(installMCPServers).mockResolvedValue({
        imported: [],
        skipped: [{ name: "notion", reason: "already exists" }],
        errors: [{ name: "linear", error: "database unavailable" }],
      });
      render(<MCPDiscovery {...defaultProps} />);
      await tick("Notion", "Linear");
      await userEvent.click(screen.getByRole("button", { name: "Add 2 servers" }));

      expect(await screen.findByText("notion: already exists")).toBeInTheDocument();
      expect(screen.getAllByRole("listitem").map((item) => item.textContent)).toEqual([
        "linear: database unavailable",
        "notion: already exists",
      ]);
      expect(screen.getByRole("checkbox", { name: "Notion" })).not.toBeChecked();
      expect(screen.getByRole("checkbox", { name: "Linear" })).toBeChecked();
      expect(defaultProps.onClose).not.toHaveBeenCalled();
    });

    it("cannot be closed while adding, so a failure is always seen", async () => {
      let answer = (_: MCPConnectorImportResponse) => {};
      vi.mocked(installMCPServers).mockReturnValue(new Promise((resolve) => (answer = resolve)));
      render(<MCPDiscovery {...defaultProps} />);
      await tick("Notion");
      await userEvent.click(screen.getByRole("button", { name: "Add 1 server" }));
      expect(screen.getByRole("radio", { name: "Everyone" })).toHaveAttribute("aria-disabled", "true");
      await userEvent.keyboard("{Escape}");
      expect(defaultProps.onClose).not.toHaveBeenCalled();

      answer({ imported: [], skipped: [], errors: [{ name: "notion", error: "database unavailable" }] });
      expect(await screen.findByText("notion: database unavailable")).toBeInTheDocument();
      await userEvent.keyboard("{Escape}");
      expect(defaultProps.onClose).toHaveBeenCalled();
    });

    it("stays open until the servers are added when the admin goes back a page", async () => {
      let answer = (_: MCPConnectorImportResponse) => {};
      vi.mocked(installMCPServers).mockReturnValue(new Promise((resolve) => (answer = resolve)));
      const { rerender } = render(<MCPDiscovery {...defaultProps} initialQuery="notion" />);
      await tick("Notion");
      await userEvent.click(screen.getByRole("button", { name: "Add 1 server" }));
      rerender(<MCPDiscovery {...defaultProps} isVisible={false} />);
      expect(screen.getByRole("dialog")).toBeInTheDocument();

      answer({ imported: [], skipped: [{ name: "notion", reason: "already added" }], errors: [] });
      await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    });

    it("keeps the selection when the request fails", async () => {
      vi.mocked(installMCPServers).mockRejectedValue(new Error("offline"));
      render(<MCPDiscovery {...defaultProps} />);
      await tick("Notion");
      await userEvent.click(screen.getByRole("button", { name: "Add 1 server" }));
      expect(await screen.findByText(/may not have been added/)).toBeInTheDocument();
      expect(defaultProps.onInstalled).toHaveBeenCalledOnce();
      expect(screen.getByRole("button", { name: "Add 1 server" })).toBeEnabled();
    });

    it("selects only the servers of a category that need no typing", async () => {
      render(<MCPDiscovery {...defaultProps} />);
      await userEvent.click(await screen.findByRole("button", { name: "Select all in Productivity" }));
      expect(screen.getByRole("button", { name: "Add 2 servers" })).toBeInTheDocument();
      expect(screen.getByRole("checkbox", { name: "Sentry" })).not.toBeChecked();
      await userEvent.click(screen.getByRole("button", { name: "Clear Productivity" }));
      expect(screen.queryByRole("button", { name: /^Add \d/ })).not.toBeInTheDocument();
    });

    it("offers no ticking to an admin who can only view", async () => {
      render(<MCPDiscovery {...defaultProps} canInstall={false} />);
      await userEvent.click(await screen.findByRole("button", { name: "Notion" }));
      expect(defaultProps.onSelectServer).toHaveBeenCalledWith(notion);
      expect(screen.queryByRole("checkbox")).not.toBeInTheDocument();
      expect(screen.queryByRole("button", { name: /^Select all/ })).not.toBeInTheDocument();
    });

    it("keeps the ticks while the admin looks at a form, and clears them on close", async () => {
      const { rerender } = render(<MCPDiscovery {...defaultProps} />);
      await tick("Notion", "Sentry");
      await userEvent.click(screen.getByRole("button", { name: "Configure Linear" }));
      rerender(<MCPDiscovery {...defaultProps} isVisible={false} />);
      rerender(<MCPDiscovery {...defaultProps} />);
      expect(await screen.findByRole("button", { name: "Add 2 servers" })).toBeInTheDocument();

      await userEvent.keyboard("{Escape}");
      expect(defaultProps.onClose).toHaveBeenCalledOnce();
      expect(await screen.findByRole("checkbox", { name: "Notion" })).not.toBeChecked();
    });

    it("still opens the full form from Configure and from a self-hosted server", async () => {
      render(<MCPDiscovery {...defaultProps} />);
      await userEvent.click(await screen.findByRole("button", { name: "Configure Notion" }));
      await userEvent.click(screen.getByRole("button", { name: "GitLab" }));
      expect(defaultProps.onSelectServer.mock.calls).toEqual([[notion], [gitlab]]);
    });

    it("asks for a group before adding to access groups, and takes a typed one", async () => {
      render(<MCPDiscovery {...defaultProps} />);
      await tick("Notion");
      await userEvent.click(screen.getByRole("radio", { name: "Access groups" }));
      expect(screen.getByRole("button", { name: "Add 1 server" })).toBeDisabled();
      await userEvent.type(screen.getByRole("combobox"), "new-team");
      expect(screen.getByRole("listbox").closest("[data-side]")).toHaveAttribute("data-side", "top");
      await userEvent.keyboard("{Enter}");
      expect(screen.getByText("Add 1 server")).toBeEnabled();
    });

    it.each([
      [true, 0],
      [false, 1],
    ])("warns about sign-in only when PROXY_BASE_URL is set: %s", async (configured, warnings) => {
      vi.mocked(fetchDiscoverableMCPServers).mockResolvedValue({
        servers: [notion],
        categories: [],
        proxy_base_url_configured: configured,
      });
      render(<MCPDiscovery {...defaultProps} />);
      await tick("Notion");
      expect(screen.queryAllByText(/PROXY_BASE_URL is not set/)).toHaveLength(warnings);
    });
  });
});
