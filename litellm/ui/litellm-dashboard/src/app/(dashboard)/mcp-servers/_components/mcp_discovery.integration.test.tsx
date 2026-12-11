import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, it, expect, vi, beforeEach } from "vitest";
import MCPDiscovery from "./mcp_discovery";
import { fetchDiscoverableMCPServers } from "@/components/networking";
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
  accessToken: "tok",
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
    const expectedLogos = [
      ["exa", "/ui/assets/logos/exa_ai.png"],
      ["tavily", "/ui/assets/logos/tavily.png"],
      ["slack", "/ui/assets/logos/slack.svg"],
      ["twilio", "/ui/assets/logos/twilio.svg"],
      [
        "playwright",
        "https://raw.githubusercontent.com/microsoft/playwright/2f6148bcd1a96ec687d55ce08645fc6315b1514e/packages/recorder/public/playwright-logo.svg",
      ],
      ["browserbase", "https://www.browserbase.com/favicon.svg"],
      ["aws", "/ui/assets/logos/aws.svg"],
    ] as const;
    setServerRootPath(root);
    vi.mocked(fetchDiscoverableMCPServers).mockResolvedValue({
      servers: expectedLogos.map(([name]) => {
        const server = registry.servers.find((entry) => entry.name === name)!;
        return server;
      }),
      categories: [],
    });

    renderWithProviders(<MCPDiscovery {...defaultProps} />);

    for (const [name, source] of expectedLogos) {
      const server = registry.servers.find((entry) => entry.name === name)!;
      if (source.startsWith("/ui/")) {
        expect(existsSync(resolve(testDirectory, "../../../../../public", source.slice(4)))).toBe(true);
      }
      expect(await screen.findByRole("img", { name: server.title })).toHaveAttribute(
        "src",
        source.startsWith("/ui/") ? `${root}${source}` : source,
      );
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

  it("keeps local servers searchable and enables selection only when the proxy supports stdio", async () => {
    const local = { ...slackServer, name: "local", title: "Local server", transport: "stdio" };
    vi.mocked(fetchDiscoverableMCPServers).mockResolvedValue({ servers: [githubServer, local], categories: [] });
    const onSelectServer = vi.fn();
    const { rerender } = render(
      <MCPDiscovery {...defaultProps} stdioEnabled={false} onSelectServer={onSelectServer} />,
    );

    expect(await screen.findByRole("button", { name: "GitHub" })).toBeEnabled();
    expect(screen.queryByRole("button", { name: "Local server" })).not.toBeInTheDocument();
    await userEvent.type(screen.getByPlaceholderText("Search servers..."), "Local server");
    const localButton = await screen.findByRole("button", { name: "Local server" });
    expect(localButton).toBeDisabled();
    expect(localButton).toHaveTextContent("Requires stdio");
    rerender(<MCPDiscovery {...defaultProps} stdioEnabled onSelectServer={onSelectServer} />);
    await userEvent.click(localButton);
    expect(onSelectServer).toHaveBeenCalledWith(local);
  });

  it("opens the HTTP deployment setup when a local preset also supports a remote server", async () => {
    const preset = {
      ...slackServer,
      transport: "stdio",
      http_setup_url: "https://example.com/setup",
    };
    vi.mocked(fetchDiscoverableMCPServers).mockResolvedValue({ servers: [preset], categories: [preset.category] });
    const onSelectServer = vi.fn();
    const { rerender } = render(
      <MCPDiscovery {...defaultProps} stdioEnabled={false} onSelectServer={onSelectServer} />,
    );
    const choice = await screen.findByRole("button", { name: preset.title });
    expect(choice).toHaveTextContent("Your server URL required");
    await userEvent.click(choice);
    expect(onSelectServer).toHaveBeenLastCalledWith({ ...preset, transport: "http", self_hosted: true });
    rerender(<MCPDiscovery {...defaultProps} stdioEnabled onSelectServer={onSelectServer} />);
    await userEvent.click(choice);
    expect(onSelectServer).toHaveBeenLastCalledWith(preset);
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
});
