import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import type { MCPConnectorImportResponse } from "./ImportMCPServers/mapper";
import MCPDiscovery from "./mcp_discovery";
import {
  fetchDiscoverableMCPServers,
  installMCPServers,
  registerMcpOAuthClient,
  updateMCPServer,
} from "@/components/networking";
import { ApiError } from "@/lib/http/client";
import type { DiscoverableMCPServer, MCPServer } from "@/components/mcp_tools/types";
import { renderWithProviders } from "../../../../../tests/test-utils";
import { setServerRootPath } from "@/lib/serverRootPath";
import { toast } from "@/lib/toast";
import { existsSync, readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { I18nextProvider } from "react-i18next";
import i18n from "@/i18n/i18n";
import zh from "@/i18n/locales/zh-CN.json";

vi.mock("@/components/networking", () => ({
  fetchDiscoverableMCPServers: vi.fn(),
  installMCPServers: vi.fn(),
  registerMcpOAuthClient: vi.fn(),
  updateMCPServer: vi.fn(),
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
  onAddClient: vi.fn(),
  existing: [],
  accessGroups: ["support"],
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
    const served = [...new Map(registry.servers.map((entry) => [entry.name, entry])).values()];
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
        const server = served.find((entry) => entry.name === name)!;
        return server;
      }),
      categories: [],
    });

    renderWithProviders(<MCPDiscovery {...defaultProps} />);

    for (const [name, source] of expectedLogos) {
      const server = served.find((entry) => entry.name === name)!;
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

  it("offers no install unless the gateway says it can add by name", async () => {
    vi.mocked(fetchDiscoverableMCPServers).mockResolvedValue({
      servers: [{ ...githubServer, url: "https://api.githubcopilot.com/mcp/", transport: "http" }],
      categories: ["Developer Tools"],
    });
    render(<MCPDiscovery {...defaultProps} />);

    expect(await screen.findByText("GitHub")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /^(Install|Set up) / })).not.toBeInTheDocument();
  });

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

  it("lets a keyboard user reach a server row and pick it", async () => {
    const onSelectServer = vi.fn();
    const user = userEvent.setup();
    render(<MCPDiscovery {...defaultProps} onSelectServer={onSelectServer} />);
    const row = await screen.findByRole("button", { name: "GitHub" });

    for (let presses = 0; presses < 20 && document.activeElement !== row; presses += 1) await user.tab();
    expect(row).toHaveFocus();
    await user.keyboard("{Enter}");

    expect(onSelectServer).toHaveBeenCalledWith(githubServer);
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
    vi.mocked(fetchDiscoverableMCPServers).mockResolvedValue({
      servers: [],
      categories: [],
    });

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

  describe("one-click install", () => {
    const hosted = (name: string, title: string) =>
      ({
        name,
        title,
        description: title,
        category: "Productivity",
        transport: "http",
        url: `https://${name}.example/mcp`,
        one_click: true,
      }) as DiscoverableMCPServer;
    const notion = hosted("notion", "Notion");
    const linear = hosted("linear", "Linear");
    const gitlab = { ...hosted("gitlab", "GitLab"), self_hosted: true, one_click: false };
    const postgres = { ...gitlab, name: "postgresql", title: "PostgreSQL", self_hosted: false, url: null };
    const env_vars = [{ name: "DATABASE_URL", secret: true }];
    const aws = { ...hosted("aws", "AWS"), one_click: false };
    const withClient = (name: string, title: string, vendor: string, vendorName: string) =>
      ({
        ...hosted(name, title),
        oauth_client: { vendor, vendor_name: vendorName, setup_url: "https://example.com/setup", scopes: [] },
      }) as DiscoverableMCPServer;
    const gmail = withClient("gmail", "Gmail", "google", "Google");
    const onGateway = (name: string, fields: Partial<MCPServer> = {}) =>
      ({
        server_id: `id-${name}`,
        server_name: name,
        alias: name,
        url: `https://${name}.example/mcp`,
        ...fields,
      }) as MCPServer;
    const added = (name: string) => ({ imported: [{ name, alias: name, server_id: "1" }], skipped: [], errors: [] });
    const refused = (name: string, error: string) => ({ imported: [], skipped: [], errors: [{ name, error }] });

    const serves = (servers: DiscoverableMCPServer[], fields: object = {}) =>
      vi.mocked(fetchDiscoverableMCPServers).mockResolvedValue({ servers, categories: ["Productivity"], ...fields });
    const install = (title: string) => screen.findByRole("button", { name: `Install ${title}` });
    const setUp = (title: string) => screen.findByRole("button", { name: `Set up ${title}` });
    const section = (title: string) => screen.getByRole("region", { name: title });
    const later = () => {
      let answer = (_: MCPConnectorImportResponse | null) => {};
      vi.mocked(installMCPServers).mockReturnValue(new Promise((resolve) => (answer = resolve)));
      return (response: MCPConnectorImportResponse | null) => answer(response);
    };

    beforeEach(() => {
      vi.mocked(installMCPServers).mockReset();
      vi.spyOn(toast, "success").mockImplementation(() => "");
      vi.spyOn(toast, "error").mockImplementation(() => "");
      serves([notion, linear, gitlab]);
    });
    afterEach(() => vi.restoreAllMocks());

    it("splits the catalog into what one click adds and what needs something first", async () => {
      serves([
        notion,
        gmail,
        gitlab,
        { ...postgres, env_vars },
        { ...postgres, name: "puppeteer", title: "Puppeteer" },
        aws,
      ]);
      render(<MCPDiscovery {...defaultProps} />);
      await install("Notion");

      const ready = within(section("One-click install"));
      expect(ready.getAllByRole("button").map((button) => button.textContent)).toEqual(["Notion", "Install"]);
      const rest = within(section("Needs setup first"));
      expect(rest.getAllByRole("button", { name: /^Set up / })).toHaveLength(5);
      expect(rest.getByText("Needs a client ID from Google")).toBeInTheDocument();
      expect(rest.getByText("Needs your server's URL")).toBeInTheDocument();
      expect(rest.getByText("Needs keys or connection details")).toBeInTheDocument();
      expect(rest.getByText("Runs a command on your gateway")).toBeInTheDocument();
      expect(rest.getByText("Sign-in works only on a localhost gateway")).toBeInTheDocument();
      expect(screen.queryByRole("checkbox")).not.toBeInTheDocument();
    });

    it("installs the one server on one click and says so", async () => {
      vi.mocked(installMCPServers).mockResolvedValue(added("notion"));
      render(<MCPDiscovery {...defaultProps} />);
      await userEvent.click(await install("Notion"));

      expect(await screen.findByText("Installed")).toBeInTheDocument();
      expect(screen.queryByRole("button", { name: "Install Notion" })).not.toBeInTheDocument();
      expect(installMCPServers).toHaveBeenCalledExactlyOnceWith("tok", {
        servers: ["notion"],
        access_groups: [],
        allow_all_keys: false,
      });
      expect(defaultProps.onInstalled).toHaveBeenCalledOnce();
      expect(toast.success).toHaveBeenCalledExactlyOnceWith("Notion installed");
      expect(defaultProps.onClose).not.toHaveBeenCalled();
    });

    it("registers a waiting server", async () => {
      const waiting = onGateway("notion", { awaits_client_registration: true });
      const registered = onGateway("notion");
      vi.mocked(installMCPServers).mockResolvedValue({
        ...added("notion"),
        unregistered: [{ name: "notion", error: "The vendor took too long to answer." }],
      });
      vi.mocked(registerMcpOAuthClient).mockRejectedValueOnce(new Error("Vendor is down."));
      const onInstalled = vi.fn().mockResolvedValue({ data: [waiting] });
      const { rerender } = render(<MCPDiscovery {...defaultProps} onInstalled={onInstalled} />);
      await userEvent.click(await install("Notion"));
      rerender(<MCPDiscovery {...defaultProps} onInstalled={onInstalled} existing={[waiting]} />);

      const notRegistered = "Not registered yet";
      expect(await screen.findByText(notRegistered)).toBeInTheDocument();
      expect(screen.getByRole("alert")).toHaveTextContent(
        "Couldn't register with Notion: The vendor took too long to answer.",
      );
      expect(toast.success).not.toHaveBeenCalled();

      await userEvent.click(screen.getByRole("button", { name: "Retry Notion" }));
      expect(await screen.findByText("Couldn't register with Notion: Vendor is down.")).toBeInTheDocument();

      vi.mocked(registerMcpOAuthClient).mockResolvedValue({});
      onInstalled.mockResolvedValue({ data: [registered] });
      await userEvent.click(screen.getByRole("button", { name: "Retry Notion" }));
      rerender(<MCPDiscovery {...defaultProps} onInstalled={onInstalled} existing={[registered]} />);

      const registration = {
        client_name: "LiteLLM Proxy",
        grant_types: ["authorization_code", "refresh_token"],
        response_types: ["code"],
        token_endpoint_auth_method: "none",
      };
      expect(registerMcpOAuthClient).toHaveBeenLastCalledWith("tok", "id-notion", registration);
      await waitFor(() => expect(screen.queryByText(notRegistered)).not.toBeInTheDocument());
      expect(screen.queryByRole("button", { name: /(Register|Retry) Notion/ })).not.toBeInTheDocument();
      expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    });

    it("says installed and why sign-in is not ready when the list asks nothing of the admin", async () => {
      vi.mocked(installMCPServers).mockResolvedValue({
        ...added("notion"),
        unregistered: [
          {
            name: "notion",
            error: "PROXY_BASE_URL isn't set. Once it's set to this gateway's public URL, you can register.",
          },
        ],
      });
      const onInstalled = vi.fn().mockResolvedValue({ data: [onGateway("notion")] });
      const { rerender } = render(<MCPDiscovery {...defaultProps} onInstalled={onInstalled} />);
      await userEvent.click(await install("Notion"));
      rerender(<MCPDiscovery {...defaultProps} onInstalled={onInstalled} existing={[onGateway("notion")]} />);

      await waitFor(() => expect(toast.success).toHaveBeenCalledExactlyOnceWith("Notion installed"));
      expect(screen.getByRole("alert")).toHaveTextContent(
        "Couldn't register with Notion: PROXY_BASE_URL isn't set. Once it's set to this gateway's public URL, you can register.",
      );
      expect(screen.queryByRole("button", { name: /(Register|Retry) Notion/ })).not.toBeInTheDocument();
    });

    it("says so when registering saved no client", async () => {
      const waiting = onGateway("notion", { awaits_client_registration: true });
      vi.mocked(registerMcpOAuthClient).mockResolvedValue({});
      const onInstalled = vi.fn().mockResolvedValue({ data: [waiting] });
      render(<MCPDiscovery {...defaultProps} onInstalled={onInstalled} existing={[waiting]} />);
      await userEvent.click(await screen.findByRole("button", { name: "Register Notion" }));

      expect(await screen.findByRole("alert")).toHaveTextContent(
        "Couldn't register with Notion: The vendor did not give LiteLLM an OAuth client",
      );
      expect(screen.getByRole("button", { name: "Retry Notion" })).toBeEnabled();
    });

    it("shows a server already on the gateway as installed", async () => {
      render(<MCPDiscovery {...defaultProps} existing={[onGateway("notion")]} />);

      expect(await screen.findByText("Installed for admins")).toBeInTheDocument();
      expect(screen.queryByRole("button", { name: "Install Notion" })).not.toBeInTheDocument();
      expect(screen.getByRole("button", { name: "Install Linear" })).toBeEnabled();
    });

    it("shows why an install was refused on its row and keeps the button", async () => {
      vi.mocked(installMCPServers).mockResolvedValue(refused("notion", "A submission holds this name."));
      render(<MCPDiscovery {...defaultProps} />);
      await userEvent.click(await install("Notion"));

      expect(await screen.findByRole("alert")).toHaveTextContent("A submission holds this name.");
      expect(screen.getByRole("button", { name: "Install Notion" })).toBeEnabled();
      expect(screen.queryByText(/^Installed/)).not.toBeInTheDocument();
      expect(defaultProps.onInstalled).not.toHaveBeenCalled();
      expect(toast.success).not.toHaveBeenCalled();
    });

    const skipped = (name: string, reason: string) => ({ imported: [], skipped: [{ name, reason }], errors: [] });

    it("shows why an install was skipped when no server has its name", async () => {
      const reason = "The MCP server 'my_notion' already uses https://mcp.notion.com/mcp.";
      vi.mocked(installMCPServers).mockResolvedValue(skipped("notion", reason));
      render(<MCPDiscovery {...defaultProps} />);
      await userEvent.click(await install("Notion"));

      expect(await screen.findByRole("alert")).toHaveTextContent(reason);
      expect(screen.getByRole("button", { name: "Install Notion" })).toBeEnabled();
      expect(screen.queryByText(/^Installed/)).not.toBeInTheDocument();
      expect(toast.success).not.toHaveBeenCalled();
    });

    it("says installed when the skipped server is one someone else just added", async () => {
      vi.mocked(installMCPServers).mockResolvedValue(skipped("notion", "A server with this name already exists."));
      defaultProps.onInstalled.mockResolvedValueOnce({ data: [onGateway("notion")] });
      render(<MCPDiscovery {...defaultProps} />);
      await userEvent.click(await install("Notion"));

      expect(await screen.findByText(/^Installed/)).toBeInTheDocument();
      expect(screen.queryByRole("alert")).not.toBeInTheDocument();
      expect(toast.success).not.toHaveBeenCalled();
    });

    const holders = [
      ["in another case", { server_name: "Notion", alias: "Notion" }],
      ["only as its alias", { server_name: "Team notes", alias: "notion" }],
    ] as const;

    it.each(holders)("shows a server holding the name %s as installed", async (_, names) => {
      render(<MCPDiscovery {...defaultProps} existing={[onGateway("notion", names)]} />);

      expect(await screen.findByText(/^Installed/)).toBeInTheDocument();
      expect(screen.queryByRole("button", { name: "Install Notion" })).not.toBeInTheDocument();
    });

    it.each(holders)("says installed when skipped for a server holding the name %s", async (_, names) => {
      vi.mocked(installMCPServers).mockResolvedValue(skipped("notion", "An MCP server named 'notion' already exists."));
      defaultProps.onInstalled.mockResolvedValueOnce({ data: [onGateway("notion", names)] });
      render(<MCPDiscovery {...defaultProps} />);
      await userEvent.click(await install("Notion"));

      expect(await screen.findByText(/^Installed/)).toBeInTheDocument();
      expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    });

    it("drops what a server needed once the gateway has it", async () => {
      serves([{ ...postgres, env_vars }, gmail]);
      const { rerender } = render(<MCPDiscovery {...defaultProps} />);
      expect(await screen.findByText("Needs keys or connection details")).toBeInTheDocument();
      expect(screen.getByText(/^Needs a client ID/)).toBeInTheDocument();

      rerender(<MCPDiscovery {...defaultProps} existing={[onGateway("postgresql"), onGateway("gmail")]} />);
      expect(screen.getAllByText(/^Installed/)).toHaveLength(2);
      expect(screen.queryByText(/^Needs (keys|a client ID)/)).not.toBeInTheDocument();
    });

    it("offers the change on installed servers that needed setup", async () => {
      serves([notion, { ...postgres, env_vars }, gmail]);
      render(<MCPDiscovery {...defaultProps} existing={[onGateway("postgresql"), onGateway("gmail")]} />);
      await userEvent.click(await screen.findByRole("radio", { name: "Everyone" }));

      // The catalog has no address for it, so nothing says the server there is the catalog's
      expect(screen.queryByRole("button", { name: "PostgreSQL: Change to everyone" })).not.toBeInTheDocument();
      expect(screen.getByRole("button", { name: "Gmail: Change to everyone" })).toBeInTheDocument();
    });

    it("says what a server needs until its client is saved", async () => {
      serves([gmail]);
      const waiting = [onGateway("gmail", { needs_oauth_client: "gmail" })];
      const { rerender } = render(<MCPDiscovery {...defaultProps} existing={waiting} />);
      expect(await screen.findByText(/^Needs a client ID/)).toBeInTheDocument();
      expect(screen.queryByText(/^Installed/)).not.toBeInTheDocument();

      rerender(<MCPDiscovery {...defaultProps} existing={[onGateway("gmail", { needs_oauth_client: null })]} />);
      expect(screen.getByText(/^Installed/)).toBeInTheDocument();
      expect(screen.queryByText(/^Needs a client ID/)).not.toBeInTheDocument();
    });

    it("sends a config server without a client to config.yaml, with no Set up", async () => {
      serves([gmail]);
      const waiting = onGateway("gmail", { needs_oauth_client: "gmail", is_config: true });
      const { rerender } = render(<MCPDiscovery {...defaultProps} existing={[waiting]} />);
      expect(await screen.findByText("Set client_id for this server in config.yaml")).toBeInTheDocument();
      expect(screen.queryByRole("button", { name: "Set up Gmail" })).not.toBeInTheDocument();

      rerender(<MCPDiscovery {...defaultProps} existing={[{ ...waiting, needs_oauth_client: null }]} />);
      expect(screen.getByText(/^Installed/)).toBeInTheDocument();
      expect(screen.queryByText(/config\.yaml/)).not.toBeInTheDocument();
    });

    it("offers the access choice when only installed setup rows are shown", async () => {
      serves([gmail]);
      render(<MCPDiscovery {...defaultProps} existing={[onGateway("gmail")]} />);
      await userEvent.click(await screen.findByRole("radio", { name: "Everyone" }));

      expect(screen.getByRole("button", { name: "Gmail: Change to everyone" })).toBeInTheDocument();
    });

    it("offers no change on a server that only shares the name", async () => {
      const elsewhere = onGateway("notion", { url: "https://elsewhere.example/mcp" });
      const sameAddress = onGateway("linear", { url: "https://LINEAR.example:443/mcp/" });
      render(<MCPDiscovery {...defaultProps} existing={[elsewhere, sameAddress]} />);
      await userEvent.click(await screen.findByRole("radio", { name: "Everyone" }));

      expect(screen.getByRole("button", { name: "Linear: Change to everyone" })).toBeInTheDocument();
      expect(screen.queryByRole("button", { name: "Notion: Change to everyone" })).not.toBeInTheDocument();
      expect(screen.getAllByText(/^Installed/)).toHaveLength(2);
    });

    it("leaves focus on the row once its Install button is gone", async () => {
      vi.mocked(installMCPServers).mockResolvedValue(added("notion"));
      render(<MCPDiscovery {...defaultProps} />);
      await userEvent.click(await install("Notion"));

      await screen.findByText(/^Installed/);
      expect(screen.getByRole("button", { name: "Notion" })).toHaveFocus();
    });

    it("reads the list again after a lost answer and says it could not be confirmed", async () => {
      vi.mocked(installMCPServers).mockResolvedValue(null);
      const { rerender } = render(<MCPDiscovery {...defaultProps} />);
      await userEvent.click(await install("Notion"));

      expect(await screen.findByRole("alert")).toHaveTextContent("Could not confirm installation of Notion.");
      expect(screen.getByRole("button", { name: "Install Notion" })).toBeEnabled();
      expect(defaultProps.onInstalled).toHaveBeenCalledOnce();

      rerender(<MCPDiscovery {...defaultProps} existing={[onGateway("notion")]} />);
      expect(screen.getByText("Installed for admins")).toBeInTheDocument();
      expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    });

    it("installs one server at a time", async () => {
      const answer = later();
      render(<MCPDiscovery {...defaultProps} />);
      await userEvent.click(await install("Notion"));

      expect(screen.getByRole("button", { name: "Install Notion" })).toHaveTextContent("Installing...");
      expect(screen.getByRole("button", { name: "Install Linear" })).toBeDisabled();
      expect(screen.getByRole("button", { name: "Set up GitLab" })).toBeDisabled();
      answer(added("notion"));
      expect(await screen.findByText("Installed")).toBeInTheDocument();
      expect(screen.getByRole("button", { name: "Install Linear" })).toBeEnabled();
    });

    it.each([
      ["a refusal", refused("notion", "database unavailable"), "Notion: database unavailable"],
      ["a lost answer", null, expect.stringContaining("Could not confirm installation of Notion.")],
    ])("still reports %s when the catalog was closed meanwhile", async (_case, response, message) => {
      const answer = later();
      const { rerender } = render(<MCPDiscovery {...defaultProps} />);
      await userEvent.click(await install("Notion"));
      rerender(<MCPDiscovery {...defaultProps} isVisible={false} />);
      await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
      answer(response);

      await waitFor(() => expect(toast.error).toHaveBeenCalledExactlyOnceWith(message));
    });

    it("opens the full form from a name and from Set up", async () => {
      render(<MCPDiscovery {...defaultProps} />);
      await userEvent.click(await screen.findByRole("button", { name: "Notion" }));
      await userEvent.click(await setUp("GitLab"));

      expect(defaultProps.onSelectServer.mock.calls).toEqual([[notion], [gitlab]]);
      expect(installMCPServers).not.toHaveBeenCalled();
    });

    it("installs a server that needs a client ID and asks for the client, without saying installed", async () => {
      serves([gmail]);
      vi.mocked(installMCPServers).mockResolvedValue(added("gmail"));
      render(<MCPDiscovery {...defaultProps} />);
      await userEvent.click(await setUp("Gmail"));

      await waitFor(() => expect(defaultProps.onAddClient).toHaveBeenCalledExactlyOnceWith(gmail.oauth_client));
      expect(installMCPServers).toHaveBeenCalledExactlyOnceWith("tok", expect.objectContaining({ servers: ["gmail"] }));
      expect(defaultProps.onSelectServer).not.toHaveBeenCalled();
      expect(toast.success).not.toHaveBeenCalled();
    });

    it("asks for the client of a server waiting for one without installing it again", async () => {
      serves([gmail]);
      render(<MCPDiscovery {...defaultProps} existing={[onGateway("gmail", { needs_oauth_client: "gmail" })]} />);
      await userEvent.click(await setUp("Gmail"));

      expect(screen.queryByText(/^Installed/)).not.toBeInTheDocument();
      expect(defaultProps.onAddClient).toHaveBeenCalledExactlyOnceWith(gmail.oauth_client);
      expect(installMCPServers).not.toHaveBeenCalled();
    });

    it("does not ask for a client when the install was refused", async () => {
      serves([gmail]);
      vi.mocked(installMCPServers).mockResolvedValue(refused("gmail", "database unavailable"));
      render(<MCPDiscovery {...defaultProps} />);
      await userEvent.click(await setUp("Gmail"));

      expect(await screen.findByRole("alert")).toHaveTextContent("database unavailable");
      expect(screen.getByRole("button", { name: "Set up Gmail" })).toBeEnabled();
      expect(defaultProps.onAddClient).not.toHaveBeenCalled();
    });

    it("does not open the client dialog over whatever came after the catalog was closed", async () => {
      serves([gmail]);
      const answer = later();
      const { rerender } = render(<MCPDiscovery {...defaultProps} />);
      await userEvent.click(await setUp("Gmail"));
      rerender(<MCPDiscovery {...defaultProps} isVisible={false} />);
      await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
      answer(added("gmail"));

      await waitFor(() => expect(defaultProps.onInstalled).toHaveBeenCalledOnce());
      await new Promise((resolve) => setTimeout(resolve));
      expect(defaultProps.onAddClient).not.toHaveBeenCalled();
    });

    it.each([
      ["a view-only admin", [notion, gitlab], { canInstall: false }],
      ["a gateway that cannot add by name", [notion, gitlab].map(({ one_click: _, ...rest }) => rest), {}],
    ])("shows %s the plain list", async (_case, servers, props) => {
      serves(servers as DiscoverableMCPServer[], { proxy_base_url_configured: false });
      render(<MCPDiscovery {...defaultProps} {...props} />);
      await userEvent.click(await screen.findByRole("button", { name: "Notion" }));

      expect(defaultProps.onSelectServer).toHaveBeenCalledWith(servers[0]);
      expect(screen.queryByRole("button", { name: /^(Install|Set up) / })).not.toBeInTheDocument();
      expect(screen.queryByRole("heading", { name: /One-click install|Needs setup first/ })).not.toBeInTheDocument();
      expect(screen.queryByRole("radio")).not.toBeInTheDocument();
      expect(screen.queryByText(/PROXY_BASE_URL is not set/)).not.toBeInTheDocument();
    });

    it.each([
      ["Everyone", { access_groups: [], allow_all_keys: true }],
      ["Admins only", { access_groups: [], allow_all_keys: false }],
    ])("installs for %s when that is chosen", async (choice, access) => {
      vi.mocked(installMCPServers).mockResolvedValue(added("notion"));
      render(<MCPDiscovery {...defaultProps} />);
      await userEvent.click(await screen.findByRole("radio", { name: choice }));
      await userEvent.click(await install("Notion"));

      expect(installMCPServers).toHaveBeenCalledExactlyOnceWith("tok", { servers: ["notion"], ...access });
    });

    it("puts the choice inside the one-click section", async () => {
      render(<MCPDiscovery {...defaultProps} />);
      await install("Notion");

      const ready = within(section("One-click install"));
      expect(ready.getByRole("radiogroup", { name: "Install for" })).toBeInTheDocument();
      expect(within(section("Needs setup first")).queryByRole("radio")).not.toBeInTheDocument();
    });

    it.each([
      ["everyone", { allow_all_keys: true, mcp_access_groups: ["support"] }, "Installed for everyone"],
      ["one group", { mcp_access_groups: ["support"] }, "Installed for 1 group"],
      ["two groups", { mcp_access_groups: ["support", "sales"] }, "Installed for 2 groups"],
      ["neither", { allow_all_keys: false, mcp_access_groups: [] }, "Installed for admins"],
    ])("labels a server the gateway has opened to %s", async (_case, saved, label) => {
      render(<MCPDiscovery {...defaultProps} existing={[onGateway("notion", saved)]} />);

      expect(await screen.findByText(label)).toBeInTheDocument();
      expect(screen.queryByText(/customer|support|sales/)).not.toBeInTheDocument();
    });

    it("says only Installed for a server the list does not hold yet", async () => {
      vi.mocked(installMCPServers).mockResolvedValue(added("notion"));
      const { rerender } = render(<MCPDiscovery {...defaultProps} />);
      await userEvent.click(await screen.findByRole("radio", { name: "Everyone" }));
      await userEvent.click(await install("Notion"));
      expect(await screen.findByText("Installed")).toBeInTheDocument();

      rerender(<MCPDiscovery {...defaultProps} existing={[onGateway("notion", { allow_all_keys: true })]} />);
      expect(screen.getByText("Installed for everyone")).toBeInTheDocument();
    });

    it("leaves Set up usable while access groups are chosen with none named", async () => {
      render(<MCPDiscovery {...defaultProps} />);
      await userEvent.click(await screen.findByRole("radio", { name: "MCP access groups" }));

      expect(screen.getByRole("button", { name: "Install Notion" })).toBeDisabled();
      expect(screen.getByRole("button", { name: "Set up GitLab" })).toBeEnabled();
    });

    it.each(["Everyone", "MCP access groups"])(
      "installs a server that needs a client for admins only with %s chosen",
      async (choice) => {
        serves([notion, gmail]);
        vi.mocked(installMCPServers).mockResolvedValue(added("gmail"));
        render(<MCPDiscovery {...defaultProps} />);
        await userEvent.click(await screen.findByRole("radio", { name: choice }));
        expect(within(section("Needs setup first")).getByText(/They start as admins only/)).toBeInTheDocument();
        await userEvent.click(await setUp("Gmail"));

        expect(installMCPServers).toHaveBeenCalledExactlyOnceWith("tok", {
          servers: ["gmail"],
          access_groups: [],
          allow_all_keys: false,
        });
        await waitFor(() => expect(defaultProps.onAddClient).toHaveBeenCalledOnce());
      },
    );

    it("asks for a group before installing for access groups, and takes a typed one", async () => {
      vi.mocked(installMCPServers).mockResolvedValue(added("notion"));
      render(<MCPDiscovery {...defaultProps} />);
      await userEvent.click(await screen.findByRole("radio", { name: "MCP access groups" }));
      expect(screen.getByRole("button", { name: "Install Notion" })).toBeDisabled();
      await userEvent.type(screen.getByRole("combobox"), "new-team");
      await userEvent.click(screen.getByRole("option", { name: /new-team/ }));
      await userEvent.click(await install("Notion"));

      expect(installMCPServers).toHaveBeenCalledExactlyOnceWith("tok", {
        servers: ["notion"],
        access_groups: ["new-team"],
        allow_all_keys: false,
      });
    });

    it("keeps the chosen groups when Escape reaches the closed group field", async () => {
      render(<MCPDiscovery {...defaultProps} />);
      await userEvent.click(await screen.findByRole("radio", { name: "MCP access groups" }));
      await userEvent.click(screen.getByRole("combobox", { name: "Choose or type MCP access groups" }));
      await userEvent.click(await screen.findByRole("option", { name: "support" }));
      await userEvent.keyboard("{Escape}");
      await userEvent.keyboard("{Escape}");

      expect(screen.getByLabelText("support")).toBeInTheDocument();
      expect(screen.getByRole("button", { name: "Install Notion" })).toBeEnabled();
    });

    it.each([
      [true, 0],
      [false, 1],
    ])("warns about sign-in only when PROXY_BASE_URL is set: %s", async (configured, warnings) => {
      serves([notion], { proxy_base_url_configured: configured });
      render(<MCPDiscovery {...defaultProps} />);
      await install("Notion");

      expect(screen.queryAllByText(/PROXY_BASE_URL is not set/)).toHaveLength(warnings);
    });

    it.each([
      ["nothing", async () => {}, ["Dev", "Data"], ["Ops"]],
      ["a category", async () => userEvent.click(screen.getByRole("button", { name: "Data" })), ["Data"], []],
      ["a search", async () => userEvent.type(screen.getByPlaceholderText(/search servers/i), "gitlab"), [], ["Ops"]],
    ])("heads each section with its categories when %s narrows the list", async (_case, narrow, ready, rest) => {
      const of = (server: DiscoverableMCPServer, category: string) => ({ ...server, category });
      serves([of(notion, "Dev"), of(linear, "Data"), of(gitlab, "Ops")], { categories: ["Dev", "Data", "Ops"] });
      render(<MCPDiscovery {...defaultProps} />);
      await screen.findByRole("button", { name: "Notion" });
      await narrow();

      const headings = (title: string) =>
        screen.queryByRole("region", { name: title })
          ? within(section(title))
              .getAllByRole("heading", { level: 4 })
              .map((heading) => heading.textContent)
          : [];
      expect(headings("One-click install")).toEqual(ready);
      expect(headings("Needs setup first")).toEqual(rest);
    });

    describe("changing who gets an installed server", () => {
      const choose = async (name: string) => userEvent.click(await screen.findByRole("radio", { name }));
      const changes = () => screen.queryAllByRole("button", { name: /: Change to / });
      const chooseGroups = async (...groups: string[]) => {
        await choose("MCP access groups");
        for (const group of groups) {
          await userEvent.type(screen.getByRole("combobox"), group);
          await userEvent.click(screen.getByRole("option", { name: new RegExp(group) }));
        }
        await userEvent.keyboard("{Escape}");
      };
      const forAdmins = onGateway("notion", { allow_all_keys: false, mcp_access_groups: [] });
      const forEveryone = onGateway("notion", { allow_all_keys: true, mcp_access_groups: [] });

      beforeEach(() => {
        vi.mocked(updateMCPServer).mockReset().mockResolvedValue({});
      });

      it("offers no change before something is picked", async () => {
        render(<MCPDiscovery {...defaultProps} existing={[forEveryone]} />);
        await screen.findByText("Installed for everyone");

        expect(changes()).toHaveLength(0);
      });

      it.each([
        {
          name: "everyone",
          saved: forAdmins,
          pick: async () => choose("Everyone"),
          label: "Change to everyone",
          access: { allow_all_keys: true, mcp_access_groups: [] },
        },
        {
          name: "admins",
          saved: forEveryone,
          pick: async () => choose("Admins only"),
          label: "Change to admins",
          access: { allow_all_keys: false, mcp_access_groups: [] },
        },
        {
          name: "one group",
          saved: forAdmins,
          pick: async () => chooseGroups("alpha"),
          label: "Change to 1 group",
          access: { allow_all_keys: false, mcp_access_groups: ["alpha"] },
        },
        {
          name: "two groups",
          saved: forEveryone,
          pick: async () => chooseGroups("alpha", "beta"),
          label: "Change to 2 groups",
          access: { allow_all_keys: false, mcp_access_groups: ["alpha", "beta"] },
        },
      ])("sends only the access fields to change to $name", async ({ saved, pick, label, access }) => {
        render(<MCPDiscovery {...defaultProps} existing={[saved]} />);
        await pick();
        await userEvent.click(screen.getByRole("button", { name: `Notion: ${label}` }));

        expect(updateMCPServer).toHaveBeenCalledExactlyOnceWith("tok", { server_id: "id-notion", ...access });
        expect(defaultProps.onInstalled).toHaveBeenCalledOnce();
        expect(toast.success).toHaveBeenCalledExactlyOnceWith("Changed who can use Notion");
      });

      it("shows the new label and no button once the list has the change", async () => {
        const { rerender } = render(<MCPDiscovery {...defaultProps} existing={[forAdmins]} />);
        await choose("Everyone");
        await userEvent.click(screen.getByRole("button", { name: "Notion: Change to everyone" }));
        rerender(<MCPDiscovery {...defaultProps} existing={[forEveryone]} />);

        expect(screen.getByText("Installed for everyone")).toBeInTheDocument();
        expect(changes()).toHaveLength(0);
      });

      it("shows why a change was refused on the row", async () => {
        vi.mocked(updateMCPServer).mockRejectedValue(new ApiError("Only a proxy admin can do this", 403, null));
        render(<MCPDiscovery {...defaultProps} existing={[forAdmins]} />);
        await choose("Everyone");
        await userEvent.click(screen.getByRole("button", { name: "Notion: Change to everyone" }));

        expect(await screen.findByRole("alert")).toHaveTextContent("Only a proxy admin can do this");
        expect(screen.getByRole("button", { name: "Notion: Change to everyone" })).toBeEnabled();
        expect(toast.success).not.toHaveBeenCalled();
      });

      it("reads the list again after a lost answer and says it could not be confirmed", async () => {
        vi.mocked(updateMCPServer).mockRejectedValue(new Error("network"));
        const { rerender } = render(<MCPDiscovery {...defaultProps} existing={[forAdmins]} />);
        await choose("Everyone");
        await userEvent.click(screen.getByRole("button", { name: "Notion: Change to everyone" }));

        expect(await screen.findByRole("alert")).toHaveTextContent("Could not confirm the change for Notion.");
        expect(defaultProps.onInstalled).toHaveBeenCalledOnce();
        rerender(<MCPDiscovery {...defaultProps} existing={[forEveryone]} />);
        expect(screen.getByText("Installed for everyone")).toBeInTheDocument();
        expect(screen.getByRole("alert")).toBeInTheDocument();
      });

      it.each([
        ["a refusal", new ApiError("database unavailable", 400, null), "Notion: database unavailable"],
        ["a lost answer", new Error("network"), expect.stringContaining("Could not confirm the change for Notion.")],
      ])("still reports %s when the catalog was closed meanwhile", async (_case, error, message) => {
        let fail = (_: Error) => {};
        vi.mocked(updateMCPServer).mockReturnValue(new Promise((_, reject) => (fail = reject)));
        const { rerender } = render(<MCPDiscovery {...defaultProps} existing={[forAdmins]} />);
        await choose("Everyone");
        await userEvent.click(screen.getByRole("button", { name: "Notion: Change to everyone" }));
        rerender(<MCPDiscovery {...defaultProps} existing={[forAdmins]} isVisible={false} />);
        await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
        fail(error);

        await waitFor(() => expect(toast.error).toHaveBeenCalledExactlyOnceWith(message));
      });

      it("offers nothing for the same groups in another order", async () => {
        const saved = onGateway("notion", { mcp_access_groups: ["beta", "alpha"] });
        render(<MCPDiscovery {...defaultProps} existing={[saved]} />);
        await chooseGroups("alpha", "beta");

        expect(changes()).toHaveLength(0);
      });

      it.each([
        ["a server from the config file", [onGateway("notion", { is_config: true })]],
        ["two servers with one name", [forAdmins, { ...forAdmins, server_id: "id-notion-2" }]],
      ])("offers no change for %s", async (_case, existing) => {
        render(<MCPDiscovery {...defaultProps} existing={existing} />);
        await choose("Everyone");

        expect(screen.getByText(/^Installed/)).toBeInTheDocument();
        expect(changes()).toHaveLength(0);
      });
    });
  });

  it.each([
    { remoteOnly: true, offered: 0 },
    { remoteOnly: false, offered: 1 },
  ])("offers servers that run on the gateway unless remoteOnly is $remoteOnly", async ({ remoteOnly, offered }) => {
    vi.mocked(fetchDiscoverableMCPServers).mockResolvedValue({
      servers: [githubServer, { ...slackServer, transport: "stdio" }],
      categories: ["Developer Tools", "Communication"],
    });

    renderWithProviders(<MCPDiscovery {...defaultProps} remoteOnly={remoteOnly} />);

    await screen.findByText("GitHub");
    expect(screen.queryAllByText("Slack")).toHaveLength(offered);
    expect(screen.queryAllByRole("button", { name: "Communication" })).toHaveLength(offered);
  });
});
