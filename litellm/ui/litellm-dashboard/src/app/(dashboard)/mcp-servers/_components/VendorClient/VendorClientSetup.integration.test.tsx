import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { fetchDiscoverableMCPServers, updateMCPServer } from "@/components/networking";
import type { MCPServer } from "@/components/mcp_tools/types";
import { toast } from "@/lib/toast";
import { getSecureItem, setSecureItem } from "@/utils/secureStorage";
import { VendorClientSetup } from "./VendorClientSetup";

vi.mock("@/components/networking", () => ({
  fetchDiscoverableMCPServers: vi.fn(),
  updateMCPServer: vi.fn(),
  getProxyBaseUrl: () => "",
  serverRootPath: "",
}));
vi.mock("@/lib/toast", () => ({ toast: { success: vi.fn(), error: vi.fn() } }));

const server = (name: string, fields: Partial<MCPServer>) =>
  ({
    server_id: `id-${name}`,
    server_name: name,
    alias: name,
    url: `https://${name}.example/mcp`,
    ...fields,
  }) as MCPServer;

const servers = [
  server("gmail", { needs_oauth_client: "google" }),
  server("drive", { needs_oauth_client: "google" }),
  server("from_config", { needs_oauth_client: "google", is_config: true }),
  server("github", { needs_oauth_client: "github" }),
  server("azure_devops", { needs_oauth_client: "microsoft" }),
  server("notion", { needs_oauth_client: null }),
];

const renderSetup = (vendor: string | null, searchParams = "") => {
  const onSaved = vi.fn().mockResolvedValue(undefined);
  const onClose = vi.fn();
  const onUrlUpdate = vi.fn();
  render(
    <NuqsTestingAdapter
      searchParams={searchParams}
      onUrlUpdate={onUrlUpdate}
      resetUrlUpdateQueueOnMount={false}
      hasMemory
    >
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <VendorClientSetup accessToken="tok" servers={servers} vendor={vendor} onSaved={onSaved} onClose={onClose} />
      </QueryClientProvider>
    </NuqsTestingAdapter>,
  );
  return { onSaved, onClose, onUrlUpdate };
};

const fill = (id: string, secret: string) => {
  fireEvent.change(screen.getByLabelText("Client ID"), { target: { value: id } });
  fireEvent.change(screen.getByLabelText("Client secret"), { target: { value: secret } });
};

describe("VendorClientSetup", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.sessionStorage.clear();
    vi.mocked(updateMCPServer).mockResolvedValue({});
    vi.mocked(fetchDiscoverableMCPServers).mockResolvedValue({
      servers: [
        {
          name: "gmail",
          title: "Gmail",
          url: "https://gmail.example/mcp/",
          oauth_client: {
            vendor: "google",
            setup_url: "https://google.example/setup",
            scopes: ["mail.read", "mail.send"],
          },
        },
        {
          name: "drive",
          title: "Drive",
          url: "https://drive.example:443/mcp",
          oauth_client: { vendor: "google", setup_url: "https://google.example/drive", scopes: ["mail.read"] },
        },
      ],
      categories: [],
      oauth_callback_url: "https://gateway.example.com/callback",
    });
  });
  afterEach(() => vi.unstubAllGlobals());

  it("saves one client on every server of the vendor and leaves the others alone", async () => {
    const { onSaved, onClose } = renderSetup("google");
    expect(screen.getByText("Used by: gmail, drive")).toBeInTheDocument();
    expect(await screen.findByText("https://gateway.example.com/callback")).toBeInTheDocument();
    expect(screen.getAllByRole("link").map((link) => [link.textContent, link.getAttribute("href")])).toEqual([
      ["Open the setup guide for Gmail", "https://google.example/setup"],
      ["Open the setup guide for Drive", "https://google.example/drive"],
    ]);
    expect(screen.getByText("Scopes to allow on it: mail.read mail.send")).toBeInTheDocument();

    fill(" client-1 ", "");
    expect(screen.getByRole("button", { name: "Save" })).toBeDisabled();
    fill(" client-1 ", "<SECRET>");
    await userEvent.click(screen.getByRole("button", { name: "Save" }));

    await waitFor(() => expect(onClose).toHaveBeenCalled());
    const credentials = { client_id: "client-1", client_secret: "<SECRET>" };
    expect(vi.mocked(updateMCPServer).mock.calls).toEqual([
      ["tok", { server_id: "id-gmail", credentials }],
      ["tok", { server_id: "id-drive", credentials }],
    ]);
    expect(onSaved).toHaveBeenCalledOnce();
  });

  it("names the servers that failed and retries only those", async () => {
    vi.mocked(updateMCPServer).mockImplementation(async (_token, body) => {
      if (body.server_id === "id-drive") throw new Error("unavailable");
    });
    const { onClose } = renderSetup("google");
    fill("client-1", "<SECRET>");
    await userEvent.click(screen.getByRole("button", { name: "Save" }));
    expect(await screen.findByText("Not saved for: drive. Save again to retry.")).toBeInTheDocument();
    expect(onClose).not.toHaveBeenCalled();
    expect(screen.getByLabelText("Client ID")).toBeDisabled();

    vi.mocked(updateMCPServer).mockClear().mockResolvedValue({});
    await userEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(onClose).toHaveBeenCalled());
    expect(vi.mocked(updateMCPServer).mock.calls.map(([, body]) => body.server_id)).toEqual(["id-drive"]);
  });

  it("finishes a GitHub App this tab started and points to the install page", async () => {
    setSecureItem("litellm-github-app-state", "mine");
    const reply = {
      client_id: "Iv1.abc",
      client_secret: "<SECRET>",
      html_url: "https://github.com/apps/x",
      pem: "<PEM>",
    };
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify(reply), { status: 201 }));
    vi.stubGlobal("fetch", fetchMock);

    const { onUrlUpdate } = renderSetup(null, "?code=once&state=mine&tab=servers");
    expect(await screen.findByLabelText("Client ID")).toHaveValue("Iv1.abc");
    await waitFor(() => expect(onUrlUpdate.mock.lastCall?.[0].queryString).toBe("?tab=servers"));
    const stored = Object.keys(window.sessionStorage).map((key) => getSecureItem(key));
    expect(stored.join()).not.toContain("SECRET");

    await userEvent.click(screen.getByRole("button", { name: "Save" }));
    expect(await screen.findByRole("link", { name: "Install on GitHub" })).toHaveAttribute(
      "href",
      "https://github.com/apps/x/installations/new",
    );
    expect(fetchMock).toHaveBeenCalledOnce();
    expect(vi.mocked(updateMCPServer).mock.calls).toEqual([
      ["tok", { server_id: "id-github", credentials: { client_id: "Iv1.abc", client_secret: "<SECRET>" } }],
    ]);
  });

  it("does not offer to install the new app when the admin saved another one", async () => {
    setSecureItem("litellm-github-app-state", "mine");
    const reply = { client_id: "Iv1.abc", client_secret: "<SECRET>", html_url: "https://github.com/apps/x" };
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify(reply), { status: 201 })));
    const { onClose } = renderSetup(null, "?code=once&state=mine");
    await screen.findByLabelText("Client ID");
    fill("another-app", "<SECRET>");
    await userEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(onClose).toHaveBeenCalled());
    expect(screen.queryByRole("link", { name: "Install on GitHub" })).not.toBeInTheDocument();
  });

  it("fills the form when GitHub answers after the admin already opened it, and keeps the app when reopened", async () => {
    setSecureItem("litellm-github-app-state", "mine");
    let answer = (_: Response) => {};
    vi.stubGlobal("fetch", () => new Promise<Response>((resolve) => (answer = resolve)));
    renderSetup("github", "?code=once&state=mine");
    expect(screen.getByLabelText("Client ID")).toHaveValue("");

    const reply = { client_id: "Iv1.abc", client_secret: "<SECRET>", html_url: "https://github.com/apps/x" };
    answer(new Response(JSON.stringify(reply), { status: 201 }));
    await waitFor(() => expect(screen.getByLabelText("Client ID")).toHaveValue("Iv1.abc"));
    await userEvent.keyboard("{Escape}");
    expect(await screen.findByLabelText("Client ID")).toHaveValue("Iv1.abc");
  });

  it("signs Microsoft users in through the admin's tenant", async () => {
    const { onClose } = renderSetup("microsoft");
    fill("client-1", "<SECRET>");
    expect(screen.getByRole("button", { name: "Save" })).toBeDisabled();
    fireEvent.change(screen.getByLabelText("Tenant ID"), { target: { value: "contoso.example" } });
    await userEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(onClose).toHaveBeenCalled());
    const saved = {
      server_id: "id-azure_devops",
      credentials: { client_id: "client-1", client_secret: "<SECRET>" },
      authorization_url: "https://login.microsoftonline.com/contoso.example/oauth2/v2.0/authorize",
      token_url: "https://login.microsoftonline.com/contoso.example/oauth2/v2.0/token",
    };
    expect(vi.mocked(updateMCPServer).mock.calls).toEqual([["tok", saved]]);
  });

  it.each([null, "someone-else"])("makes no call to GitHub when the stored state is %s", async (stored) => {
    if (stored) setSecureItem("litellm-github-app-state", stored);
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);
    renderSetup(null, "?code=once&state=mine");
    await waitFor(() => expect(toast.error).toHaveBeenCalledOnce());
    expect(fetchMock).not.toHaveBeenCalled();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("saves nothing when GitHub refuses the code", async () => {
    setSecureItem("litellm-github-app-state", "mine");
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("{}", { status: 404 })));
    renderSetup(null, "?code=used&state=mine");
    await waitFor(() => expect(toast.error).toHaveBeenCalledOnce());
    expect(updateMCPServer).not.toHaveBeenCalled();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });
});
