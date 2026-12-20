import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { fetchDiscoverableMCPServers, fetchMCPServers, updateMCPServer } from "@/components/networking";
import type { MCPServer } from "@/components/mcp_tools/types";
import { VendorClientSetup } from "./VendorClientSetup";

vi.mock("@/components/networking", () => ({
  fetchDiscoverableMCPServers: vi.fn(),
  fetchMCPServers: vi.fn(),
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
  server("drive", { needs_oauth_client: "google", url: " https://Drive.example/mcp#tools" }),
  server("from_config", { needs_oauth_client: "google", is_config: true }),
  server("github", { needs_oauth_client: "github" }),
  server("azure_devops", { needs_oauth_client: "microsoft" }),
  server("notion", { needs_oauth_client: null }),
];

const renderSetup = (vendor: string) => {
  const onSaved = vi.fn().mockResolvedValue(undefined);
  const onClose = vi.fn();
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <VendorClientSetup accessToken="tok" servers={servers} vendor={vendor} onSaved={onSaved} onClose={onClose} />
    </QueryClientProvider>,
  );
  return { onSaved, onClose };
};

const fill = (id: string, secret: string) => {
  fireEvent.change(screen.getByLabelText("Client ID"), { target: { value: id } });
  fireEvent.change(screen.getByLabelText("Client secret"), { target: { value: secret } });
};

describe("VendorClientSetup", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(updateMCPServer).mockResolvedValue({});
    vi.mocked(fetchMCPServers).mockResolvedValue(servers);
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
        {
          name: "azure_devops",
          title: "Azure DevOps",
          url: "https://azure_devops.example/mcp",
          oauth_client: { vendor: "microsoft", setup_url: "https://microsoft.example/setup", scopes: ["devops.read"] },
        },
      ],
      categories: [],
      oauth_callback_url: "https://gateway.example.com/callback",
    });
  });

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

  it("keeps a client another admin saved after the page was loaded", async () => {
    vi.mocked(fetchMCPServers).mockResolvedValue([
      server("gmail", { needs_oauth_client: null }),
      server("drive", { needs_oauth_client: "google" }),
    ]);
    const { onClose } = renderSetup("google");
    fill("client-1", "<SECRET>");
    await userEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(onClose).toHaveBeenCalled());
    expect(vi.mocked(updateMCPServer).mock.calls.map(([, body]) => body.server_id)).toEqual(["id-drive"]);
  });

  it("retries with the same client when it was saved but the reply was lost, so success is never wrong", async () => {
    vi.mocked(updateMCPServer).mockRejectedValue(new Error("timeout"));
    const { onClose } = renderSetup("github");
    fill("client-1", "<SECRET>");
    await userEvent.click(screen.getByRole("button", { name: "Save" }));
    await screen.findByText("Not saved for: github. Save again to retry.");
    expect(screen.getByLabelText("Client ID")).toBeDisabled();
    vi.mocked(fetchMCPServers).mockResolvedValue([server("github", { needs_oauth_client: null })]);
    await userEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(onClose).toHaveBeenCalled());
    expect(updateMCPServer).toHaveBeenCalledOnce();
  });

  it("saves nothing when the server list cannot be read", async () => {
    vi.mocked(fetchMCPServers).mockRejectedValue(new Error("offline"));
    renderSetup("github");
    fill("client-1", "<SECRET>");
    await userEvent.click(screen.getByRole("button", { name: "Save" }));
    expect(await screen.findByText("Not saved for: github. Save again to retry.")).toBeInTheDocument();
    expect(updateMCPServer).not.toHaveBeenCalled();
  });

  it("cannot be edited or closed while it is saving", async () => {
    let finish = () => {};
    vi.mocked(updateMCPServer).mockImplementation(() => new Promise<void>((resolve) => (finish = resolve)));
    const { onClose } = renderSetup("github");
    fill("client-1", "<SECRET>");
    await userEvent.click(screen.getByRole("button", { name: "Save" }));
    expect(screen.getByLabelText("Client ID")).toBeDisabled();
    expect(screen.getByRole("button", { name: "Cancel" })).toBeDisabled();
    await userEvent.keyboard("{Escape}");
    expect(onClose).not.toHaveBeenCalled();
    finish();
    await waitFor(() => expect(onClose).toHaveBeenCalledOnce());
  });

  it.each([
    ["slack", "http://localhost:4000/callback", 1],
    ["slack", "https://gateway.example.com/callback", 0],
    ["microsoft", "http://gateway.example.com/callback", 1],
    ["microsoft", "http://localhost:4000/callback", 0],
    ["microsoft", "https://gateway.example.com/callback", 0],
    ["google", "http://gateway.example.com/callback", 1],
    ["google", "http://127.0.0.1:4000/callback", 0],
    ["salesforce", "http://gateway.example.com/callback", 0],
  ])("warns only when %s refuses %s", async (vendor, oauth_callback_url, warnings) => {
    vi.mocked(fetchDiscoverableMCPServers).mockResolvedValue({ servers: [], categories: [], oauth_callback_url });
    renderSetup(vendor);
    expect(await screen.findByText(oauth_callback_url)).toBeInTheDocument();
    expect(screen.queryAllByText(/accepts only an HTTPS callback URL/)).toHaveLength(warnings);
  });

  it("does not save a tenant ID that has its label pasted with it", async () => {
    renderSetup("microsoft");
    fill("client-1", "<SECRET>");
    fireEvent.change(screen.getByLabelText("Tenant ID"), { target: { value: "Tenant ID: contoso.example" } });
    await userEvent.click(screen.getByRole("button", { name: "Save" }));
    expect(screen.getByLabelText("Tenant ID")).toBeInvalid();
    expect(updateMCPServer).not.toHaveBeenCalled();
  });

  it("keeps a Microsoft server's own scopes and adds the one that keeps users signed in", async () => {
    const credentials = { scopes: ["chosen.by.admin"] };
    const listed = [server("azure_devops", { needs_oauth_client: "microsoft", credentials })];
    vi.mocked(fetchMCPServers).mockResolvedValue(listed);
    const { onClose } = renderSetup("microsoft");
    await screen.findByRole("button", { name: "Copy script" });
    fill("client-1", "<SECRET>");
    fireEvent.change(screen.getByLabelText("Tenant ID"), { target: { value: "contoso.example" } });
    await userEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(onClose).toHaveBeenCalled());
    const scopes = ["chosen.by.admin", "offline_access"];
    const sent = { credentials: { client_id: "client-1", client_secret: "<SECRET>", scopes } };
    expect(updateMCPServer).toHaveBeenCalledExactlyOnceWith("tok", expect.objectContaining(sent));
  });

  it("saves a Microsoft client only once its scopes have loaded", async () => {
    vi.mocked(fetchDiscoverableMCPServers)
      .mockRejectedValueOnce(new Error("offline"))
      .mockRejectedValueOnce(new Error("offline"));
    const { onClose } = renderSetup("microsoft");
    fill("client-1", "<SECRET>");
    fireEvent.change(screen.getByLabelText("Tenant ID"), { target: { value: "contoso.example" } });
    await waitFor(() => expect(fetchDiscoverableMCPServers).toHaveBeenCalledOnce());
    await userEvent.click(screen.getByRole("button", { name: "Save" }));
    expect(await screen.findByText("Not saved for: azure_devops. Save again to retry.")).toBeInTheDocument();
    expect(updateMCPServer).not.toHaveBeenCalled();

    await userEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(onClose).toHaveBeenCalled());
    const credentials = { client_id: "client-1", client_secret: "<SECRET>", scopes: ["devops.read", "offline_access"] };
    expect(updateMCPServer).toHaveBeenCalledExactlyOnceWith("tok", expect.objectContaining({ credentials }));
  });

  it("signs Microsoft users in through the admin's tenant", async () => {
    const { onClose } = renderSetup("microsoft");
    expect(await screen.findByRole("link", { name: "Open the setup guide" })).toHaveAttribute(
      "href",
      "https://microsoft.example/setup",
    );
    expect(screen.getByRole("button", { name: "Copy script" })).toBeInTheDocument();
    fill("client-1", "<SECRET>");
    expect(screen.getByRole("button", { name: "Save" })).toBeDisabled();
    fireEvent.change(screen.getByLabelText("Tenant ID"), { target: { value: "contoso.example" } });
    await userEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(onClose).toHaveBeenCalled());
    const saved = {
      server_id: "id-azure_devops",
      credentials: { client_id: "client-1", client_secret: "<SECRET>", scopes: ["devops.read", "offline_access"] },
      authorization_url: "https://login.microsoftonline.com/contoso.example/oauth2/v2.0/authorize",
      token_url: "https://login.microsoftonline.com/contoso.example/oauth2/v2.0/token",
    };
    expect(vi.mocked(updateMCPServer).mock.calls).toEqual([["tok", saved]]);
  });
});
