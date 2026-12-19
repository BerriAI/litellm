import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { fetchDiscoverableMCPServers, updateMCPServer } from "@/components/networking";
import type { MCPServer } from "@/components/mcp_tools/types";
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
});
