import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { fetchMCPServers, updateMCPServer } from "@/components/networking";
import type { MCPServer } from "@/components/mcp_tools/types";
import { VendorClientSetup } from "./VendorClientSetup";

vi.mock("@/components/networking", () => ({
  fetchMCPServers: vi.fn(),
  updateMCPServer: vi.fn(),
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
  server("notion", { needs_oauth_client: null }),
];

const renderSetup = (vendor: string) => {
  const onSaved = vi.fn().mockResolvedValue(undefined);
  const onClose = vi.fn();
  render(<VendorClientSetup accessToken="tok" servers={servers} vendor={vendor} onSaved={onSaved} onClose={onClose} />);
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
  });

  it("saves one client on every server of the vendor and leaves the others alone", async () => {
    const { onSaved, onClose } = renderSetup("google");
    expect(screen.getByText("Used by: gmail, drive")).toBeInTheDocument();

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
});
