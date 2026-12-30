import React from "react";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, it, expect, vi, afterEach, beforeEach } from "vitest";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import MCPConnectPicker from "./MCPConnectPicker";
import { useChatToolDiscovery } from "./useChatToolDiscovery";
import { fetchMCPServers, getUiSettings, listMCPTools } from "../networking";
import type { MCPServer } from "../mcp_tools/types";
import { setServerRootPath } from "@/lib/serverRootPath";

vi.mock("../networking", () => ({
  fetchMCPServers: vi.fn(),
  listMCPTools: vi.fn(),
  getUiSettings: vi.fn(),
  getProxyBaseUrl: () => "",
}));

const servers = [
  {
    server_id: "s-ext",
    server_name: "external_logo",
    mcp_info: { server_name: "external_logo", logo_url: "https://cdn.example.com/ext.png" },
  },
  {
    server_id: "s-local",
    server_name: "local_logo",
    mcp_info: { server_name: "local_logo", logo_url: "/ui/assets/logos/github.svg" },
  },
  {
    server_id: "s-none",
    server_name: "no_logo",
  },
] as MCPServer[];

beforeEach(() => {
  vi.mocked(getUiSettings).mockResolvedValue({});
});

afterEach(() => {
  vi.resetAllMocks();
  setServerRootPath("/");
});

describe("MCPConnectPicker logos", () => {
  it("resolves backend logo_url values through the Logo component", async () => {
    setServerRootPath("/litellm");
    vi.mocked(fetchMCPServers).mockResolvedValue(servers);

    render(<ChatTools />);

    expect(await screen.findByText("external_logo")).toBeInTheDocument();
    expect(screen.getByAltText("external_logo logo")).toHaveAttribute("src", "https://cdn.example.com/ext.png");
    expect(screen.getByAltText("local_logo logo")).toHaveAttribute("src", "/litellm/ui/assets/logos/github.svg");
  });

  it("renders no logo at all for servers without logo_url", async () => {
    vi.mocked(fetchMCPServers).mockResolvedValue(servers);

    render(<ChatTools />);

    expect(await screen.findByText("no_logo")).toBeInTheDocument();
    expect(screen.queryByAltText("no_logo logo")).not.toBeInTheDocument();
  });
});

const lens: MCPServer = {
  ...servers[2],
  server_id: "built-in-example",
  server_name: "lens",
  mcp_info: { server_name: "lens", display_name: "LiteLLM Lens" },
};

function ChatTools({ open = true }: { open?: boolean }) {
  const [selected, setSelected] = React.useState<string[]>([]);
  const discoverTools = useChatToolDiscovery("example");
  const [client] = React.useState(() => new QueryClient());
  return (
    <QueryClientProvider client={client}>
      {open && (
        <MCPConnectPicker
          accessToken="example"
          discoverTools={discoverTools}
          selectedServers={selected}
          onChange={setSelected}
        />
      )}
      <output aria-label="Selected routing names">{selected.join(",")}</output>
    </QueryClientProvider>
  );
}

describe("selecting chat tools", () => {
  it("lets the user click the integration name and retains its routing name after discovery", async () => {
    vi.mocked(fetchMCPServers).mockResolvedValue([lens]);
    vi.mocked(listMCPTools).mockResolvedValue({ tools: [{ name: "list_traces" }] });
    render(<ChatTools />);

    fireEvent.click(await screen.findByText("LiteLLM Lens"));
    expect(await screen.findByRole("switch", { name: "LiteLLM Lens", checked: true })).toBeChecked();
    expect(listMCPTools).toHaveBeenCalledWith("example", lens.server_id);
    expect(screen.getByLabelText("Selected routing names")).toHaveTextContent("lens");
    fireEvent.click(screen.getByText("LiteLLM Lens"));
    expect(screen.getByRole("switch", { name: "LiteLLM Lens" })).not.toBeChecked();
  });

  it("keeps the integration off and explains a failed discovery, then allows a retry", async () => {
    vi.mocked(fetchMCPServers).mockResolvedValue([lens]);
    vi.mocked(listMCPTools)
      .mockResolvedValueOnce({ error: "server_error" })
      .mockResolvedValueOnce({ error: "http_502", status: 502, details: { detail: { error: "unreachable" } } })
      .mockResolvedValueOnce({ error: "access_denied", status: 403 })
      .mockResolvedValueOnce({ tools: [] })
      .mockResolvedValueOnce({ tools: [{ name: "list_traces" }] });
    render(<ChatTools />);
    const toggle = await screen.findByRole("switch", { name: "LiteLLM Lens" });

    for (const message of [
      "Couldn’t load these tools. Try again.",
      "The gateway couldn’t reach LiteLLM Lens to load its tools. Try again.",
      "You don’t have access to these tools. Check with your gateway admin.",
      "No tools are available to you from this integration.",
    ]) {
      fireEvent.click(toggle);
      expect(await screen.findByText(message)).toBeVisible();
      expect(toggle).not.toBeChecked();
    }
    fireEvent.click(toggle);
    expect(await screen.findByRole("switch", { name: "LiteLLM Lens", checked: true })).toBeChecked();
  });

  it("keeps a saved server named lens and another integration selected when their checks finish out of order", async () => {
    const saved = { ...servers[2], server_name: "lens" };
    vi.mocked(fetchMCPServers).mockResolvedValue([saved, servers[0]]);
    const pending = Promise.withResolvers<{ tools: { name: string }[] }>();
    const catalog = { tools: [{ name: "lookup" }] };
    vi.mocked(listMCPTools).mockReturnValueOnce(pending.promise).mockResolvedValueOnce(catalog);
    render(<ChatTools />);

    fireEvent.click(await screen.findByText("lens"));
    fireEvent.click(screen.getByText("external_logo"));
    expect(await screen.findByRole("switch", { name: "external_logo", checked: true })).toBeChecked();
    pending.resolve(catalog);
    expect(await screen.findByRole("switch", { name: "lens", checked: true })).toBeChecked();
    expect(screen.getByLabelText("Selected routing names")).toHaveTextContent("external_logo,lens");
  });

  it("keeps a successful selection when discovery finishes after the menu closes", async () => {
    vi.mocked(fetchMCPServers).mockResolvedValue([lens]);
    const first = Promise.withResolvers<{ tools: { name: string }[] }>();
    vi.mocked(listMCPTools).mockReturnValueOnce(first.promise);
    const { rerender } = render(<ChatTools />);

    fireEvent.click(await screen.findByText("LiteLLM Lens"));
    rerender(<ChatTools open={false} />);
    await act(async () => first.resolve({ tools: [{ name: "list_traces" }] }));
    expect(screen.getByLabelText("Selected routing names")).toHaveTextContent("lens");
    rerender(<ChatTools />);
    expect(await screen.findByRole("switch", { name: "LiteLLM Lens", checked: true })).toBeChecked();
  });

  it("keeps Lens off when a closed picker finishes discovery after the retry failed", async () => {
    vi.mocked(fetchMCPServers).mockResolvedValue([lens]);
    const first = Promise.withResolvers<{ tools: { name: string }[] }>();
    vi.mocked(listMCPTools).mockReturnValueOnce(first.promise).mockResolvedValueOnce({ error: "server_error" });
    const { rerender } = render(<ChatTools />);

    fireEvent.click(await screen.findByText("LiteLLM Lens"));
    fireEvent.click(screen.getByText("LiteLLM Lens"));
    expect(listMCPTools).toHaveBeenCalledTimes(1);
    rerender(<ChatTools open={false} />);
    rerender(<ChatTools />);
    fireEvent.click(await screen.findByText("LiteLLM Lens"));
    expect(await screen.findByText("Couldn’t load these tools. Try again.")).toBeVisible();

    await act(async () => first.resolve({ tools: [{ name: "list_traces" }] }));
    expect(screen.getByRole("switch", { name: "LiteLLM Lens" })).not.toBeChecked();
    expect(screen.getByLabelText("Selected routing names")).toBeEmptyDOMElement();
  });

  it("distinguishes a failed catalog request from having no available integrations", async () => {
    vi.mocked(fetchMCPServers).mockRejectedValueOnce(new Error("Unavailable")).mockResolvedValueOnce([]);
    render(<ChatTools />);
    expect(await screen.findByText("Couldn’t load integrations.")).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(await screen.findByText("No integrations available to you.")).toBeVisible();
  });
});

describe("chat tools while roles are on", () => {
  it("lists only the servers the person can call, not the ones a role only lets them see", async () => {
    const callable: MCPServer = { ...servers[2], server_id: "s-callable", server_name: "callable" };
    const seenByRole: MCPServer = { ...servers[2], server_id: "s-seen", server_name: "seen_by_role" };
    vi.mocked(getUiSettings).mockResolvedValue({ enable_custom_roles: true });
    vi.mocked(fetchMCPServers).mockImplementation(async (_token, _team, connectedAppView) =>
      connectedAppView ? [callable] : [callable, seenByRole],
    );

    render(<ChatTools />);

    expect(await screen.findByRole("switch", { name: "callable" })).toBeInTheDocument();
    await waitFor(() => expect(screen.queryByRole("switch", { name: "seen_by_role" })).not.toBeInTheDocument());
  });

  it("asks for the same list as before while roles are off", async () => {
    vi.mocked(fetchMCPServers).mockResolvedValue([lens]);

    render(<ChatTools />);

    expect(await screen.findByText("LiteLLM Lens")).toBeInTheDocument();
    expect(fetchMCPServers).toHaveBeenCalledTimes(1);
    expect(fetchMCPServers).toHaveBeenCalledWith("example", undefined, false);
  });
});
