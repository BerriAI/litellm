import React from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import { describe, it, expect, vi, afterEach } from "vitest";
import MCPConnectPicker from "./MCPConnectPicker";
import { fetchMCPServers, listMCPTools } from "../networking";
import type { MCPServer } from "../mcp_tools/types";
import { setServerRootPath } from "@/lib/serverRootPath";

vi.mock("../networking", () => ({
  fetchMCPServers: vi.fn(),
  listMCPTools: vi.fn(),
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

describe("MCPConnectPicker logos", () => {
  afterEach(() => {
    setServerRootPath("/");
  });

  it("resolves backend logo_url values through the Logo component", async () => {
    setServerRootPath("/litellm");
    vi.mocked(fetchMCPServers).mockResolvedValue(servers);

    render(<MCPConnectPicker accessToken="tok" selectedServers={[]} onChange={vi.fn()} />);

    expect(await screen.findByText("external_logo")).toBeInTheDocument();
    expect(screen.getByAltText("external_logo logo")).toHaveAttribute("src", "https://cdn.example.com/ext.png");
    expect(screen.getByAltText("local_logo logo")).toHaveAttribute("src", "/litellm/ui/assets/logos/github.svg");
  });

  it("renders no logo at all for servers without logo_url", async () => {
    vi.mocked(fetchMCPServers).mockResolvedValue(servers);

    render(<MCPConnectPicker accessToken="tok" selectedServers={[]} onChange={vi.fn()} />);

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

function ChatTools() {
  const [selected, setSelected] = React.useState<string[]>([]);
  return (
    <>
      <MCPConnectPicker accessToken="example" selectedServers={selected} onChange={setSelected} />
      <output aria-label="Selected routing names">{selected.join(",")}</output>
    </>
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

  it("distinguishes a failed catalog request from having no available integrations", async () => {
    vi.mocked(fetchMCPServers).mockRejectedValueOnce(new Error("Unavailable")).mockResolvedValueOnce([]);
    render(<ChatTools />);
    expect(await screen.findByText("Couldn’t load integrations.")).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(await screen.findByText("No integrations available to you.")).toBeVisible();
  });
});
