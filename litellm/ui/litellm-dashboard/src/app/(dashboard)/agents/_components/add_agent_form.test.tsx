import React from "react";
import { screen, fireEvent, within } from "@testing-library/react";
import userEvent, { PointerEventsCheckLevel } from "@testing-library/user-event";
import { describe, it, expect, vi, beforeEach } from "vitest";
import AddAgentForm from "./add_agent_form";
import * as networking from "@/components/networking";
import type { AgentCreateInfo } from "@/components/networking";
import { renderWithProviders as render } from "../../../../../tests/test-utils";

vi.mock("@/components/networking", () => ({
  createAgentCall: vi.fn(),
  getProxyBaseUrl: vi.fn(() => "http://gw.test:4000/"),
  getAgentCreateMetadata: vi.fn(),
  getAgentsList: vi.fn(),
  keyCreateForAgentCall: vi.fn(),
  keyListCall: vi.fn(),
  keyUpdateCall: vi.fn(),
  modelAvailableCall: vi.fn(),
}));

vi.mock("./agent_card_discovery", () => ({
  default: () => <div data-testid="agent-card-discovery" />,
}));

vi.mock("./agent_form_fields", () => ({
  default: () => <div data-testid="agent-form-fields" />,
}));

vi.mock("@/components/mcp_server_management/MCPServerSelector", () => ({
  default: ({
    onChange,
  }: {
    onChange: (selection: { servers: string[]; accessGroups: string[]; toolsets: string[] }) => void;
  }) => (
    <button
      type="button"
      data-testid="select-mcp-toolset"
      onClick={() => onChange({ servers: [], accessGroups: [], toolsets: ["ts-1"] })}
    >
      Select MCP toolset
    </button>
  ),
}));

vi.mock("@/components/mcp_server_management/MCPToolPermissions", () => ({
  default: () => null,
}));

vi.mock("@/components/common_components/AccessGroupSelector", () => ({
  default: ({ onChange }: { onChange: (value: string[]) => void }) => (
    <button type="button" data-testid="select-access-group" onClick={() => onChange(["ag-1", "ag-2"])}>
      Select access group
    </button>
  ),
}));

vi.mock("@/components/common_components/team_dropdown", () => ({
  default: () => null,
}));

const a2aInfo: AgentCreateInfo = {
  agent_type: "a2a",
  agent_type_display_name: "A2A Agent",
  description: "Agent-to-agent protocol",
  logo_url: "/ui/assets/logos/a2a_agent.png",
  credential_fields: [],
  use_a2a_form_fields: true,
};

const renderForm = () =>
  render(<AddAgentForm visible={true} onClose={vi.fn()} accessToken="test-token" onSuccess={vi.fn()} />);

describe("AddAgentForm logos", () => {
  beforeEach(() => {
    vi.mocked(networking.getAgentCreateMetadata).mockReset().mockResolvedValue([a2aInfo]);
    vi.mocked(networking.getAgentsList).mockReset().mockResolvedValue({ agents: [] });
    vi.mocked(networking.keyListCall).mockReset().mockResolvedValue({ keys: [] });
    vi.mocked(networking.modelAvailableCall).mockReset().mockResolvedValue({ data: [] });
  });

  it("renders the modal title and agent type selection logos as images from logo_url", async () => {
    renderForm();

    const titleLogo = await screen.findByAltText("Agent logo");
    expect(titleLogo).toBeInstanceOf(HTMLImageElement);
    expect(titleLogo).toHaveAttribute("src", expect.stringContaining("assets/logos/a2a_agent.png"));

    const selectionLogo = within(await screen.findByRole("combobox", { name: "Agent Type" })).getByAltText(
      "A2A Agent logo",
    );
    expect(selectionLogo).toBeInstanceOf(HTMLImageElement);
    expect(selectionLogo).toHaveAttribute("src", expect.stringContaining("assets/logos/a2a_agent.png"));
  });

  it("labels the agent type picker so the label points at the control", async () => {
    renderForm();

    await screen.findByAltText("A2A Agent logo");

    expect(screen.getByLabelText("Agent Type")).toBe(screen.getByRole("combobox", { name: "Agent Type" }));
  });

  it("renders the option logo when the agent type dropdown is opened", async () => {
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    renderForm();

    const trigger = await screen.findByRole("combobox", { name: "Agent Type" });
    await within(trigger).findByAltText("A2A Agent logo");
    await user.click(trigger);

    const optionLogos = await screen.findAllByAltText("A2A Agent logo");
    expect(optionLogos.length).toBeGreaterThanOrEqual(2);
    optionLogos.forEach((img) => {
      expect(img).toHaveAttribute("src", expect.stringContaining("assets/logos/a2a_agent.png"));
    });
  });

  it("swaps a failing logo for a letter avatar and warns with the url", async () => {
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});
    renderForm();

    const titleLogo = await screen.findByAltText("Agent logo");
    const header = screen.getByText("Add New Agent").parentElement!;
    fireEvent.error(titleLogo);

    expect(warnSpy).toHaveBeenCalledWith(expect.stringContaining("assets/logos/a2a_agent.png"));
    expect(screen.queryByAltText("Agent logo")).not.toBeInTheDocument();
    expect(within(header).getByText("A")).toBeInTheDocument();

    const trigger = screen.getByRole("combobox", { name: "Agent Type" });
    fireEvent.error(within(trigger).getByAltText("A2A Agent logo"));
    expect(within(trigger).queryByAltText("A2A Agent logo")).not.toBeInTheDocument();
    expect(warnSpy).toHaveBeenCalledTimes(2);
    warnSpy.mockRestore();
  });

  it("includes selected MCP toolsets in the create payload", async () => {
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    vi.mocked(networking.createAgentCall).mockResolvedValue({
      agent_id: "agent-1",
      agent_name: "Test Agent",
    } as never);
    vi.mocked(networking.keyListCall).mockResolvedValue({ keys: [] });

    renderForm();
    await user.click(screen.getByRole("button", { name: "Next →" }));
    await user.click(screen.getByTestId("select-mcp-toolset"));
    await user.click(screen.getByRole("button", { name: "Next →" }));
    await user.click(screen.getByRole("button", { name: "Next →" }));
    await user.click(screen.getByText(/Skip for now/));
    await user.click(screen.getByRole("button", { name: "Create Agent →" }));

    await vi.waitFor(() => expect(networking.createAgentCall).toHaveBeenCalled());
    const [, payload] = vi.mocked(networking.createAgentCall).mock.calls[0];
    expect(payload.object_permission).toEqual({ mcp_toolsets: ["ts-1"] });
    expect(payload).not.toHaveProperty("access_group_ids");
  });

  it("includes selected access groups in the create payload", async () => {
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    vi.mocked(networking.createAgentCall)
      .mockReset()
      .mockResolvedValue({
        agent_id: "agent-1",
        agent_name: "Test Agent",
      } as never);
    vi.mocked(networking.keyListCall).mockResolvedValue({ keys: [] });

    renderForm();
    await user.click(screen.getByRole("button", { name: "Next →" }));
    await user.click(screen.getByTestId("select-access-group"));
    await user.click(screen.getByRole("button", { name: "Next →" }));
    await user.click(screen.getByRole("button", { name: "Next →" }));
    await user.click(screen.getByText(/Skip for now/));
    await user.click(screen.getByRole("button", { name: "Create Agent →" }));

    await vi.waitFor(() => expect(networking.createAgentCall).toHaveBeenCalled());
    const [, payload] = vi.mocked(networking.createAgentCall).mock.calls[0];
    expect(payload.access_group_ids).toEqual(["ag-1", "ag-2"]);
  });
});
