import { describe, it, expect, vi, beforeEach } from "vitest";
import userEvent, { PointerEventsCheckLevel } from "@testing-library/user-event";
import { fireEvent, renderWithProviders, screen, waitFor, within } from "../../../../../../tests/test-utils";
import { ApiError } from "@/lib/http/client";
import { AccessGroupEditModal } from "./AccessGroupEditModal";
import { AccessGroupResponse } from "@/app/(dashboard)/hooks/accessGroups/useAccessGroups";
import { NO_MCP_SERVERS_SENTINEL } from "@/components/mcp_tools/constants";
import * as networking from "@/components/networking";

const mutateAsync = vi.fn();

vi.mock("@/app/(dashboard)/hooks/accessGroups/useEditAccessGroup", () => ({
  useEditAccessGroup: () => ({ mutateAsync, isPending: false }),
}));

vi.mock("@/app/(dashboard)/hooks/agents/useAgents", () => ({
  useAgents: () => ({ data: { agents: [{ agent_id: "agent-1", agent_name: "Support Bot" }] } }),
}));

const manyServers = Array.from({ length: 20 }, (_, i) => ({
  server_id: `srv-${i + 1}`,
  server_name: `Server ${i + 1}`,
}));

vi.mock("@/app/(dashboard)/hooks/mcpServers/useMCPServers", () => ({
  useMCPServers: () => ({ data: [{ server_id: "srv-1", server_name: "Files" }, ...manyServers.slice(1)] }),
}));

vi.mock("@/components/ModelSelect/ModelSelect", () => ({
  ModelSelect: ({ value, onChange }: { value: string[]; onChange: (next: string[]) => void }) => (
    <button type="button" aria-label="model-select" onClick={() => onChange([...(value ?? []), "gpt-4"])}>
      {(value ?? []).join(",")}
    </button>
  ),
}));

vi.mock("@/components/networking");

vi.mock("@/components/skills/SkillSelector", () => ({
  default: ({ value, onChange }: { value?: string[]; onChange: (next: string[]) => void }) => (
    <div>
      <button type="button" aria-label="skill-select" onClick={() => onChange([...(value ?? []), "private-plugin"])}>
        {(value ?? []).join(",")}
      </button>
      <button type="button" aria-label="skill-clear" onClick={() => onChange([])} />
    </div>
  ),
}));

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({ accessToken: "sk-test" }),
}));

vi.mock("@/lib/toast", () => ({
  toast: { success: vi.fn(), fromError: vi.fn(), error: vi.fn() },
}));

const setup = () => userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
type User = ReturnType<typeof setup>;

const accessGroup: AccessGroupResponse = {
  access_group_id: "ag-1",
  access_group_name: "Engineering",
  description: "Engineers",
  access_model_names: ["gpt-4"],
  access_mcp_server_ids: ["srv-1"],
  mcp_tool_permissions: { "srv-1": ["read_file"] },
  access_agent_ids: ["agent-1"],
  access_skill_names: ["old-plugin"],
  access_vector_store_ids: ["store-old"],
  access_vector_stores: [{ id: "store-old", name: "Old store" }],
  assigned_team_ids: [],
  assigned_key_ids: [],
  access_mcp_servers: [{ id: "srv-1", name: "Server One" }],
  access_agents: [{ id: "agent-1", name: "Agent One" }],
  assigned_teams: [],
  assigned_keys: [],
  created_at: "2024-01-01T00:00:00Z",
  created_by: "user-1",
  updated_at: "2024-01-02T00:00:00Z",
  updated_by: "user-1",
};

const renderModal = (data: AccessGroupResponse = accessGroup) =>
  renderWithProviders(<AccessGroupEditModal visible accessGroup={data} onCancel={vi.fn()} />);

const save = async (user: User) => user.click(screen.getByRole("button", { name: "Save Changes" }));

const variables = () =>
  mutateAsync.mock.calls.at(-1)?.[0] as { accessGroupId: string; params: Record<string, unknown> };

const pickVectorStore = async (user: User, label: string) => {
  await screen.findByLabelText("Old store (store-old)");
  await user.click(screen.getByLabelText("Allowed Vector Stores"));
  await user.click(await screen.findByRole("option", { name: (optionName) => optionName.includes(label) }));
  await user.keyboard("{Escape}");
};

describe("AccessGroupEditModal submit payload", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mutateAsync.mockResolvedValue({});
    vi.mocked(networking.fetchMCPToolsets).mockResolvedValue([]);
    vi.mocked(networking.vectorStoreListCall).mockResolvedValue({
      data: [
        { vector_store_id: "store-old", vector_store_name: "Old store" },
        { vector_store_id: "store-new", vector_store_name: "New store" },
      ],
    });
    vi.mocked(networking.fetchMCPAccessGroups).mockResolvedValue([]);
    vi.mocked(networking.fetchMCPServers).mockResolvedValue([
      { server_id: "srv-1", server_name: "Files", alias: "Files" },
    ]);
    vi.mocked(networking.listMCPTools).mockResolvedValue({
      tools: [
        { name: "read_file", description: "Read a file" },
        { name: "write_file", description: "Write a file" },
      ],
      error: false,
    });
  });

  it("sends exactly the antd payload for an untouched save", async () => {
    const user = setup();
    renderModal();
    await screen.findByDisplayValue("Engineering");

    await save(user);

    await waitFor(() => expect(mutateAsync).toHaveBeenCalled());

    expect(mutateAsync).toHaveBeenCalledTimes(1);
    expect(variables().accessGroupId).toBe("ag-1");
    expect(variables().params).toStrictEqual({
      access_group_name: "Engineering",
      description: "Engineers",
      access_model_names: undefined,
      access_mcp_server_ids: undefined,
      access_agent_ids: undefined,
      access_skill_names: undefined,
      access_vector_store_ids: undefined,
    });
  });

  it("sends the skills picked on the Skills tab", async () => {
    const user = setup();
    renderModal();
    await screen.findByDisplayValue("Engineering");

    await user.click(screen.getByRole("tab", { name: /Skills/ }));
    await user.click(screen.getByLabelText("skill-select"));
    await save(user);

    await waitFor(() => expect(mutateAsync).toHaveBeenCalled());
    expect(variables().params.access_skill_names).toStrictEqual(["old-plugin", "private-plugin"]);
    expect(variables().params.access_agent_ids).toBeUndefined();
  });

  it("sends an empty list when every skill is removed on the Skills tab", async () => {
    const user = setup();
    renderModal();
    await screen.findByDisplayValue("Engineering");

    await user.click(screen.getByRole("tab", { name: /Skills/ }));
    await user.click(screen.getByLabelText("skill-clear"));
    await save(user);

    await waitFor(() => expect(mutateAsync).toHaveBeenCalled());
    expect(variables().params.access_skill_names).toStrictEqual([]);
  });

  it("sends the vector stores picked on the Vector Stores tab", async () => {
    const user = setup();
    renderModal();
    await screen.findByDisplayValue("Engineering");

    await user.click(screen.getByRole("tab", { name: /Vector Stores/ }));
    await pickVectorStore(user, "New store (store-new)");
    await save(user);

    await waitFor(() => expect(mutateAsync).toHaveBeenCalled());
    expect(variables().params.access_vector_store_ids).toStrictEqual(["store-old", "store-new"]);
    expect(variables().params.access_skill_names).toBeUndefined();
  });

  it("ties the vector store picker to its label and to the text that explains the limit", async () => {
    const user = setup();
    renderModal();
    await screen.findByDisplayValue("Engineering");

    await user.click(screen.getByRole("tab", { name: /Vector Stores/ }));

    expect(screen.getByLabelText("Allowed Vector Stores")).toHaveAccessibleDescription(
      /adding one here limits a team or key that has no limit today/,
    );
  });

  it("sends the saved vector stores unchanged when the tab is opened and nothing is picked", async () => {
    const user = setup();
    renderModal();
    await screen.findByDisplayValue("Engineering");

    await user.click(screen.getByRole("tab", { name: /Vector Stores/ }));
    await screen.findByLabelText("Old store (store-old)");
    await save(user);

    await waitFor(() => expect(mutateAsync).toHaveBeenCalled());
    expect(variables().params.access_vector_store_ids).toStrictEqual(["store-old"]);
  });

  it("keeps a saved vector store that the store list no longer returns", async () => {
    const user = setup();
    renderModal({ ...accessGroup, access_vector_store_ids: ["retired-store", "store-old"] });
    await screen.findByDisplayValue("Engineering");

    await user.click(screen.getByRole("tab", { name: /Vector Stores/ }));
    expect(await screen.findByLabelText("retired-store")).toHaveAttribute("data-slot", "combobox-chip");
    await pickVectorStore(user, "New store (store-new)");
    await save(user);

    await waitFor(() => expect(mutateAsync).toHaveBeenCalled());
    expect(variables().params.access_vector_store_ids).toStrictEqual(["retired-store", "store-old", "store-new"]);
  });

  it("sends an empty list when every vector store is removed on the Vector Stores tab", async () => {
    const user = setup();
    renderModal();
    await screen.findByDisplayValue("Engineering");

    await user.click(screen.getByRole("tab", { name: /Vector Stores/ }));
    await user.click(within(await screen.findByLabelText("Old store (store-old)")).getByRole("button"));
    await save(user);

    await waitFor(() => expect(mutateAsync).toHaveBeenCalled());
    expect(variables().params.access_vector_store_ids).toStrictEqual([]);
  });

  it("sends a tab's field only once that tab has been visited", async () => {
    const user = setup();
    renderModal();
    await screen.findByDisplayValue("Engineering");

    await user.click(screen.getByRole("tab", { name: /MCP Servers/ }));
    await user.click(screen.getByRole("tab", { name: /Agents/ }));
    await user.click(screen.getByRole("tab", { name: /General Info/ }));
    await save(user);

    await waitFor(() => expect(mutateAsync).toHaveBeenCalled());
    expect(variables().params).toStrictEqual({
      access_group_name: "Engineering",
      description: "Engineers",
      access_model_names: undefined,
      access_mcp_server_ids: ["srv-1"],
      access_agent_ids: ["agent-1"],
      access_skill_names: undefined,
      access_vector_store_ids: undefined,
    });
  });

  it("coerces a null description to an empty string", async () => {
    const user = setup();
    renderModal({ ...accessGroup, description: null });
    await screen.findByDisplayValue("Engineering");

    await save(user);

    await waitFor(() => expect(mutateAsync).toHaveBeenCalled());
    expect(variables().params.description).toBe("");
  });

  it("does not trim surrounding whitespace from the group name", async () => {
    const user = setup();
    renderModal();
    const nameInput = await screen.findByDisplayValue("Engineering");

    await user.clear(nameInput);
    fireEvent.change(nameInput, { target: { value: "  Padded  " } });
    await save(user);

    await waitFor(() => expect(mutateAsync).toHaveBeenCalled());
    expect(variables().params.access_group_name).toBe("  Padded  ");
  });

  it("never sends server-only fields from the loaded record", async () => {
    const user = setup();
    renderModal();
    await screen.findByDisplayValue("Engineering");

    await save(user);

    await waitFor(() => expect(mutateAsync).toHaveBeenCalled());
    expect(variables().params).not.toHaveProperty("access_group_id");
    expect(variables().params).not.toHaveProperty("created_at");
    expect(variables().params).not.toHaveProperty("assigned_team_ids");
    expect(variables().params).not.toHaveProperty("assigned_key_ids");
  });

  it("does not submit when the group name is cleared", async () => {
    const user = setup();
    renderModal();
    const nameInput = await screen.findByDisplayValue("Engineering");

    await user.clear(nameInput);
    await save(user);

    expect(await screen.findByText("Please enter the access group name")).toBeInTheDocument();
    expect(mutateAsync).not.toHaveBeenCalled();
  });

  it("submits once when Enter is pressed in the name field and locks duplicate Enter presses", async () => {
    const user = setup();
    let resolveEdit: () => void = () => {};
    mutateAsync.mockImplementation(
      () =>
        new Promise<void>((resolve) => {
          resolveEdit = resolve;
        }),
    );
    renderModal();
    const nameInput = await screen.findByDisplayValue("Engineering");

    await user.type(nameInput, "{Enter}");
    await waitFor(() => expect(mutateAsync).toHaveBeenCalledTimes(1));

    await user.type(nameInput, "{Enter}");
    expect(mutateAsync).toHaveBeenCalledTimes(1);

    resolveEdit();
  });

  it("sends the edited tool checklist as mcp_tool_permissions, an emptied one as an explicit []", async () => {
    const user = setup();
    renderModal();
    await screen.findByDisplayValue("Engineering");

    await user.click(screen.getByRole("tab", { name: /MCP Servers/ }));
    await user.click(await screen.findByRole("radio", { name: "Flat List" }));
    await user.click(await screen.findByRole("checkbox", { name: "read_file" }));
    await save(user);

    await waitFor(() => expect(mutateAsync).toHaveBeenCalled());
    expect(variables().params.mcp_tool_permissions).toStrictEqual({ "srv-1": [] });
  });

  it("renders each selected MCP server as its own removable chip and drops one on remove", async () => {
    const user = setup();
    renderModal();
    await screen.findByDisplayValue("Engineering");

    await user.click(screen.getByRole("tab", { name: /MCP Servers/ }));
    const chip = await screen.findByLabelText("Files");
    expect(chip).toHaveAttribute("data-slot", "combobox-chip");
    expect(screen.queryByText("srv-1")).not.toBeInTheDocument();

    await user.click(within(chip).getByRole("button"));
    await save(user);

    await waitFor(() => expect(mutateAsync).toHaveBeenCalled());
    expect(variables().params.access_mcp_server_ids).toStrictEqual([]);
  });

  it("keeps a group whose servers were all deleted blocked, without showing the marker as a server", async () => {
    const user = setup();
    renderModal({ ...accessGroup, access_mcp_server_ids: [NO_MCP_SERVERS_SENTINEL], mcp_tool_permissions: {} });
    await screen.findByDisplayValue("Engineering");

    await user.click(screen.getByRole("tab", { name: /MCP Servers/ }));
    expect(screen.queryByText(NO_MCP_SERVERS_SENTINEL)).not.toBeInTheDocument();
    await save(user);

    await waitFor(() => expect(mutateAsync).toHaveBeenCalled());
    expect(variables().params.access_mcp_server_ids).toStrictEqual([NO_MCP_SERVERS_SENTINEL]);
  });

  it("keeps 20 selected MCP servers as separate chips instead of one joined string", async () => {
    const user = setup();
    renderModal({ ...accessGroup, access_mcp_server_ids: manyServers.map((s) => s.server_id) });
    await screen.findByDisplayValue("Engineering");

    await user.click(screen.getByRole("tab", { name: /MCP Servers/ }));
    await screen.findByLabelText("Server 20");
    const chips = screen.getAllByLabelText(/^(Files|Server \d+)$/);
    expect(chips).toHaveLength(20);
    expect(chips.map((chip) => chip.textContent)).toStrictEqual([
      "Files",
      ...manyServers.slice(1).map((s) => s.server_name),
    ]);
    expect(screen.queryByText(/Server 2, Server 3/)).not.toBeInTheDocument();

    await user.click(within(screen.getByLabelText("Server 7")).getByRole("button"));
    await save(user);

    await waitFor(() => expect(mutateAsync).toHaveBeenCalled());
    expect(variables().params.access_mcp_server_ids).toStrictEqual(
      manyServers.map((s) => s.server_id).filter((id) => id !== "srv-7"),
    );
  });

  it("sends models chosen on the Models tab", async () => {
    const user = setup();
    renderModal({ ...accessGroup, access_model_names: [] });
    await screen.findByDisplayValue("Engineering");

    await user.click(screen.getByRole("tab", { name: /Models/ }));
    await user.click(await screen.findByLabelText("model-select"));
    await save(user);

    await waitFor(() => expect(mutateAsync).toHaveBeenCalled());
    expect(variables().params.access_model_names).toStrictEqual(["gpt-4"]);
  });

  it("blocks Cancel, close button, and Escape while saving", async () => {
    const user = setup();
    const onCancel = vi.fn();
    let resolveEdit: () => void = () => {};
    mutateAsync.mockImplementation(
      () =>
        new Promise<void>((resolve) => {
          resolveEdit = resolve;
        }),
    );

    renderWithProviders(<AccessGroupEditModal visible accessGroup={accessGroup} onCancel={onCancel} />);
    await screen.findByDisplayValue("Engineering");

    const saveButton = screen.getByRole("button", { name: "Save Changes" });
    const cancelButton = screen.getByRole("button", { name: "Cancel" });
    await user.click(saveButton);

    await waitFor(() => expect(mutateAsync).toHaveBeenCalledTimes(1));
    expect(saveButton).toBeDisabled();
    expect(saveButton).toHaveAttribute("aria-busy", "true");
    expect(cancelButton).toBeDisabled();
    expect(screen.queryByRole("button", { name: /close/i })).not.toBeInTheDocument();

    await user.keyboard("{Escape}");
    expect(onCancel).not.toHaveBeenCalled();

    resolveEdit();
    await waitFor(() => expect(onCancel).toHaveBeenCalledTimes(1));
  });

  it("maps server field errors to Group Name and renders unmapped errors inline while preserving edits", async () => {
    const user = setup();
    mutateAsync.mockRejectedValueOnce(
      new ApiError("Validation failed", 422, {
        detail: [{ loc: ["body", "access_group_name"], msg: "Duplicate access group name" }],
      }),
    );

    renderModal();
    const nameInput = await screen.findByDisplayValue("Engineering");
    fireEvent.change(nameInput, { target: { value: "Existing Group" } });
    await save(user);

    expect(await screen.findByText("Duplicate access group name")).toBeInTheDocument();
    expect(nameInput).toHaveAttribute("aria-invalid", "true");
    expect(nameInput).toHaveValue("Existing Group");

    mutateAsync.mockRejectedValueOnce(new ApiError("Database offline", 500, { detail: "Database offline" }));
    await save(user);

    expect(await screen.findByRole("alert")).toHaveTextContent("Database offline");
    expect(nameInput).toHaveValue("Existing Group");
  });
});
