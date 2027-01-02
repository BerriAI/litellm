import { describe, it, expect, vi, beforeEach } from "vitest";
import userEvent, { PointerEventsCheckLevel } from "@testing-library/user-event";
import { fireEvent, renderWithProviders, screen, waitFor } from "../../../../../../tests/test-utils";
import { ApiError } from "@/lib/http/client";
import { EditProjectModal } from "./EditProjectModal";
import { ProjectResponse } from "@/app/(dashboard)/hooks/projects/useProjects";

const mutateAsync = vi.fn();

vi.mock("@/app/(dashboard)/hooks/projects/useUpdateProject", () => ({
  useUpdateProject: () => ({ mutateAsync, isPending: false }),
}));

const mockUseAuthorized = vi.fn();
vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => mockUseAuthorized(),
}));

vi.mock("@/app/(dashboard)/hooks/teams/useTeams", () => ({
  useTeams: () => ({
    data: [{ team_id: "team-1", team_alias: "Engineering", models: ["gpt-4"] }],
    isLoading: false,
  }),
}));

vi.mock("@/components/organisms/create_key_button", () => ({
  fetchTeamModels: vi.fn().mockResolvedValue([]),
}));

vi.mock("@/components/networking", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/components/networking")>()),
  getGuardrailsList: vi.fn().mockResolvedValue({ guardrails: [{ guardrail_name: "pii-guard" }] }),
}));

vi.mock("@/components/key_team_helpers/fetch_available_models_team_key", () => ({
  getModelDisplayName: (model: string) => model,
}));

vi.mock("@/lib/toast", () => ({
  toast: { success: vi.fn(), fromError: vi.fn(), error: vi.fn() },
}));

const setup = () => userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
type User = ReturnType<typeof setup>;

const project: ProjectResponse = {
  project_id: "proj-1",
  project_alias: "My Project",
  description: "A test project",
  team_id: "team-1",
  budget_id: null,
  metadata: {
    owner: "platform",
    guardrails: ["pii-guard"],
    model_rpm_limit: { "gpt-4": 20 },
    model_tpm_limit: { "gpt-4": 100 },
    model_itpm_limit: { "gpt-4": 60 },
    model_otpm_limit: { "gpt-4": 40 },
  },
  models: ["gpt-4"],
  spend: 10,
  model_spend: null,
  model_rpm_limit: null,
  model_tpm_limit: null,
  blocked: false,
  object_permission_id: null,
  created_at: "2024-01-01T00:00:00Z",
  created_by: "user-1",
  updated_at: "2024-01-02T00:00:00Z",
  updated_by: "user-1",
  litellm_budget_table: { max_budget: 50 },
} as unknown as ProjectResponse;

const renderModal = (data: ProjectResponse = project) =>
  renderWithProviders(<EditProjectModal isOpen project={data} onClose={vi.fn()} />);

const save = async (user: User) => user.click(screen.getByRole("button", { name: /save changes/i }));

const variables = () => mutateAsync.mock.calls.at(-1)?.[0] as { projectId: string; params: Record<string, unknown> };

describe("EditProjectModal submit payload", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mutateAsync.mockResolvedValue({});
    mockUseAuthorized.mockReturnValue({ accessToken: "test-token", userId: "u-1", userRole: "Admin" });
  });

  it("sends exactly the antd payload for an untouched save", async () => {
    const user = setup();
    renderModal();
    await screen.findByDisplayValue("My Project");

    await save(user);

    await waitFor(() => expect(mutateAsync).toHaveBeenCalled());

    expect(mutateAsync).toHaveBeenCalledTimes(1);
    expect(variables().projectId).toBe("proj-1");
    expect(variables().params).toStrictEqual({
      project_alias: "My Project",
      description: "A test project",
      models: ["gpt-4"],
      max_budget: 50,
      blocked: false,
      team_id: "team-1",
    });
  });

  it("should send an explicit clear after blanking a saved budget", async () => {
    const user = setup();
    renderModal();

    const budgetInput = screen.getByRole("spinbutton", { name: "Max Budget (USD)" });
    await user.clear(budgetInput);
    await user.tab();
    expect(budgetInput).toHaveValue(null);
    await save(user);

    await waitFor(() => expect(mutateAsync).toHaveBeenCalled());
    expect(JSON.parse(JSON.stringify(variables().params))).toMatchObject({ max_budget: null });
  });

  it("includes the advanced fields once Advanced Settings has been opened, even after collapsing it again", async () => {
    const user = setup();
    renderModal();
    await screen.findByDisplayValue("My Project");

    await user.click(screen.getByText("Advanced Settings"));
    await screen.findByText("Model-Specific Limits");
    await user.click(screen.getByText("Advanced Settings"));
    await save(user);

    await waitFor(() => expect(mutateAsync).toHaveBeenCalled());
    expect(variables().params).toStrictEqual({
      project_alias: "My Project",
      description: "A test project",
      models: ["gpt-4"],
      max_budget: 50,
      blocked: false,
      guardrails: ["pii-guard"],
      model_rpm_limit: { "gpt-4": 20 },
      model_tpm_limit: { "gpt-4": 100 },
      model_itpm_limit: { "gpt-4": 60 },
      model_otpm_limit: { "gpt-4": 40 },
      metadata: { owner: "platform" },
      team_id: "team-1",
    });
  });

  it("never sends server-only fields from the loaded record", async () => {
    const user = setup();
    renderModal();
    await screen.findByDisplayValue("My Project");

    await save(user);

    await waitFor(() => expect(mutateAsync).toHaveBeenCalled());
    expect(variables().params).not.toHaveProperty("created_at");
    expect(variables().params).not.toHaveProperty("updated_at");
    expect(variables().params).not.toHaveProperty("project_id");
    expect(variables().params).not.toHaveProperty("spend");
    expect(variables().params).not.toHaveProperty("budget_id");
    expect(variables().params).not.toHaveProperty("litellm_budget_table");
  });

  it("keeps the internal metadata keys out of user metadata", async () => {
    const user = setup();
    renderModal();
    await screen.findByDisplayValue("My Project");

    await user.click(screen.getByText("Advanced Settings"));
    await screen.findByText("Model-Specific Limits");
    await save(user);

    await waitFor(() => expect(mutateAsync).toHaveBeenCalled());
    expect(variables().params.metadata).toStrictEqual({ owner: "platform" });
  });

  it("keeps the stored per-model batch enqueued limits when saving after opening Advanced Settings", async () => {
    const user = setup();
    renderModal({
      ...project,
      metadata: { ...project.metadata, model_batch_enqueued_token_limit: { "gpt-4": 1000 } },
    } as unknown as ProjectResponse);
    await screen.findByDisplayValue("My Project");

    await user.click(screen.getByText("Advanced Settings"));
    await screen.findByText("Model-Specific Limits");
    await save(user);

    await waitFor(() => expect(mutateAsync).toHaveBeenCalled());
    expect(variables().params.metadata).toStrictEqual({
      owner: "platform",
      model_batch_enqueued_token_limit: { "gpt-4": 1000 },
    });
  });

  it("sends the per-model batch enqueued limit edited in its model limit row", async () => {
    const user = setup();
    renderModal({
      ...project,
      metadata: { ...project.metadata, model_batch_enqueued_token_limit: { "gpt-4": 1000 } },
    } as unknown as ProjectResponse);
    await screen.findByDisplayValue("My Project");

    await user.click(screen.getByText("Advanced Settings"));
    const batchLimit = await screen.findByLabelText("Batch Enqueued Token Limit");
    expect(batchLimit).toHaveValue(1000);
    fireEvent.change(batchLimit, { target: { value: "2500" } });
    await save(user);

    await waitFor(() => expect(mutateAsync).toHaveBeenCalled());
    expect(variables().params.metadata).toStrictEqual({
      owner: "platform",
      model_batch_enqueued_token_limit: { "gpt-4": 2500 },
    });
  });

  it("drops the per-model batch enqueued limit once its model limit row is removed", async () => {
    const user = setup();
    renderModal({
      ...project,
      metadata: { ...project.metadata, model_batch_enqueued_token_limit: { "gpt-4": 1000 } },
    } as unknown as ProjectResponse);
    await screen.findByDisplayValue("My Project");

    await user.click(screen.getByText("Advanced Settings"));
    await screen.findByText("Model-Specific Limits");
    await user.click(screen.getByRole("button", { name: "Remove model limit 1" }));
    await save(user);

    await waitFor(() => expect(mutateAsync).toHaveBeenCalled());
    expect(variables().params.metadata).toStrictEqual({ owner: "platform" });
  });

  it("blocks the save when the per-model batch enqueued limit is not a whole number above 0", async () => {
    const user = setup();
    renderModal({
      ...project,
      metadata: { ...project.metadata, model_batch_enqueued_token_limit: { "gpt-4": 1000 } },
    } as unknown as ProjectResponse);
    await screen.findByDisplayValue("My Project");

    await user.click(screen.getByText("Advanced Settings"));
    const batchLimit = await screen.findByLabelText("Batch Enqueued Token Limit");
    fireEvent.change(batchLimit, { target: { value: "0" } });
    await save(user);

    expect(await screen.findByText("Enter a whole number above 0")).toBeInTheDocument();
    expect(mutateAsync).not.toHaveBeenCalled();
  });

  it("keeps the stored per-model batch enqueued limit when a team admin removes its model limit row", async () => {
    mockUseAuthorized.mockReturnValue({ accessToken: "test-token", userId: "u-2", userRole: "Internal User" });
    const user = setup();
    renderModal({
      ...project,
      metadata: { ...project.metadata, model_batch_enqueued_token_limit: { "gpt-4": 1000 } },
    } as unknown as ProjectResponse);
    await screen.findByDisplayValue("My Project");

    await user.click(screen.getByText("Advanced Settings"));
    expect(await screen.findByLabelText("Batch Enqueued Token Limit")).toBeDisabled();
    await user.click(screen.getByRole("button", { name: "Remove model limit 1" }));
    await save(user);

    await waitFor(() => expect(mutateAsync).toHaveBeenCalled());
    expect(variables().params).toMatchObject({ model_tpm_limit: {}, model_rpm_limit: {} });
    expect(variables().params.metadata).toStrictEqual({
      owner: "platform",
      model_batch_enqueued_token_limit: { "gpt-4": 1000 },
    });
  });

  it("blocks the save when the project name is cleared", async () => {
    const user = setup();
    renderModal();

    await user.clear(screen.getByLabelText("Project Name"));
    await save(user);

    expect(await screen.findByText("Please enter a project name")).toBeInTheDocument();
    expect(mutateAsync).not.toHaveBeenCalled();
  });

  it("sends an edited project name", async () => {
    const user = setup();
    renderModal();
    const nameInput = await screen.findByDisplayValue("My Project");

    await user.clear(nameInput);
    fireEvent.change(nameInput, { target: { value: "Renamed" } });
    await save(user);

    await waitFor(() => expect(mutateAsync).toHaveBeenCalled());
    expect(variables().params.project_alias).toBe("Renamed");
  });

  it("omits max_budget when the project has no budget row", async () => {
    const user = setup();
    renderModal({ ...project, litellm_budget_table: null } as unknown as ProjectResponse);
    await screen.findByDisplayValue("My Project");

    await save(user);

    await waitFor(() => expect(mutateAsync).toHaveBeenCalled());
    expect(variables().params.max_budget).toBeUndefined();
  });

  it("omits guardrails, limits and metadata for a project with empty metadata", async () => {
    const user = setup();
    renderModal({ ...project, metadata: null } as unknown as ProjectResponse);
    await screen.findByDisplayValue("My Project");

    await save(user);

    await waitFor(() => expect(mutateAsync).toHaveBeenCalled());
    expect(variables().params).not.toHaveProperty("guardrails");
    expect(variables().params).not.toHaveProperty("model_rpm_limit");
    expect(variables().params).not.toHaveProperty("model_tpm_limit");
    expect(variables().params).not.toHaveProperty("model_itpm_limit");
    expect(variables().params).not.toHaveProperty("model_otpm_limit");
    expect(variables().params).not.toHaveProperty("metadata");
  });

  it("sends empty limit maps once the model limit row is removed, so the stored limits are cleared", async () => {
    const user = setup();
    renderModal();
    await screen.findByDisplayValue("My Project");

    await user.click(screen.getByText("Advanced Settings"));
    await screen.findByText("Model-Specific Limits");
    await user.click(screen.getByRole("button", { name: "Remove model limit 1" }));
    await save(user);

    await waitFor(() => expect(mutateAsync).toHaveBeenCalled());
    expect(variables().params.model_itpm_limit).toStrictEqual({});
    expect(variables().params.model_otpm_limit).toStrictEqual({});
    expect(variables().params.model_tpm_limit).toStrictEqual({});
    expect(variables().params.model_rpm_limit).toStrictEqual({});
    expect(variables().params.metadata).toStrictEqual({ owner: "platform" });
  });

  it("sends an empty input TPM map when only that field is blanked on a row that keeps its other limits", async () => {
    const user = setup();
    renderModal();
    await screen.findByDisplayValue("My Project");

    await user.click(screen.getByText("Advanced Settings"));
    await screen.findByText("Model-Specific Limits");
    await user.clear(screen.getByLabelText("Input TPM Limit"));
    await save(user);

    await waitFor(() => expect(mutateAsync).toHaveBeenCalled());
    expect(variables().params.model_itpm_limit).toStrictEqual({});
    expect(variables().params.model_otpm_limit).toStrictEqual({ "gpt-4": 40 });
    expect(variables().params.model_tpm_limit).toStrictEqual({ "gpt-4": 100 });
  });

  it("sends an empty metadata object once the last metadata row is removed", async () => {
    const user = setup();
    renderModal({ ...project, metadata: { owner: "platform" } } as unknown as ProjectResponse);
    await screen.findByDisplayValue("My Project");

    await user.click(screen.getByText("Advanced Settings"));
    await screen.findByText("Metadata");
    await user.click(screen.getByRole("button", { name: "Remove metadata pair 1" }));
    await save(user);

    await waitFor(() => expect(mutateAsync).toHaveBeenCalled());
    expect(variables().params.metadata).toStrictEqual({});
  });

  it("round-trips input and output-only model limits from project metadata", async () => {
    const user = setup();
    renderModal({
      ...project,
      metadata: {
        model_itpm_limit: { "input-model": 150 },
        model_otpm_limit: { "output-model": 250 },
      },
    } as unknown as ProjectResponse);
    await screen.findByDisplayValue("My Project");

    await user.click(screen.getByText("Advanced Settings"));
    await screen.findByText("Model-Specific Limits");
    await save(user);

    await waitFor(() => expect(mutateAsync).toHaveBeenCalled());
    expect(variables().params.model_itpm_limit).toStrictEqual({ "input-model": 150 });
    expect(variables().params.model_otpm_limit).toStrictEqual({ "output-model": 250 });
    expect(variables().params.metadata).toStrictEqual({});
  });

  it("locks submit and blocks Cancel and Escape while saving", async () => {
    const user = setup();
    const onClose = vi.fn();
    let resolveUpdate: () => void = () => {};
    mutateAsync.mockImplementation(
      () =>
        new Promise<void>((resolve) => {
          resolveUpdate = resolve;
        }),
    );

    renderWithProviders(<EditProjectModal isOpen project={project} onClose={onClose} />);
    await screen.findByDisplayValue("My Project");

    const saveButton = screen.getByRole("button", { name: /save changes/i });
    const cancelButton = screen.getByRole("button", { name: /cancel/i });
    await user.click(saveButton);

    await waitFor(() => expect(mutateAsync).toHaveBeenCalledTimes(1));
    expect(saveButton).toBeDisabled();
    expect(saveButton).toHaveAttribute("aria-busy", "true");
    expect(cancelButton).toBeDisabled();
    expect(screen.queryByRole("button", { name: /close/i })).not.toBeInTheDocument();

    await user.keyboard("{Escape}");
    expect(onClose).not.toHaveBeenCalled();

    resolveUpdate();
    await waitFor(() => expect(onClose).toHaveBeenCalledTimes(1));
  });

  it("maps server field errors to the field and shows unmapped errors inline while preserving edits", async () => {
    const user = setup();
    mutateAsync.mockRejectedValueOnce(
      new ApiError("Validation failed", 422, {
        detail: [{ loc: ["body", "project_alias"], msg: "Project name already taken" }],
      }),
    );

    renderModal();
    const nameInput = await screen.findByDisplayValue("My Project");
    fireEvent.change(nameInput, { target: { value: "Taken Name" } });
    await save(user);

    expect(await screen.findByText("Project name already taken")).toBeInTheDocument();
    expect(nameInput).toHaveAttribute("aria-invalid", "true");
    expect(nameInput).toHaveValue("Taken Name");

    mutateAsync.mockRejectedValueOnce(new ApiError("Server timeout", 500, { detail: "Server timeout" }));
    await save(user);

    expect(await screen.findByRole("alert")).toHaveTextContent("Server timeout");
    expect(nameInput).toHaveValue("Taken Name");
  });
});
