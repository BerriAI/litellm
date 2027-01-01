import { useState } from "react";
import { fireEvent, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders } from "../../../tests/test-utils";
import EditMembership from "./EditMembership";

const onSubmit = vi.fn();

const roleOptions = [
  { label: "Admin", value: "admin" },
  { label: "User", value: "user" },
];

const additionalFields = [
  { name: "max_budget_in_team", label: "Team Member Budget (USD)", type: "numerical" as const, step: 0.01, min: 0 },
  { name: "budget_duration", label: "Budget Reset Period", type: "budget-duration" as const },
  { name: "tpm_limit", label: "Team Member TPM Limit", type: "numerical" as const, step: 1, min: 0 },
  { name: "rpm_limit", label: "Team Member RPM Limit", type: "numerical" as const, step: 1, min: 0 },
  {
    name: "allowed_models",
    label: "Allowed Models",
    type: "multi-select" as const,
    options: [
      { label: "gpt-4o", value: "gpt-4o" },
      { label: "claude", value: "claude" },
    ],
  },
];

const teamMemberConfig = { title: "Edit Member", showEmail: true, showUserId: true, roleOptions, additionalFields };

const tempBudgetConfig = {
  ...teamMemberConfig,
  additionalFields: [
    ...additionalFields,
    { name: "temp_budget_increase", label: "Temporary Budget Increase (USD)", type: "numerical" as const, step: 0.01 },
    { name: "temp_budget_expiry", label: "Temporary Budget Expiry (UTC)", type: "utc-datetime" as const },
  ],
};

const TEMP_BUDGET_PAIR_MESSAGE = "Set both a temporary budget increase and its expiry, or neither";

const cappedMember = { user_id: "u1", user_email: "a@b.com", role: "user", max_budget_in_team: 10 };

const tempBudgetMember = {
  user_id: "u1",
  user_email: "a@b.com",
  role: "user",
  temp_budget_increase: 25,
  temp_budget_expiry: "2030-01-02T03:04:00Z",
};

const orgMemberConfig = { title: "Edit Member", showEmail: true, showUserId: true, roleOptions };

type Member = Record<string, unknown>;

const renderEdit = (config: object, initialData: Member) =>
  renderWithProviders(
    <EditMembership
      visible
      onCancel={vi.fn()}
      onSubmit={onSubmit}
      mode="edit"
      config={config as never}
      initialData={initialData as never}
    />,
  );

const save = () => fireEvent.click(screen.getByRole("button", { name: "Save Changes" }));

const submitted = (): Record<string, unknown> => onSubmit.mock.calls[0][0] as Record<string, unknown>;

describe("EditMembership submit payload", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("submits only the fields the config renders, never the rest of the member record", async () => {
    renderEdit(teamMemberConfig, {
      user_id: "u1",
      user_email: "a@b.com",
      role: "user",
      max_budget_in_team: 12.5,
      budget_duration: "24h",
      tpm_limit: 100,
      rpm_limit: 20,
      allowed_models: ["gpt-4o"],
      spend: 3.21,
      team_id: "t1",
      created_at: "2026-01-01T00:00:00Z",
    });

    save();

    await waitFor(() => expect(onSubmit).toHaveBeenCalledOnce());
    expect(submitted()).toStrictEqual({
      user_email: "a@b.com",
      user_id: "u1",
      role: "user",
      max_budget_in_team: 12.5,
      budget_duration: "24h",
      tpm_limit: 100,
      rpm_limit: 20,
      allowed_models: ["gpt-4o"],
    });
  });

  it("keeps the edited member's email and user id when someone types over them", async () => {
    renderEdit(teamMemberConfig, { user_id: "u1", user_email: "a@b.com", role: "user" });

    const user = userEvent.setup();
    const replaceAll = { initialSelectionStart: 0, initialSelectionEnd: Number.MAX_SAFE_INTEGER };
    await user.type(screen.getByLabelText("Email"), "admin@b.com", replaceAll);
    await user.type(screen.getByLabelText("User ID"), "admin", replaceAll);
    save();

    await waitFor(() => expect(onSubmit).toHaveBeenCalledOnce());
    expect(submitted()).toMatchObject({ user_email: "a@b.com", user_id: "u1" });
  });

  it("saves a budget change for a member whose stored email the add form would reject", async () => {
    renderEdit(teamMemberConfig, { user_id: "u1", user_email: "josé@corp.com", role: "user" });

    fireEvent.change(screen.getByLabelText("Team Member Budget (USD)"), { target: { value: "25" } });
    save();

    await waitFor(() => expect(onSubmit).toHaveBeenCalledOnce());
    expect(submitted()).toMatchObject({ user_email: "josé@corp.com", user_id: "u1", max_budget_in_team: "25" });
  });

  it("shows Never resets and submits a null duration for a member without a reset period", async () => {
    renderEdit(teamMemberConfig, { user_id: "u1", user_email: "a@b.com", role: "user" });

    expect(screen.getByRole("combobox", { name: "Budget Reset Period" })).toHaveTextContent("Never resets");

    save();

    await waitFor(() => expect(onSubmit).toHaveBeenCalledOnce());
    const expectedPayload = {
      user_email: "a@b.com",
      user_id: "u1",
      role: "user",
      max_budget_in_team: null,
      budget_duration: null,
      tpm_limit: null,
      rpm_limit: null,
      allowed_models: [],
    };
    expect(submitted()).toStrictEqual(expectedPayload);
  });

  it("seeds the per-model budget editor from the member's stored budget and submits the edited cap", async () => {
    const modelBudgetConfig = {
      ...teamMemberConfig,
      additionalFields: [
        ...additionalFields,
        {
          name: "model_max_budget",
          label: "Per-Model Budgets",
          type: "model-max-budget" as const,
          availableModels: ["gpt-4o"],
          premiumUser: true,
        },
      ],
    };
    const member = {
      user_id: "u1",
      user_email: "a@b.com",
      role: "user",
      model_max_budget: { "gpt-4o": { max_budget: 5, budget_duration: "30d" } },
    };
    renderEdit(modelBudgetConfig, member);

    const cap = await screen.findByPlaceholderText("Max Budget");
    expect(cap).toHaveValue(5);
    fireEvent.change(cap, { target: { value: "9" } });
    save();

    await waitFor(() => expect(onSubmit).toHaveBeenCalledOnce());
    expect(submitted().model_max_budget).toStrictEqual({ "gpt-4o": { budget_limit: 9, time_period: "30d" } });
  });

  it("saves a role-only edit for a member with stored model caps", async () => {
    const modelBudgetConfig = {
      ...teamMemberConfig,
      additionalFields: [
        ...additionalFields,
        {
          name: "model_max_budget",
          label: "Per-Model Budgets",
          type: "model-max-budget" as const,
          availableModels: ["gpt-4o"],
          premiumUser: true,
        },
      ],
    };
    const member = {
      user_id: "u1",
      user_email: "a@b.com",
      role: "user",
      model_max_budget: { "gpt-4o": { max_budget: 5, budget_duration: "30d" } },
    };
    renderEdit(modelBudgetConfig, member);

    const user = userEvent.setup();
    await user.click(screen.getByRole("combobox", { name: "Role(Current: User)" }));
    await user.click(await screen.findByRole("option", { name: "Admin" }));
    save();

    await waitFor(() => expect(onSubmit).toHaveBeenCalledOnce());
    const expectedPayload = {
      user_email: "a@b.com",
      user_id: "u1",
      role: "admin",
      max_budget_in_team: null,
      budget_duration: null,
      tpm_limit: null,
      rpm_limit: null,
      allowed_models: [],
      model_max_budget: { "gpt-4o": { budget_limit: 5, time_period: "30d" } },
    };
    expect(submitted()).toStrictEqual(expectedPayload);
  });

  it("omits a field the config hides even when the member record carries it", async () => {
    renderEdit({ ...orgMemberConfig, showUserId: false }, { user_id: "u1", user_email: "a@b.com", role: "admin" });

    save();

    await waitFor(() => expect(onSubmit).toHaveBeenCalledOnce());
    expect(submitted()).toStrictEqual({ user_email: "a@b.com", role: "admin" });
  });

  it.each([
    [
      { user_id: "u1", user_email: null, role: "user" },
      { user_email: null, user_id: "u1", role: "user" },
    ],
    [
      { user_id: null, user_email: "a@b.com", role: "user" },
      { user_email: "a@b.com", user_id: null, role: "user" },
    ],
  ])("submits a member whose identity the API returned as null", async (initialData, expected) => {
    renderEdit(orgMemberConfig, initialData as Member);

    save();

    await waitFor(() => expect(onSubmit).toHaveBeenCalledOnce());
    expect(submitted()).toStrictEqual(expected);
  });

  it("keeps stored 0 budget and limits as 0 on an untouched save, collapsing only empty strings and a missing model list", async () => {
    renderEdit(teamMemberConfig, {
      user_id: "u1",
      user_email: "a@b.com",
      role: "user",
      max_budget_in_team: 0,
      tpm_limit: 0,
      rpm_limit: 0,
      budget_duration: "",
    });

    save();

    await waitFor(() => expect(onSubmit).toHaveBeenCalledOnce());
    expect(submitted()).toStrictEqual({
      user_email: "a@b.com",
      user_id: "u1",
      role: "user",
      max_budget_in_team: 0,
      budget_duration: null,
      tpm_limit: 0,
      rpm_limit: 0,
      allowed_models: [],
    });
  });

  it("submits a typed numeric field as the raw string and a cleared one as null", async () => {
    renderEdit(teamMemberConfig, { user_id: "u1", user_email: "a@b.com", role: "user", tpm_limit: 7 });

    fireEvent.change(screen.getByLabelText("Team Member Budget (USD)"), { target: { value: "42.56" } });
    fireEvent.change(screen.getByLabelText("Team Member TPM Limit"), { target: { value: "" } });

    save();

    await waitFor(() => expect(onSubmit).toHaveBeenCalledOnce());
    expect(submitted().max_budget_in_team).toBe("42.56");
    expect(submitted().tpm_limit).toBeNull();
  });

  it("trims surrounding whitespace off text fields", async () => {
    renderEdit(orgMemberConfig, { user_id: "u1", user_email: "a@b.com", role: "user" });

    fireEvent.change(screen.getByLabelText("User ID"), { target: { value: "  padded-id  " } });

    save();

    await waitFor(() => expect(onSubmit).toHaveBeenCalledOnce());
    expect(submitted().user_id).toBe("padded-id");
  });

  it("keeps a blanked text field as an empty string rather than null", async () => {
    renderEdit(orgMemberConfig, { user_id: "u1", user_email: "a@b.com", role: "user" });

    fireEvent.change(screen.getByLabelText("User ID"), { target: { value: "   " } });

    save();

    await waitFor(() => expect(onSubmit).toHaveBeenCalledOnce());
    expect(submitted().user_id).toBe("");
  });

  it("registers the hidden fields in add mode and sends only the default role", async () => {
    renderWithProviders(
      <EditMembership
        visible
        onCancel={vi.fn()}
        onSubmit={onSubmit}
        mode="add"
        config={{ ...orgMemberConfig, title: "Add Member", defaultRole: "user" } as never}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "Add Member" }));

    await waitFor(() => expect(onSubmit).toHaveBeenCalledOnce());
    expect(submitted()).toStrictEqual({ user_email: undefined, user_id: undefined, role: "user" });
    expect(JSON.stringify(submitted())).toBe('{"role":"user"}');
  });

  it("falls back to the first role option when the config names no default", async () => {
    renderWithProviders(
      <EditMembership
        visible
        onCancel={vi.fn()}
        onSubmit={onSubmit}
        mode="add"
        config={{ ...orgMemberConfig, title: "Add Member" } as never}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "Add Member" }));

    await waitFor(() => expect(onSubmit).toHaveBeenCalledOnce());
    expect(submitted().role).toBe("admin");
  });

  it.each(["john_example.com#EXT#@tenant.onmicrosoft.com", "john#tag@example.com"])(
    "saves budget and limit edits for %s",
    async (user_email) => {
      renderEdit(teamMemberConfig, { ...cappedMember, user_email });

      fireEvent.change(screen.getByLabelText("Team Member Budget (USD)"), { target: { value: "25" } });
      fireEvent.change(screen.getByLabelText("Team Member TPM Limit"), { target: { value: "100" } });
      fireEvent.change(screen.getByLabelText("Team Member RPM Limit"), { target: { value: "10" } });
      save();

      await waitFor(() => expect(onSubmit).toHaveBeenCalledOnce());
      const expectedChanges = {
        user_id: "u1",
        user_email,
        max_budget_in_team: "25",
        tpm_limit: "100",
        rpm_limit: "10",
      };
      expect(submitted()).toEqual(expect.objectContaining(expectedChanges));
    },
  );

  it.each(["not-an-email", "john@@example.com", "john tag@example.com", "john@example#com"])(
    "blocks adding a member with an invalid address: %s",
    async (user_email) => {
      renderWithProviders(
        <EditMembership
          visible
          onCancel={vi.fn()}
          onSubmit={onSubmit}
          mode="add"
          config={{ ...orgMemberConfig, title: "Add Member", defaultRole: "user" } as never}
        />,
      );

      fireEvent.change(screen.getByLabelText("Email"), { target: { value: user_email } });
      fireEvent.click(screen.getByRole("button", { name: "Add Member" }));

      expect(await screen.findByText("Enter a valid email address")).toBeInTheDocument();
      expect(onSubmit).not.toHaveBeenCalled();
    },
  );

  it("blocks submission when no role is selected", async () => {
    renderEdit(orgMemberConfig, { user_id: "u1", user_email: "a@b.com", role: "" });

    save();

    expect(await screen.findByText("Select a role")).toBeInTheDocument();
    expect(onSubmit).not.toHaveBeenCalled();
  });

  it.each([
    ["Team Member Budget (USD)", "42.567", "stepMismatch"],
    ["Team Member TPM Limit", "12.7", "stepMismatch"],
    ["Team Member Budget (USD)", "-5", "rangeUnderflow"],
  ])("blocks submission when %s holds %s", async (label, value, violation) => {
    renderEdit(teamMemberConfig, { user_id: "u1", user_email: "a@b.com", role: "user" });

    const input = screen.getByLabelText(label) as HTMLInputElement;
    fireEvent.change(input, { target: { value } });

    expect(input.validity[violation as "stepMismatch" | "rangeUnderflow"]).toBe(true);

    save();

    await waitFor(() => expect(onSubmit).not.toHaveBeenCalled());
  });

  it("locks duplicate submissions, blocks Cancel while submitting, and surfaces server errors without losing input", async () => {
    let rejectSubmit!: (error: Error) => void;
    const onCancel = vi.fn();
    onSubmit.mockImplementationOnce(
      () =>
        new Promise<void>((_, reject) => {
          rejectSubmit = reject;
        }),
    );

    renderWithProviders(
      <EditMembership
        visible
        onCancel={onCancel}
        onSubmit={onSubmit}
        initialData={{ user_id: "u1", user_email: "a@b.com", role: "user", max_budget_in_team: 10 }}
        mode="edit"
        config={teamMemberConfig}
      />,
    );

    fireEvent.change(screen.getByLabelText("Team Member Budget (USD)"), { target: { value: "75" } });
    const submitButton = screen.getByRole("button", { name: "Save Changes" });
    fireEvent.click(submitButton);
    fireEvent.click(submitButton);

    await waitFor(() => expect(onSubmit).toHaveBeenCalledTimes(1));
    expect(screen.getByRole("button", { name: "Cancel" })).toBeDisabled();
    fireEvent.keyDown(document, { key: "Escape" });
    expect(onCancel).not.toHaveBeenCalled();

    rejectSubmit(new Error("Budget exceeds team limit"));

    expect(await screen.findByRole("alert")).toHaveTextContent("Budget exceeds team limit");
    expect(screen.getByLabelText("Team Member Budget (USD)")).toHaveValue(75);
    expect(screen.getByRole("button", { name: "Save Changes" })).toBeEnabled();
  });

  it("submits a typed temporary increase with its expiry as a UTC ISO timestamp", async () => {
    renderEdit(tempBudgetConfig, cappedMember);

    fireEvent.change(screen.getByLabelText("Temporary Budget Increase (USD)"), { target: { value: "25" } });
    fireEvent.change(screen.getByLabelText("Temporary Budget Expiry (UTC)"), { target: { value: "2030-01-02T03:04" } });

    save();

    await waitFor(() => expect(onSubmit).toHaveBeenCalledOnce());
    expect(submitted().max_budget_in_team).toBe(10);
    expect(submitted().temp_budget_increase).toBe("25");
    expect(submitted().temp_budget_expiry).toBe("2030-01-02T03:04:00.000Z");
  });

  it("seeds a stored temporary budget into the controls and clears both to null when the operator blanks them", async () => {
    renderEdit(tempBudgetConfig, tempBudgetMember);

    expect(screen.getByLabelText("Temporary Budget Increase (USD)")).toHaveValue(25);
    expect(screen.getByLabelText("Temporary Budget Expiry (UTC)")).toHaveValue("2030-01-02T03:04");

    fireEvent.change(screen.getByLabelText("Temporary Budget Increase (USD)"), { target: { value: "" } });
    fireEvent.change(screen.getByLabelText("Temporary Budget Expiry (UTC)"), { target: { value: "" } });

    save();

    await waitFor(() => expect(onSubmit).toHaveBeenCalledOnce());
    expect(submitted().temp_budget_increase).toBeNull();
    expect(submitted().temp_budget_expiry).toBeNull();
  });

  it.each([
    ["Temporary Budget Increase (USD)", "25"],
    ["Temporary Budget Expiry (UTC)", "2030-01-02T03:04"],
  ])("blocks submission when only %s is set", async (label, value) => {
    renderEdit(tempBudgetConfig, { user_id: "u1", user_email: "a@b.com", role: "user" });

    fireEvent.change(screen.getByLabelText(label), { target: { value } });

    save();

    expect(await screen.findByText(TEMP_BUDGET_PAIR_MESSAGE)).toBeInTheDocument();
    expect(onSubmit).not.toHaveBeenCalled();
  });

  it("clears the fields once the submit handler resolves", async () => {
    renderEdit(orgMemberConfig, { user_id: "u1", user_email: "a@b.com", role: "user" });

    save();

    await waitFor(() => expect(onSubmit).toHaveBeenCalledOnce());
    await waitFor(() => expect(screen.getByLabelText("User ID")).toHaveValue(""));
    expect(screen.getByLabelText("Email")).toHaveValue("");
  });

  it("blocks submission when a per-model budget cap is negative", async () => {
    const modelBudgetConfig = {
      ...teamMemberConfig,
      additionalFields: [
        ...additionalFields,
        {
          name: "model_max_budget",
          label: "Per-Model Budgets",
          type: "model-max-budget" as const,
          availableModels: ["gpt-4o"],
          premiumUser: true,
        },
      ],
    };
    const memberWithNegativeCap = {
      user_id: "u1",
      user_email: "a@b.com",
      role: "user",
      model_max_budget: { "gpt-4o": { budget_limit: -5 } },
    };
    renderEdit(modelBudgetConfig, memberWithNegativeCap);

    save();

    expect(await screen.findByText("Enter a number that is 0 or more.")).toBeInTheDocument();
    expect(onSubmit).not.toHaveBeenCalled();
  });
});

it("discards an unfinished per-model budget row when an edit session is reopened", async () => {
  const user = userEvent.setup({ delay: null });
  const modelBudgetConfig = {
    ...teamMemberConfig,
    additionalFields: [
      ...additionalFields,
      {
        name: "model_max_budget",
        label: "Per-Model Budgets",
        type: "model-max-budget" as const,
        availableModels: ["gpt-4o"],
        premiumUser: true,
      },
    ],
  };
  const member = { user_id: "u1", user_email: "a@b.com", role: "user", model_max_budget: {} };
  const otherMember = { ...member, user_id: "u2", user_email: "c@d.com" };
  const Harness = ({ initialData }: { initialData: typeof member }) => {
    const [visible, setVisible] = useState(false);
    return (
      <>
        <button type="button" onClick={() => setVisible(true)}>
          Open Edit Member
        </button>
        <EditMembership
          visible={visible}
          onCancel={() => setVisible(false)}
          onSubmit={vi.fn()}
          mode="edit"
          config={modelBudgetConfig as never}
          initialData={initialData as never}
        />
      </>
    );
  };

  const { rerender } = renderWithProviders(<Harness initialData={member} />);

  await user.click(screen.getByRole("button", { name: "Open Edit Member" }));
  await user.click(screen.getByRole("button", { name: /Add Model Budget/i }));
  expect(screen.getByPlaceholderText("Select model")).toBeInTheDocument();

  await user.click(screen.getByRole("button", { name: "Cancel" }));
  await user.click(screen.getByRole("button", { name: "Open Edit Member" }));

  expect(screen.queryByPlaceholderText("Select model")).not.toBeInTheDocument();

  await user.click(screen.getByRole("button", { name: /Add Model Budget/i }));
  expect(screen.getByPlaceholderText("Select model")).toBeInTheDocument();

  rerender(<Harness initialData={otherMember} />);
  expect(screen.queryByPlaceholderText("Select model")).not.toBeInTheDocument();
});
