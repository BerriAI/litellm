import { fireEvent, render, screen, within } from "@testing-library/react";
import userEvent, { PointerEventsCheckLevel } from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import type { CredentialItem } from "@/components/networking";
import type { Team } from "@/components/key_team_helpers/key_list";

import ModelInfoEditForm from "./ModelInfoEditForm";
import { perMillionToPerToken } from "./model-edit/schema";

const mockUseAuthorized = vi.fn();
vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => mockUseAuthorized(),
}));

vi.mock("@/components/networking", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/components/networking")>();
  return {
    ...actual,
    vectorStoreListCall: vi.fn().mockResolvedValue({ data: [] }),
  };
});

const credentialsList: CredentialItem[] = [
  {
    credential_name: "openai-main",
    display_name: "Main OpenAI",
    credential_values: {},
    credential_info: { custom_llm_provider: "openai" },
  },
];

const renderForm = ({
  onSubmit = vi.fn().mockResolvedValue(undefined),
  isEditing = true,
  litellmParams = { model: "gpt-4o" } as Record<string, unknown>,
  modelInfo = {} as Record<string, unknown>,
  teams = [] as Team[],
  premiumUser = true,
  canEditAccessGroups = true,
} = {}) => {
  mockUseAuthorized.mockReturnValue({ premiumUser });
  return render(
    <ModelInfoEditForm
      localModelData={{
        model_name: "gpt-4o",
        litellm_params: litellmParams,
        model_info: modelInfo,
      }}
      modelData={{ model_info: modelInfo }}
      teamAlias={null}
      accessToken="test-token"
      isEditing={isEditing}
      isSaving={false}
      isWildcardModel={false}
      ptuCostAttributionEnabled={false}
      showCacheControl={false}
      setShowCacheControl={vi.fn()}
      onCancel={vi.fn()}
      onSubmit={onSubmit}
      modelAccessGroups={[]}
      canEditAccessGroups={canEditAccessGroups}
      guardrailsList={[]}
      tagsList={{}}
      credentialsList={credentialsList}
      healthCheckModelOptions={[]}
      teams={teams}
    />,
  );
};

describe("ModelInfoEditForm team picker", () => {
  const teams = [{ team_id: "team-1", team_alias: "alpha" }] as Team[];

  it("lets a premium proxy pick a team and submits it", async () => {
    const onSubmit = vi.fn().mockResolvedValue(undefined);
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    renderForm({ onSubmit, teams, premiumUser: true });

    await user.click(screen.getByText("Select a team"));
    await user.click(await screen.findByText("alpha (team-1)"));
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    expect(onSubmit).toHaveBeenCalledWith(expect.objectContaining({ team_id: "team-1" }), expect.any(Function));
  });

  it("disables the Team picker on a non-premium proxy and says why", async () => {
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    renderForm({ teams, premiumUser: false });

    await user.click(screen.getByText("Select a team"));
    expect(screen.queryByText("alpha (team-1)")).not.toBeInTheDocument();

    await user.hover(screen.getByText("Team").querySelector("svg")!);
    expect(await screen.findByText(/This is an enterprise-only feature/)).toBeInTheDocument();
  });
});

describe("ModelInfoEditForm model access groups", () => {
  it("lets a proxy admin add a new group", () => {
    renderForm({ canEditAccessGroups: true, modelInfo: { access_groups: ["team-group"] } });

    expect(screen.getByText("team-group")).toBeInTheDocument();
    expect(screen.getByPlaceholderText("Select existing groups or type to create new ones")).toBeInTheDocument();
  });

  it("lets a team admin remove a group but not add one", async () => {
    const onSubmit = vi.fn().mockResolvedValue(undefined);
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    renderForm({ onSubmit, canEditAccessGroups: false, modelInfo: { access_groups: ["kept", "dropped"] } });

    expect(screen.queryByPlaceholderText("Select existing groups or type to create new ones")).not.toBeInTheDocument();
    const groupsInput = screen.getAllByRole("combobox").find((input) => input.getAttribute("placeholder") === "")!;
    await user.click(within(screen.getByLabelText("dropped")).getByRole("button"));
    await user.type(groupsInput, "new-group");
    expect(screen.queryByRole("option", { name: "new-group" })).not.toBeInTheDocument();
    await user.keyboard("{Enter}");
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await vi.waitFor(() => expect(onSubmit).toHaveBeenCalled());
    expect(onSubmit.mock.calls[0][0].model_access_group).toEqual(["kept"]);
  });
});

describe("perMillionToPerToken", () => {
  it.each([
    ["2.5", 0.0000025],
    [3, 0.000003],
    ["0", 0],
    ["", null],
    ["  ", null],
    [null, null],
    [undefined, null],
  ])("parses %j into %j per token", (perMillion, perToken) => {
    expect(perMillionToPerToken.parse(perMillion)).toBe(perToken);
  });

  it.each(["abc", "-1", -0.5, "Infinity", Number.NaN])("rejects %j", (perMillion) => {
    expect(perMillionToPerToken.safeParse(perMillion).success).toBe(false);
  });
});

describe("ModelInfoEditForm pricing fields", () => {
  const storedPrices = {
    model: "gpt-4o",
    input_cost_per_token: 0.000003,
    output_cost_per_token: 0.000015,
    cache_read_input_token_cost: 0.0000003,
  };

  it("hands the submit handler per-token prices, with null for a cleared field", async () => {
    const onSubmit = vi.fn().mockResolvedValue(undefined);
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    renderForm({ onSubmit, litellmParams: storedPrices });

    expect(screen.getByPlaceholderText("Enter input cost")).toHaveValue(3);
    fireEvent.change(screen.getByPlaceholderText("Enter input cost"), { target: { value: "2.5" } });
    fireEvent.change(screen.getByPlaceholderText("Enter output cost"), { target: { value: "" } });
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await vi.waitFor(() => expect(onSubmit).toHaveBeenCalledTimes(1));
    const [values, isFieldTouched] = onSubmit.mock.calls[0];
    const expectedPrices = {
      input_cost: 0.0000025,
      output_cost: null,
      cache_read_cost: 0.0000003,
      cache_write_cost: null,
    };
    expect(values).toMatchObject(expectedPrices);
    expect(isFieldTouched("input_cost")).toBe(true);
    expect(isFieldTouched("cache_read_cost")).toBe(false);
  });

  it("shows a field error and does not submit a negative price", async () => {
    const onSubmit = vi.fn().mockResolvedValue(undefined);
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    renderForm({ onSubmit, litellmParams: storedPrices });

    fireEvent.change(screen.getByPlaceholderText("Enter output cost"), { target: { value: "-1" } });
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    expect(await screen.findByText("Enter a price of 0 or more")).toBeInTheDocument();
    expect(screen.getByPlaceholderText("Enter output cost")).toHaveAttribute("aria-invalid", "true");
    expect(onSubmit).not.toHaveBeenCalled();
  });
});

describe("ModelInfoEditForm custom pricing toggle", () => {
  const costMapPrices = {
    input_cost_per_token: 0.0000025,
    output_cost_per_token: 0.000015,
    input_cost_per_token_above_272k_tokens: 0.000005,
    output_cost_per_token_above_272k_tokens: 0.0000225,
    pricing_overrides: [],
  };

  it("hides the price boxes and the warning for a model that follows the cost map", () => {
    renderForm({ modelInfo: costMapPrices });

    expect(screen.getByRole("switch", { name: "Custom pricing" })).not.toBeChecked();
    expect(screen.queryByPlaceholderText("Enter input cost")).not.toBeInTheDocument();
    expect(screen.queryByText("Custom pricing is not recommended")).not.toBeInTheDocument();
  });

  it("shows the warning and the price boxes, long context ones included, once turned on", async () => {
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    renderForm({ modelInfo: costMapPrices });

    await user.click(screen.getByRole("switch", { name: "Custom pricing" }));

    expect(screen.getByText("Custom pricing is not recommended")).toBeInTheDocument();
    expect(screen.getByText(/Setting custom pricing is dangerous, do it at your own peril/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /air-gapped-and-egress-restricted-deployments/ })).toHaveAttribute(
      "href",
      "https://docs.litellm.ai/docs/proxy/custom_model_cost_map#air-gapped-and-egress-restricted-deployments",
    );
    expect(screen.getByPlaceholderText("Enter input cost")).toHaveValue(2.5);
    expect(screen.getByLabelText("Input Cost above 272k tokens (per 1M tokens)")).toHaveValue(5);
    expect(screen.getByLabelText("Output Cost above 272k tokens (per 1M tokens)")).toHaveValue(22.5);
  });

  it("starts turned on for a model with a custom price and submits the toggle turned off", async () => {
    const onSubmit = vi.fn().mockResolvedValue(undefined);
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    renderForm({ onSubmit, litellmParams: { model: "gpt-4o", input_cost_per_token: 0.000003 } });

    const toggle = screen.getByRole("switch", { name: "Custom pricing" });
    expect(toggle).toBeChecked();
    await user.click(toggle);
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await vi.waitFor(() => expect(onSubmit).toHaveBeenCalledTimes(1));
    expect(onSubmit.mock.calls[0][0]).toMatchObject({ custom_pricing: false });
  });

  it("submits what the operator typed into the Model Info box", async () => {
    const onSubmit = vi.fn();
    renderForm({ onSubmit, modelInfo: { mode: "chat" } });

    fireEvent.change(screen.getByRole("textbox", { name: "Model Info" }), {
      target: { value: '{"mode": "chat", "output_cost_per_token": 0.000026}' },
    });
    fireEvent.click(screen.getByRole("button", { name: /save changes/i }));

    await vi.waitFor(() => expect(onSubmit).toHaveBeenCalledTimes(1));
    expect(onSubmit.mock.calls[0][0]).toMatchObject({
      model_info: '{"mode": "chat", "output_cost_per_token": 0.000026}',
    });
  });
});

describe("ModelInfoEditForm existing-credentials picker", () => {
  it("shows the display name beside the credential name, searches by it, and submits the name", async () => {
    const onSubmit = vi.fn().mockResolvedValue(undefined);
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    renderForm({ onSubmit });

    const picker = await screen.findByPlaceholderText("Select or search for existing credentials");
    await user.click(picker);

    const option = await screen.findByRole("option", { name: /openai-main/ });
    expect(option).toHaveTextContent("openai-main");
    expect(option).toHaveTextContent("Main OpenAI");

    await user.type(picker, "main openai");
    await user.click(await screen.findByRole("option", { name: /openai-main/ }));
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await vi.waitFor(() => expect(onSubmit).toHaveBeenCalled());
    expect(onSubmit.mock.calls[0][0].litellm_credential_name).toBe("openai-main");
  });

  it("keeps the attached credential when the search text is emptied and only clears through None", async () => {
    const onSubmit = vi.fn().mockResolvedValue(undefined);
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    renderForm({ onSubmit, litellmParams: { model: "gpt-4o", litellm_credential_name: "openai-main" } });

    const picker = await screen.findByPlaceholderText("Select or search for existing credentials");
    expect(picker).toHaveValue("Main OpenAI");
    await user.clear(picker);
    await user.tab();
    await user.click(screen.getByRole("button", { name: /save changes/i }));
    await vi.waitFor(() => expect(onSubmit).toHaveBeenCalledTimes(1));
    expect(onSubmit.mock.calls[0][0].litellm_credential_name).toBe("openai-main");

    await user.click(picker);
    await user.click(await screen.findByRole("option", { name: "None" }));
    await user.click(screen.getByRole("button", { name: /save changes/i }));
    await vi.waitFor(() => expect(onSubmit).toHaveBeenCalledTimes(2));
    expect(onSubmit.mock.calls[1][0].litellm_credential_name).toBeNull();
  });

  it("shows the attached credential's display name with its credential name beneath when not editing", () => {
    renderForm({ isEditing: false, litellmParams: { model: "gpt-4o", litellm_credential_name: "openai-main" } });

    expect(screen.getByText("Main OpenAI")).toBeInTheDocument();
    expect(screen.getByText("openai-main")).toBeInTheDocument();
  });

  it("shows the selected credential's name under the picker only when its label differs", async () => {
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    renderForm({ litellmParams: { model: "gpt-4o", litellm_credential_name: "openai-main" } });

    const picker = await screen.findByPlaceholderText("Select or search for existing credentials");
    expect(picker).toHaveValue("Main OpenAI");
    expect(screen.getByText("openai-main")).toBeInTheDocument();

    await user.click(picker);
    await user.click(await screen.findByRole("option", { name: "None" }));
    expect(screen.queryByText("openai-main")).not.toBeInTheDocument();
  });

  it("falls back to the credential name, then Manual, when not editing", () => {
    const { unmount } = renderForm({
      isEditing: false,
      litellmParams: { model: "gpt-4o", litellm_credential_name: "not-listed" },
    });
    expect(screen.getAllByText("not-listed")).toHaveLength(1);
    unmount();

    renderForm({ isEditing: false });
    expect(screen.getByText("Manual")).toBeInTheDocument();
  });
});
