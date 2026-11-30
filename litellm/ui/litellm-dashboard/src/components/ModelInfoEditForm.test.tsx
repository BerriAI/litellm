import { fireEvent, render, screen } from "@testing-library/react";
import userEvent, { PointerEventsCheckLevel } from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import type { CredentialItem } from "@/components/networking";

import ModelInfoEditForm from "./ModelInfoEditForm";
import { perMillionToPerToken } from "./model-edit/schema";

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

const formElement = ({
  onSubmit = vi.fn().mockResolvedValue(undefined),
  isEditing = true,
  litellmParams = { model: "gpt-4o" } as Record<string, unknown>,
  modelInfo = {} as Record<string, unknown>,
  ptuCostAttributionEnabled = false,
} = {}) => (
  <ModelInfoEditForm
    localModelData={{
      model_name: "gpt-4o",
      litellm_params: litellmParams,
      model_info: modelInfo,
    }}
    modelData={{ model_info: {} }}
    teamAlias={null}
    accessToken="test-token"
    isEditing={isEditing}
    isSaving={false}
    isWildcardModel={false}
    ptuCostAttributionEnabled={ptuCostAttributionEnabled}
    showCacheControl={false}
    setShowCacheControl={vi.fn()}
    onCancel={vi.fn()}
    onSubmit={onSubmit}
    modelAccessGroups={[]}
    guardrailsList={[]}
    tagsList={{}}
    credentialsList={credentialsList}
    healthCheckModelOptions={[]}
    teams={[]}
  />
);

const renderForm = (options: Parameters<typeof formElement>[0] = {}) => render(formElement(options));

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

describe("ModelInfoEditForm pricing currency", () => {
  const eurPriced = {
    litellmParams: { model: "gpt-4o", input_cost_per_token: 0.0000018, output_cost_per_token: 0.000012 },
    modelInfo: {
      pricing_source: {
        currency: "EUR",
        usd_per_currency_unit: "1.2",
        litellm_params: { input_cost_per_token: 0.0000015 },
        model_info: {},
        revision: "r1",
      },
    },
  };

  it("prefills the entered EUR prices and rate, and shows USD prices outside the record in EUR", () => {
    renderForm(eurPriced);

    expect(screen.getByLabelText("USD per 1 EUR")).toHaveValue("1.2");
    expect(screen.getByLabelText("Input Cost (per 1M tokens) in EUR")).toHaveValue(1.5);
    expect(screen.getByLabelText("Output Cost (per 1M tokens) in EUR")).toHaveValue(10);
  });

  it("prefills USD prices with no rate field for a deployment without a currency record", () => {
    renderForm({ litellmParams: eurPriced.litellmParams });

    expect(screen.getByLabelText("Output Cost (per 1M tokens)")).toHaveValue(12);
    expect(screen.queryByLabelText(/USD per 1/)).not.toBeInTheDocument();
  });

  it.each(["0", "-1", "abc", ""])("refuses to save EUR prices at a rate of %j", async (rate) => {
    const onSubmit = vi.fn().mockResolvedValue(undefined);
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    renderForm({ onSubmit, ...eurPriced });

    fireEvent.change(screen.getByLabelText("USD per 1 EUR"), { target: { value: rate } });
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    expect(await screen.findByText("Enter a rate above 0")).toBeInTheDocument();
    expect(onSubmit).not.toHaveBeenCalled();
  });

  it("hands the submit handler the rate and marks it touched", async () => {
    const onSubmit = vi.fn().mockResolvedValue(undefined);
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    renderForm({ onSubmit, ...eurPriced });

    fireEvent.change(screen.getByLabelText("USD per 1 EUR"), { target: { value: "1.25" } });
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await vi.waitFor(() => expect(onSubmit).toHaveBeenCalledTimes(1));
    const [values, isFieldTouched] = onSubmit.mock.calls[0];
    expect(values).toMatchObject({ pricing_currency: "EUR", usd_per_currency_unit: "1.25", input_cost: 0.0000015 });
    expect(isFieldTouched("usd_per_currency_unit")).toBe(true);
    expect(isFieldTouched("pricing_currency")).toBe(false);
  });
});

describe("ModelInfoEditForm currency switch", () => {
  it("hands the submit handler a newly picked currency, marks it touched and asks for its rate", async () => {
    const onSubmit = vi.fn().mockResolvedValue(undefined);
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    renderForm({ onSubmit, litellmParams: { model: "gpt-4o", input_cost_per_token: 0.000002 } });

    await user.click(screen.getByRole("combobox", { name: /^Price Currency/ }));
    await user.click(await screen.findByRole("option", { name: "HUF" }));
    fireEvent.change(await screen.findByLabelText("USD per 1 HUF"), { target: { value: "0.003" } });
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await vi.waitFor(() => expect(onSubmit).toHaveBeenCalledTimes(1));
    const [values, isFieldTouched] = onSubmit.mock.calls[0];
    expect(values).toMatchObject({ pricing_currency: "HUF", usd_per_currency_unit: "0.003" });
    expect(isFieldTouched("pricing_currency")).toBe(true);
    expect(screen.getByLabelText("Input Cost (per 1M tokens) in HUF")).toBeInTheDocument();
  });
});

describe("ModelInfoEditForm PTU rate label", () => {
  const ptuModelInfo = { ptu_count: 1, cost_per_ptu_per_hour: 2 };

  it("labels the rate in the recorded currency without also calling it USD", () => {
    renderForm({
      ptuCostAttributionEnabled: true,
      modelInfo: {
        ptu_count: 1,
        cost_per_ptu_per_hour: 2.4,
        pricing_source: {
          currency: "EUR",
          usd_per_currency_unit: "1.2",
          litellm_params: {},
          model_info: { cost_per_ptu_per_hour: 2 },
          revision: "r1",
        },
      },
    });

    expect(screen.getByLabelText("Cost per PTU / Hour in EUR")).toBeInTheDocument();
    expect(screen.queryByText(/Cost per PTU \/ Hour.*USD/)).not.toBeInTheDocument();
  });

  it("relabels the rate in a newly picked currency", async () => {
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    renderForm({ ptuCostAttributionEnabled: true, modelInfo: ptuModelInfo });

    await user.click(screen.getByRole("combobox", { name: /^Price Currency/ }));
    await user.click(await screen.findByRole("option", { name: "HUF" }));

    expect(await screen.findByLabelText("Cost per PTU / Hour in HUF")).toBeInTheDocument();
    expect(screen.queryByText(/Cost per PTU \/ Hour.*USD/)).not.toBeInTheDocument();
  });

  it("keeps the USD label for a USD-priced deployment", () => {
    renderForm({ ptuCostAttributionEnabled: true, modelInfo: ptuModelInfo });

    expect(screen.getByLabelText("Cost per PTU / Hour (USD)")).toBeInTheDocument();
  });
});

describe("ModelInfoEditForm currency labels in read-only and edit modes", () => {
  const sourcePriced = (currency: "EUR" | "HUF", rate: string, enteredInput: number, enteredPtuRate: number) => ({
    ptuCostAttributionEnabled: true,
    litellmParams: { model: "gpt-4o", input_cost_per_second: 0.012 },
    modelInfo: {
      ptu_count: 1,
      cost_per_ptu_per_hour: 2.4,
      pricing_source: {
        currency,
        usd_per_currency_unit: rate,
        litellm_params: { input_cost_per_second: enteredInput },
        model_info: { cost_per_ptu_per_hour: enteredPtuRate },
        revision: "r1",
      },
    },
  });

  const expectReadOnlyUsd = (currency: string) => {
    expect(screen.getByText("LiteLLM Params")).toBeInTheDocument();
    expect(screen.queryByText(`LiteLLM Params in ${currency}`)).not.toBeInTheDocument();
    expect(screen.getByText(/"input_cost_per_second": 0\.012\b/)).toBeInTheDocument();
    expect(screen.getByText("Cost per PTU / Hour (USD)")).toBeInTheDocument();
    expect(screen.getByText("2.4")).toBeInTheDocument();
    expect(screen.queryByText(`Cost per PTU / Hour in ${currency}`)).not.toBeInTheDocument();
  };

  it.each([
    { currency: "EUR" as const, rate: "1.2", enteredInput: 0.01, enteredPtuRate: 2 },
    { currency: "HUF" as const, rate: "0.003", enteredInput: 4, enteredPtuRate: 800 },
  ])(
    "labels stored USD values as USD and entered $currency values in $currency only while editing",
    ({ currency, rate, enteredInput, enteredPtuRate }) => {
      const priced = sourcePriced(currency, rate, enteredInput, enteredPtuRate);
      const { rerender } = renderForm({ ...priced, isEditing: false });

      expectReadOnlyUsd(currency);

      rerender(formElement({ ...priced, isEditing: true }));

      expect(screen.getByText(`LiteLLM Params in ${currency}`)).toBeInTheDocument();
      expect((screen.getByLabelText("LiteLLM Params") as HTMLTextAreaElement).value).toContain(
        `"input_cost_per_second": ${enteredInput}`,
      );
      expect(screen.getByLabelText(`Cost per PTU / Hour in ${currency}`)).toHaveValue(enteredPtuRate);

      rerender(formElement({ ...priced, isEditing: false }));

      expectReadOnlyUsd(currency);
    },
  );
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
