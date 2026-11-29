import { act, fireEvent, render, waitFor, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useFormContext } from "react-hook-form";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { MountedFormHost } from "../../../tests/mounted-form-host";
import type { MountedFormValues } from "../common_components/MountedFormField";
import AdvancedSettings from "./advanced_settings";

const mockUsePtuCostAttributionEnabled = vi.fn();

vi.mock("@/app/(dashboard)/hooks/uiSettings/usePtuCostAttributionEnabled", () => ({
  usePtuCostAttributionEnabled: () => mockUsePtuCostAttributionEnabled(),
}));

const PTU_LABELS = ["PTU Count", "Calculated Cost per PTU / Hour (USD)", "PTU Effective From (UTC)"];

const KubernetesPodDiscoveryValue = () => {
  const form = useFormContext<MountedFormValues>();
  return (
    <output aria-label="Kubernetes pod discovery form value" role="status">
      {String(form.watch("kubernetes_pod_discovery") === true)}
    </output>
  );
};

const PricingCurrencyValues = () => {
  const form = useFormContext<MountedFormValues>();
  const currency = form.watch("pricing_currency") ?? null;
  const rate = form.watch("usd_per_currency_unit") ?? null;
  return (
    <output aria-label="Pricing currency form values" role="status">
      {JSON.stringify({ currency, rate })}
    </output>
  );
};

const renderAdvancedSettings = (includeDiscoveryValue = false, includePricingValues = false) =>
  render(
    <MountedFormHost>
      <AdvancedSettings
        showAdvancedSettings={true}
        setShowAdvancedSettings={() => {}}
        guardrailsList={[]}
        tagsList={{}}
        accessToken="test-token"
      />
      {includeDiscoveryValue && <KubernetesPodDiscoveryValue />}
      {includePricingValues && <PricingCurrencyValues />}
    </MountedFormHost>,
  );

describe("AdvancedSettings", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockUsePtuCostAttributionEnabled.mockReturnValue(false);
  });

  it("should render", () => {
    renderAdvancedSettings();
  });

  it("updates the Kubernetes pod discovery form value when enabled", async () => {
    renderAdvancedSettings(true);
    act(() => {
      fireEvent.click(screen.getByText("Advanced Settings"));
    });

    const toggle = await screen.findByRole("switch", { name: "Kubernetes pod discovery" });
    const formValue = screen.getByRole("status", { name: "Kubernetes pod discovery form value" });
    expect(toggle).not.toBeChecked();
    expect(formValue).toHaveTextContent("false");

    fireEvent.click(toggle);

    expect(toggle).toBeChecked();
    expect(formValue).toHaveTextContent("true");
  });

  it("should render tags list", async () => {
    renderAdvancedSettings();
    fireEvent.click(screen.getByText("Advanced Settings"));
    await waitFor(() => {
      expect(screen.getByText("Tags")).toBeInTheDocument();
    });
  });

  it("should render the litellm params", async () => {
    renderAdvancedSettings();
    act(() => {
      fireEvent.click(screen.getByText("Advanced Settings"));
    });
    await waitFor(() => {
      expect(screen.getByText("LiteLLM Params")).toBeInTheDocument();
    });
  });

  it("offers both cache write tiers once custom pricing is on", async () => {
    renderAdvancedSettings();
    act(() => {
      fireEvent.click(screen.getByText("Advanced Settings"));
    });
    fireEvent.click(await screen.findByRole("switch", { name: "Custom Pricing" }));

    expect(await screen.findByLabelText(/^Cache Write Cost \(per 1M tokens\)/)).toBeInTheDocument();
    expect(screen.getByLabelText(/^Cache Write Cost \(1 hour, per 1M tokens\)/)).toBeInTheDocument();
  });

  it("hides every PTU field when PTU cost attribution is disabled", async () => {
    renderAdvancedSettings();
    act(() => {
      fireEvent.click(screen.getByText("Advanced Settings"));
    });
    await waitFor(() => {
      expect(screen.getByText("Tags")).toBeInTheDocument();
    });

    for (const label of PTU_LABELS) {
      expect(screen.queryByText(label)).not.toBeInTheDocument();
    }
    expect(screen.queryByText("PTU Effective To (UTC)")).not.toBeInTheDocument();
  });

  it("shows every PTU field when PTU cost attribution is enabled", async () => {
    mockUsePtuCostAttributionEnabled.mockReturnValue(true);
    renderAdvancedSettings();
    act(() => {
      fireEvent.click(screen.getByText("Advanced Settings"));
    });

    await waitFor(() => {
      expect(screen.getByText("PTU Count")).toBeInTheDocument();
    });
    for (const label of PTU_LABELS) {
      expect(screen.getByText(label)).toBeInTheDocument();
    }
    expect(screen.getByText("PTU Effective To (UTC)")).toBeInTheDocument();
  });

  describe("price currency", () => {
    const openCustomPricing = async (user: ReturnType<typeof userEvent.setup>) => {
      renderAdvancedSettings(false, true);
      await user.click(screen.getByText("Advanced Settings"));
      await user.click(await screen.findByRole("switch", { name: "Custom Pricing" }));
    };

    const chooseCurrency = async (user: ReturnType<typeof userEvent.setup>, currency: string) => {
      await user.click(screen.getByRole("combobox", { name: /^Price Currency/ }));
      await user.click(await screen.findByRole("option", { name: currency }));
    };

    it("prices in USD by default and asks for no rate", async () => {
      const user = userEvent.setup();
      await openCustomPricing(user);

      expect(screen.getByRole("combobox", { name: /^Price Currency/ })).toHaveTextContent("USD");
      expect(screen.queryByLabelText(/^USD per 1/)).not.toBeInTheDocument();
    });

    it.each(["EUR", "HUF"])("asks for the USD rate of %s and keeps the rate entered", async (currency) => {
      const user = userEvent.setup();
      await openCustomPricing(user);

      await chooseCurrency(user, currency);
      fireEvent.change(await screen.findByLabelText(new RegExp(`^USD per 1 ${currency}`)), {
        target: { value: "1.08" },
      });

      expect(screen.getByLabelText(new RegExp(`^Input Cost.* in ${currency}`))).toBeInTheDocument();
      expect(screen.getByRole("status", { name: "Pricing currency form values" })).toHaveTextContent(
        JSON.stringify({ currency, rate: "1.08" }),
      );
    });

    it("refuses a rate that is not above 0", async () => {
      const user = userEvent.setup();
      await openCustomPricing(user);
      await chooseCurrency(user, "EUR");

      fireEvent.change(await screen.findByLabelText(/^USD per 1 EUR/), { target: { value: "0" } });

      expect(await screen.findByText("Enter a rate above 0")).toBeInTheDocument();
    });

    it("stops asking for a rate when the currency goes back to USD", async () => {
      const user = userEvent.setup();
      await openCustomPricing(user);
      await chooseCurrency(user, "EUR");
      expect(await screen.findByLabelText(/^USD per 1 EUR/)).toBeInTheDocument();

      await chooseCurrency(user, "USD");

      expect(screen.queryByLabelText(/^USD per 1/)).not.toBeInTheDocument();
      const values = screen.getByRole("status", { name: "Pricing currency form values" });
      expect(values).toHaveTextContent('"currency":"USD"');
    });
  });
});
