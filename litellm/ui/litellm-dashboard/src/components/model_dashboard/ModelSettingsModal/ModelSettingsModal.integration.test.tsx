import { toast } from "@/lib/toast";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";
import { jsonResponse, renderWithProviders, screen, waitFor } from "../../../../tests/test-utils";
import ModelSettingsModal from "./ModelSettingsModal";

it("saves the stored string value unchanged when the switch is left alone", async () => {
  const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (url) => {
    if (String(url).includes("/config/list")) {
      return jsonResponse([{ field_name: "store_model_in_db", field_value: "True" }]);
    }
    return jsonResponse({ message: "Settings saved" });
  });

  try {
    renderWithProviders(<ModelSettingsModal isVisible onCancel={vi.fn()} />);
    expect(await screen.findByRole("switch", { checked: true })).toBeInTheDocument();
    await userEvent.setup().click(screen.getByRole("button", { name: "Save Settings" }));

    await waitFor(() => expect(toast.success).toHaveBeenCalledWith("Model storage settings updated successfully"));
    expect(fetchSpy).toHaveBeenCalledWith(
      expect.stringMatching(/\/config\/field\/update$/),
      expect.objectContaining({
        method: "POST",
        body: JSON.stringify({
          field_name: "store_model_in_db",
          field_value: "True",
          config_type: "general_settings",
        }),
      }),
    );
  } finally {
    fetchSpy.mockRestore();
  }
});

it("displays server error inline in FormErrorAlert when /config/field/update returns 400", async () => {
  const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (url) => {
    if (String(url).includes("/config/list")) {
      return jsonResponse([{ field_name: "store_model_in_db", field_value: false }]);
    }
    return jsonResponse({ detail: { error: "Only proxy admins can update settings" } }, 400);
  });

  try {
    const onSuccess = vi.fn();
    renderWithProviders(<ModelSettingsModal isVisible onCancel={vi.fn()} onSuccess={onSuccess} />);
    const toggle = await screen.findByRole("switch", { checked: false });
    await userEvent.setup().click(toggle);
    await userEvent.setup().click(screen.getByRole("button", { name: "Save Settings" }));

    expect(await screen.findByText("Only proxy admins can update settings")).toBeInTheDocument();
    expect(onSuccess).not.toHaveBeenCalled();
    expect(toggle).toBeChecked();
  } finally {
    fetchSpy.mockRestore();
  }
});
