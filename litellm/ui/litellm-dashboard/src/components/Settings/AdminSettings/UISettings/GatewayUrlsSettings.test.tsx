import { beforeEach, describe, expect, it, vi } from "vitest";

import { fireEvent, renderWithProviders, screen, waitFor } from "@/../tests/test-utils";
import { toast } from "@/lib/toast";

import GatewayUrlsSettings from "./GatewayUrlsSettings";

const mockUseUISettings = vi.hoisted(() => vi.fn());
const mockUseUpdateUISettings = vi.hoisted(() => vi.fn());

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({ accessToken: "test-token" }),
}));

vi.mock("@/app/(dashboard)/hooks/uiSettings/useUISettings", () => ({
  useUISettings: mockUseUISettings,
}));

vi.mock("@/app/(dashboard)/hooks/uiSettings/useUpdateUISettings", () => ({
  useUpdateUISettings: mockUseUpdateUISettings,
}));

const us = { name: "US", url: "https://us.example.com" };
const eu = { name: "EU", url: "https://eu.example.com" };

const setup = (saved: readonly { name: string; url: string }[], error?: Error) => {
  const mutate = vi.fn((_settings: unknown, options: { onSuccess: () => void; onError: (error: Error) => void }) =>
    error ? options.onError(error) : options.onSuccess(),
  );
  mockUseUISettings.mockReturnValue({ isLoading: false, data: { values: { gateway_urls: saved } } });
  mockUseUpdateUISettings.mockReturnValue({ mutate, isPending: false });
  renderWithProviders(<GatewayUrlsSettings />);
  return mutate;
};

const fillLastRow = (name: string, url: string) => {
  fireEvent.change(screen.getAllByLabelText("Name").at(-1)!, { target: { value: name } });
  fireEvent.change(screen.getAllByLabelText("URL").at(-1)!, { target: { value: url } });
};
const saveButton = () => screen.getByRole("button", { name: "Save" });

describe("GatewayUrlsSettings", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("adds an entry after the saved ones and saves the whole list", async () => {
    const mutate = setup([us]);
    expect(saveButton()).toBeDisabled();

    fireEvent.click(screen.getByRole("button", { name: "Add gateway URL" }));
    fillLastRow(" EU ", " https://eu.example.com ");
    fireEvent.click(saveButton());

    await waitFor(() => expect(toast.success).toHaveBeenCalledWith("Gateway URLs updated successfully"));
    expect(mutate.mock.calls[0][0]).toEqual({ gateway_urls: [us, eu] });
  });

  it("removes only the chosen entry", async () => {
    const mutate = setup([us, eu]);

    fireEvent.click(screen.getByRole("button", { name: "Remove gateway URL 1" }));
    fireEvent.click(saveButton());

    await waitFor(() => expect(mutate).toHaveBeenCalledTimes(1));
    expect(mutate.mock.calls[0][0]).toEqual({ gateway_urls: [eu] });
  });

  it("explains an invalid entry and does not save it", async () => {
    const mutate = setup([]);

    fireEvent.click(screen.getByRole("button", { name: "Add gateway URL" }));
    fillLastRow("", "https://us.example.com,https://eu.example.com");
    fireEvent.click(saveButton());

    expect(await screen.findByText("Enter a name")).toBeInTheDocument();
    expect(
      screen.getByText("Enter one http or https URL without credentials, a query, or a fragment"),
    ).toBeInTheDocument();
    expect(mutate).not.toHaveBeenCalled();
  });

  it("reports a rejected save and keeps the draft", async () => {
    const error = new Error("Only proxy admins can update UI settings.");
    setup([], error);

    fireEvent.click(screen.getByRole("button", { name: "Add gateway URL" }));
    fillLastRow("US", "https://us.example.com");
    fireEvent.click(saveButton());

    await waitFor(() => expect(toast.fromError).toHaveBeenCalledWith(error));
    expect(screen.getByLabelText("URL")).toHaveValue("https://us.example.com");
    expect(toast.success).not.toHaveBeenCalled();
  });
});
