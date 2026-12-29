import { beforeEach, describe, expect, it, vi } from "vitest";

import { fireEvent, renderWithProviders, screen, testQueryClient, waitFor } from "@/../tests/test-utils";
import { toast } from "@/lib/toast";

import GatewayUrlsSettings from "./GatewayUrlsSettings";

const network = vi.hoisted(() => ({ getUiSettings: vi.fn(), updateUiSettings: vi.fn() }));

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({ accessToken: "test-token" }),
}));

vi.mock("@/components/networking", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/components/networking")>()),
  ...network,
}));

const us = { name: "US", url: "https://us.example.com" };
const eu = { name: "EU", url: "https://eu.example.com" };

const setup = async (saved: readonly { name: string; url: string }[]) => {
  network.getUiSettings.mockResolvedValue({ values: { gateway_urls: saved } });
  network.updateUiSettings.mockResolvedValue({ status: "success" });
  renderWithProviders(<GatewayUrlsSettings />);
  await screen.findByRole("button", { name: "Add gateway URL" });
};

const fillLastRow = (name: string, url: string) => {
  fireEvent.change(screen.getAllByLabelText("Name").at(-1)!, { target: { value: name } });
  fireEvent.change(screen.getAllByLabelText("URL").at(-1)!, { target: { value: url } });
};
const saveButton = () => screen.getByRole("button", { name: "Save" });

describe("GatewayUrlsSettings", () => {
  beforeEach(() => {
    vi.resetAllMocks();
    testQueryClient.clear();
  });

  it("adds an entry after the saved ones and saves the whole list", async () => {
    await setup([us]);
    expect(saveButton()).toBeDisabled();

    fireEvent.click(screen.getByRole("button", { name: "Add gateway URL" }));
    fillLastRow(" EU ", " https://eu.example.com ");
    fireEvent.click(saveButton());

    await waitFor(() => expect(toast.success).toHaveBeenCalledWith("Gateway URLs updated successfully"));
    expect(network.updateUiSettings).toHaveBeenCalledWith("test-token", { gateway_urls: [us, eu] });
  });

  it("removes only the chosen entry", async () => {
    await setup([us, eu]);

    fireEvent.click(screen.getByRole("button", { name: "Remove gateway URL 1" }));
    fireEvent.click(saveButton());

    await waitFor(() => expect(network.updateUiSettings).toHaveBeenCalledTimes(1));
    expect(network.updateUiSettings).toHaveBeenCalledWith("test-token", { gateway_urls: [eu] });
  });

  it("explains an invalid entry and does not save it", async () => {
    await setup([]);

    fireEvent.click(screen.getByRole("button", { name: "Add gateway URL" }));
    fillLastRow("", "https://us.example.com,https://eu.example.com");
    fireEvent.click(saveButton());

    expect(await screen.findByText("Enter a name")).toBeInTheDocument();
    expect(
      screen.getByText("Enter one http or https URL without credentials, a query, or a fragment"),
    ).toBeInTheDocument();
    expect(network.updateUiSettings).not.toHaveBeenCalled();
  });

  it("reports a rejected save and keeps the draft", async () => {
    const error = new Error("Only proxy admins can update UI settings.");
    await setup([]);
    network.updateUiSettings.mockRejectedValue(error);

    fireEvent.click(screen.getByRole("button", { name: "Add gateway URL" }));
    fillLastRow("US", "https://us.example.com");
    fireEvent.click(saveButton());

    await waitFor(() => expect(toast.fromError).toHaveBeenCalledWith(error));
    expect(screen.getByLabelText("URL")).toHaveValue("https://us.example.com");
    expect(toast.success).not.toHaveBeenCalled();
  });

  it("offers nothing to edit when the saved list could not be loaded", async () => {
    network.getUiSettings.mockRejectedValue(new Error("Database not connected"));
    renderWithProviders(<GatewayUrlsSettings />);

    expect(await screen.findByText("Database not connected")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Add gateway URL" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Save" })).not.toBeInTheDocument();
  });
});
