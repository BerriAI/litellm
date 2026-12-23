import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import { renderWithProviders } from "../../../../../tests/test-utils";
import VSCodeCopilotView from "./VSCodeCopilotView";

describe("VSCodeCopilotView", () => {
  it("rewrites the managed policy when a rollout setting is turned off", async () => {
    const user = userEvent.setup();
    renderWithProviders(<VSCodeCopilotView />);

    expect(screen.getByText(/"litellm.hideModelsOutsideGateway": true/)).toBeInTheDocument();
    await user.click(screen.getByRole("switch", { name: "Hide models that bypass the gateway" }));

    expect(screen.getByText(/"litellm.hideModelsOutsideGateway": false/)).toBeInTheDocument();
  });

  it("opens the developers tab on failing requests and filters by status", async () => {
    const user = userEvent.setup();
    renderWithProviders(<VSCodeCopilotView />, { searchParams: "?tab=developers" });

    const table = screen.getByRole("table");
    expect(within(table).getByText("Arjun Mehta")).toBeInTheDocument();
    expect(within(table).queryByText("Priya Raman")).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /^Connected/ }));

    expect(within(table).getByText("Priya Raman")).toBeInTheDocument();
    expect(within(table).queryByText("Arjun Mehta")).not.toBeInTheDocument();
  });

  it("totals team spend from the rows on the spend tab", () => {
    renderWithProviders(<VSCodeCopilotView />, { searchParams: "?tab=spend" });

    expect(screen.getAllByText("$31,460.25").length).toBeGreaterThan(0);
    expect(screen.getAllByText("166,720").length).toBeGreaterThan(0);
    expect(screen.getByText("412 of 480")).toBeInTheDocument();
  });
});
