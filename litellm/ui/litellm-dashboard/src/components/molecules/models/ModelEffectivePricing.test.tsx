import React from "react";
import { describe, expect, it } from "vitest";
import { render, screen, within } from "@testing-library/react";

import { ModelEffectivePricing } from "./ModelEffectivePricing";

describe("ModelEffectivePricing", () => {
  it("shows each price in effect and whether it is custom or from the cost map", () => {
    render(
      <ModelEffectivePricing
        modelInfo={{
          pricing_overrides: ["input_cost_per_token"],
          input_cost_per_token: 0.000009,
          output_cost_per_token: 0.000015,
        }}
      />,
    );

    const inputRow = screen.getByRole("row", { name: /input_cost_per_token/ });
    expect(within(inputRow).getByText("$9 / 1M tokens")).toBeInTheDocument();
    expect(within(inputRow).getByText("Custom")).toBeInTheDocument();

    const outputRow = screen.getByRole("row", { name: /output_cost_per_token/ });
    expect(within(outputRow).getByText("$15 / 1M tokens")).toBeInTheDocument();
    expect(within(outputRow).getByText("Cost map")).toBeInTheDocument();
  });

  it("says so when the model has no prices", () => {
    render(<ModelEffectivePricing modelInfo={{ id: "abc" }} />);
    expect(
      screen.getByText("No prices are set for this model, so its requests are tracked at $0."),
    ).toBeInTheDocument();
  });
});
