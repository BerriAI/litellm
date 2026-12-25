import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import RouterSettingsSummary from "./RouterSettingsSummary";

describe("RouterSettingsSummary", () => {
  it("should list each configured fallback mapping", () => {
    render(
      <RouterSettingsSummary
        routerSettings={{
          fallbacks: [{ "gpt-4": ["gpt-4o", "claude-sonnet"] }, { "gpt-4o": ["gpt-4o-mini"] }],
          num_retries: 3,
        }}
      />,
    );

    expect(screen.getByText("gpt-4")).toBeInTheDocument();
    expect(screen.getByText("gpt-4o, claude-sonnet")).toBeInTheDocument();
    expect(screen.getByText("gpt-4o")).toBeInTheDocument();
    expect(screen.getByText("gpt-4o-mini")).toBeInTheDocument();
    expect(screen.getByText("Number of Retries: 3")).toBeInTheDocument();
  });

  it("should name a dict fallback target by its model", () => {
    render(
      <RouterSettingsSummary
        routerSettings={{ fallbacks: [{ "gpt-4": [{ model: "gpt-4o", reasoning_effort: "none" }, "claude-sonnet"] }] }}
      />,
    );

    expect(screen.getByText("gpt-4o, claude-sonnet")).toBeInTheDocument();
  });

  it("should list each weighted model group with its deployment weights", () => {
    render(<RouterSettingsSummary routerSettings={{ weights: { "gpt-5": { "dep-a": 9, "dep-b": 1 }, empty: {} } }} />);

    expect(screen.getByText("Deployment Weights:")).toBeInTheDocument();
    expect(screen.getByText("gpt-5")).toBeInTheDocument();
    expect(screen.getByText("dep-a: 9, dep-b: 1")).toBeInTheDocument();
    expect(screen.queryByText("empty")).not.toBeInTheDocument();
  });

  it("should show the empty state when every setting is null", () => {
    render(<RouterSettingsSummary routerSettings={{ fallbacks: null, num_retries: null }} />);

    expect(screen.getByText("No router settings configured")).toBeInTheDocument();
  });
});
