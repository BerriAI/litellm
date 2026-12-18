import { render, screen } from "@testing-library/react";
import React from "react";
import { describe, expect, it } from "vitest";
import {
  STACKED_USAGE_PALETTE,
  StackedUsageChart,
  StackedUsageComparisonSummary,
  StackedUsageComparisonTooltip,
  StackedUsageTooltipRow,
} from "./StackedUsageChart";

const usd = (value: number) => `$${value.toFixed(2)}`;

describe("StackedUsageChart", () => {
  it("stacks one bar per series per bucket in the shared palette, in series order", () => {
    const { container } = render(
      <StackedUsageChart
        data={[
          { day: "Oct 1", a: 1, b: 2 },
          { day: "Oct 2", a: 3, b: 4 },
        ]}
        series={["a", "b"]}
        xKey="day"
        format={usd}
      />,
    );
    const fills = Array.from(container.querySelectorAll("path.recharts-rectangle")).map((bar) =>
      bar.getAttribute("fill"),
    );
    expect(fills).toHaveLength(4);
    expect(new Set(fills)).toEqual(new Set([STACKED_USAGE_PALETTE[0], STACKED_USAGE_PALETTE[1]]));
  });

  it("lets a caller override a series color, e.g. a slate Other bucket", () => {
    const { container } = render(
      <StackedUsageChart
        data={[{ day: "Oct 1", a: 1, Other: 2 }]}
        series={["a", "Other"]}
        colors={[STACKED_USAGE_PALETTE[0], "#94a3b8"]}
        xKey="day"
        format={usd}
      />,
    );
    const fills = Array.from(container.querySelectorAll("path.recharts-rectangle")).map((bar) =>
      bar.getAttribute("fill"),
    );
    expect(fills).toContain("#94a3b8");
  });

  it("renders dashed ghost bars only for buckets with a positive comparison delta", () => {
    const { container } = render(
      <StackedUsageChart
        data={[
          { day: "Oct 1", a: 10, delta: 5 },
          { day: "Oct 2", a: 10, delta: 0 },
        ]}
        series={["a"]}
        xKey="day"
        format={usd}
        comparison={{
          dataKey: "delta",
          counterfactualLabel: "Without routing",
          actualLabel: "Spent",
          savedLabel: "Saved",
          savingsFor: (d) => (d === "Oct 1" ? 5 : 0),
        }}
      />,
    );
    expect(container.querySelectorAll('[data-slot="comparison-ghost-bar"]')).toHaveLength(1);
  });
});

describe("StackedUsageTooltipRow", () => {
  it("formats the value and keeps it apart from a long series name", () => {
    render(<StackedUsageTooltipRow value={0.091} name="cerebras/gpt-oss-120b" color="#a855f7" format={usd} />);
    expect(screen.getByText("cerebras/gpt-oss-120b")).toBeInTheDocument();
    expect(screen.getByText("$0.09")).toBeInTheDocument();
    expect(screen.queryByText("0.091")).not.toBeInTheDocument();
  });

  it("renders nothing for a zero value, so a day lists only what it used", () => {
    const { container } = render(<StackedUsageTooltipRow value={0} name="gpt-4.1-mini" color="#3b82f6" format={usd} />);
    expect(container).toBeEmptyDOMElement();
  });
});

describe("StackedUsageComparisonSummary", () => {
  it("renders actual spend, counterfactual spend, and positive savings", () => {
    render(
      <StackedUsageComparisonSummary
        actual={120}
        savings={45}
        actualLabel="Spent"
        counterfactualLabel="Without routing"
        savedLabel="Saved"
        format={usd}
      />,
    );

    expect(screen.getByText("Spent")).toBeInTheDocument();
    expect(screen.getByText("$120.00")).toBeInTheDocument();
    expect(screen.getByText("Without routing")).toBeInTheDocument();
    expect(screen.getByText("$165.00")).toBeInTheDocument();
    expect(screen.getByText("Saved")).toBeInTheDocument();
    expect(screen.getByText("$45.00")).toBeInTheDocument();
  });

  it("renders negative savings with a leading minus sign", () => {
    render(
      <StackedUsageComparisonSummary
        actual={100}
        savings={-12.5}
        actualLabel="Spent"
        counterfactualLabel="Without routing"
        savedLabel="Saved"
        format={usd}
      />,
    );

    expect(screen.getByText("$87.50")).toBeInTheDocument();
    expect(screen.getByText("-$12.50")).toBeInTheDocument();
  });
});

describe("StackedUsageComparisonTooltip", () => {
  const comparison = {
    dataKey: "__delta",
    counterfactualLabel: "Without routing",
    actualLabel: "Spent",
    savedLabel: "Saved",
    savingsFor: (x: string) => (x === "2026-10-01" ? 30 : undefined),
  };

  it("returns null when inactive or payload is empty", () => {
    const { container: inactive } = render(
      <StackedUsageComparisonTooltip
        active={false}
        payload={[{ dataKey: "s0", value: 10, payload: { date: "2026-10-01" } }]}
        xKey="date"
        xLabel={(d) => d}
        series={["s0"]}
        format={usd}
        comparison={comparison}
      />,
    );
    expect(inactive).toBeEmptyDOMElement();

    const { container: empty } = render(
      <StackedUsageComparisonTooltip
        active
        payload={[]}
        xKey="date"
        xLabel={(d) => d}
        series={["s0"]}
        format={usd}
        comparison={comparison}
      />,
    );
    expect(empty).toBeEmptyDOMElement();
  });

  it("filters out the comparison delta bar, maps series labels, and looks up bucket totals and savings", () => {
    render(
      <StackedUsageComparisonTooltip
        active
        payload={[
          { dataKey: "s0", value: 40, color: "#ec4899", payload: { date: "2026-10-01" } },
          { dataKey: "s1", value: 0, color: "#a855f7", payload: { date: "2026-10-01" } },
          { dataKey: "__delta", value: 30, color: "transparent", payload: { date: "2026-10-01" } },
        ]}
        xKey="date"
        xLabel={(d) => (d === "2026-10-01" ? "Oct 1" : d)}
        series={["s0", "s1"]}
        labels={["claude-haiku-4-5", "gpt-5"]}
        format={usd}
        totalFor={(d) => (d === "2026-10-01" ? 40 : undefined)}
        comparison={comparison}
      />,
    );

    expect(screen.getByText("Oct 1")).toBeInTheDocument();
    expect(screen.getByText("claude-haiku-4-5")).toBeInTheDocument();
    expect(screen.queryByText("gpt-5")).not.toBeInTheDocument();
    expect(screen.queryByText("__delta")).not.toBeInTheDocument();
    expect(screen.getByText("Spent")).toBeInTheDocument();
    expect(screen.getByText("Without routing")).toBeInTheDocument();
    expect(screen.getByText("$70.00")).toBeInTheDocument();
    expect(screen.getByText("Saved")).toBeInTheDocument();
    expect(screen.getByText("$30.00")).toBeInTheDocument();
  });

  it("omits the comparison summary when bucket total or savings lookup returns undefined", () => {
    render(
      <StackedUsageComparisonTooltip
        active
        payload={[{ dataKey: "s0", value: 25, color: "#ec4899", payload: { date: "2026-10-02" } }]}
        xKey="date"
        xLabel={(d) => d}
        series={["s0"]}
        labels={["claude-haiku-4-5"]}
        format={usd}
        totalFor={() => 25}
        comparison={comparison}
      />,
    );

    expect(screen.getByText("claude-haiku-4-5")).toBeInTheDocument();
    expect(screen.queryByText("Without routing")).not.toBeInTheDocument();
  });
});
