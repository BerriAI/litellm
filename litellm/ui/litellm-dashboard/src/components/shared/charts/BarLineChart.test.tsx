import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { BarLineChart } from "./BarLineChart";

const DATA = [
  { month: "Nov", spend: 400, prs: 6 },
  { month: "Dec", spend: 600, prs: null },
];
const BAR = { key: "spend", label: "AI spend", color: "#111111", format: (value: number) => `$${value}` };
const LINE = { key: "prs", label: "Merged PRs", color: "#222222", format: (value: number) => `${value} PRs` };

describe("BarLineChart", () => {
  it("scales each series on its own axis and names both in the legend", () => {
    render(<BarLineChart data={DATA} xKey="month" bar={BAR} line={LINE} note="Same days" />);
    expect(screen.getByText("AI spend")).toBeInTheDocument();
    expect(screen.getByText("Merged PRs")).toBeInTheDocument();
    expect(screen.getByText("Same days")).toBeInTheDocument();
    expect(screen.getByText("$800")).toBeInTheDocument();
    expect(screen.getByText("8 PRs")).toBeInTheDocument();
  });

  it("labels measured line points only, never a missing one as zero", () => {
    render(<BarLineChart data={DATA} xKey="month" bar={BAR} line={LINE} />);
    expect(screen.getAllByText("6 PRs").length).toBeGreaterThan(0);
    expect(screen.queryByText("null PRs")).not.toBeInTheDocument();
  });

  it("shows bars alone when there is no line", () => {
    render(<BarLineChart data={DATA} xKey="month" bar={BAR} />);
    expect(screen.queryByText("Merged PRs")).not.toBeInTheDocument();
    expect(screen.getByText("$800")).toBeInTheDocument();
  });
});
