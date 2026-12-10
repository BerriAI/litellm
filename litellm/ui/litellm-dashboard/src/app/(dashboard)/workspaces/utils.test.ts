import { describe, expect, it } from "vitest";
import type { Workspace } from "@/lib/http/workspacesService";
import { budgetIsExhausted, budgetShare, formatUsd, needsTeamChoice, workspacePhase } from "./utils";

const workspace = (state: Workspace["state"]): Workspace => ({ id: "ab12", user_id: "dev-1", state, created_at: 0 });

describe("workspacePhase", () => {
  it("is none before the developer has a workspace", () => {
    expect(workspacePhase({ workspace: undefined, ready: false })).toBe("none");
  });

  it("is starting while a running workspace does not answer yet", () => {
    expect(workspacePhase({ workspace: workspace("running"), ready: false })).toBe("starting");
  });

  it("is running once the workspace answers", () => {
    expect(workspacePhase({ workspace: workspace("running"), ready: true })).toBe("running");
  });

  it("keeps a removed user's workspace distinct from an ordinary stop", () => {
    expect(workspacePhase({ workspace: workspace("user_removed"), ready: false })).toBe("removed");
    expect(workspacePhase({ workspace: workspace("stopped"), ready: false })).toBe("stopped");
  });
});

describe("needsTeamChoice", () => {
  it("only asks when the developer is on more than one team", () => {
    expect(needsTeamChoice([])).toBe(false);
    expect(needsTeamChoice([{ id: "a", alias: "A" }])).toBe(false);
    expect(
      needsTeamChoice([
        { id: "a", alias: "A" },
        { id: "b", alias: "B" },
      ]),
    ).toBe(true);
  });
});

describe("budgetShare", () => {
  it("is null when there is no budget to measure against", () => {
    expect(budgetShare(3, undefined)).toBeNull();
    expect(budgetShare(3, 0)).toBeNull();
    expect(budgetShare(undefined, 10)).toBeNull();
  });

  it("is the spent fraction, capped at the whole budget", () => {
    expect(budgetShare(2.5, 10)).toBe(0.25);
    expect(budgetShare(12, 10)).toBe(1);
  });
});

describe("budgetIsExhausted", () => {
  it("is true when either the workspace key or the team has spent its budget", () => {
    expect(budgetIsExhausted({ spend: 5, budget: 5 })).toBe(true);
    expect(budgetIsExhausted({ spend: 1, teamSpend: 20, teamBudget: 20 })).toBe(true);
  });

  it("is false with budget left or no budget set", () => {
    const withinBudget = { spend: 1, budget: 5, teamSpend: 2, teamBudget: 20 };
    expect(budgetIsExhausted(withinBudget)).toBe(false);
    expect(budgetIsExhausted({ spend: 100 })).toBe(false);
    expect(budgetIsExhausted(undefined)).toBe(false);
  });
});

describe("formatUsd", () => {
  it("keeps sub-dollar spend visible instead of rounding it to zero", () => {
    expect(formatUsd(0.0042, "en")).toBe("$0.0042");
  });

  it("uses cents for whole-dollar amounts", () => {
    expect(formatUsd(12.5, "en")).toBe("$12.50");
    expect(formatUsd(0, "en")).toBe("$0.00");
  });

  it("is null when the amount is unknown", () => {
    expect(formatUsd(undefined, "en")).toBeNull();
  });
});
