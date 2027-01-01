import Papa from "papaparse";
import { describe, expect, it } from "vitest";

import { shareOfSpend, type TeamSpend, teamName, teamSpendCsv, teamSpendTotals } from "./teamSpendRows";

const core: TeamSpend = { team_id: "team-core", team_alias: "Core, Payments", developers: 4, requests: 120, spend: 30 };
const mobile: TeamSpend = { team_id: "team-mobile", team_alias: null, developers: 2, requests: 60, spend: 10 };
const noTeam: TeamSpend = { team_id: null, team_alias: null, developers: 1, requests: 5, spend: 0 };

describe("teamName", () => {
  it("prefers the alias, then the id, and is null for traffic with no team", () => {
    expect([core, mobile, noTeam].map(teamName)).toEqual(["Core, Payments", "team-mobile", null]);
  });
});

describe("teamSpendTotals", () => {
  it("sums spend and requests and counts only rows that belong to a team", () => {
    expect(teamSpendTotals([core, mobile, noTeam])).toEqual({ spend: 40, requests: 185, teams: 2 });
  });
});

describe("shareOfSpend", () => {
  it("divides by the total and is zero when nothing was spent", () => {
    expect(shareOfSpend(30, 40)).toBe(0.75);
    expect(shareOfSpend(0, 0)).toBe(0);
  });
});

describe("teamSpendCsv", () => {
  it("exports one row per API row with its raw values, quoting commas", () => {
    const parsed = Papa.parse<string[]>(teamSpendCsv([core, noTeam]), { skipEmptyLines: true });
    expect(parsed.data).toEqual([
      ["team_id", "team_alias", "developers", "requests", "spend_usd"],
      ["team-core", "Core, Payments", "4", "120", "30"],
      ["", "", "1", "5", "0"],
    ]);
  });

  it("neutralises a team alias that a spreadsheet would run as a formula", () => {
    const parsed = Papa.parse<string[]>(teamSpendCsv([{ ...mobile, team_alias: "=HYPERLINK(1)" }]));
    expect(parsed.data[1][1]).toBe("'=HYPERLINK(1)");
  });

  it("keeps the header when there are no rows", () => {
    expect(Papa.parse<string[]>(teamSpendCsv([]), { skipEmptyLines: true }).data).toEqual([
      ["team_id", "team_alias", "developers", "requests", "spend_usd"],
    ]);
  });
});
