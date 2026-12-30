import { expect, it } from "vitest";
import { insightsFilterParsers } from "./lensUrlState";

it.each(["2026-02-30", "2026-13-01", "2026-2-3", "yesterday", ""])("rejects %j, which is not a calendar day", (day) => {
  expect(insightsFilterParsers.date_from.parse(day)).toBeNull();
});

it("keeps a real leap day", () => {
  expect(insightsFilterParsers.date_to.parse("2028-02-29")).toBe("2028-02-29");
});
