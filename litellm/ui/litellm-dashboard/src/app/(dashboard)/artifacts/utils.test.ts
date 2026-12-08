import { describe, expect, it } from "vitest";

import { parseShareList, selectableVisibilities } from "./utils";

describe("parseShareList", () => {
  it("splits on commas, spaces and newlines, lowercases, and drops duplicates and blanks", () => {
    expect(parseShareList(" Ana@Example.com, bo@example.com\nana@example.com ;; ")).toEqual([
      "ana@example.com",
      "bo@example.com",
    ]);
  });

  it("returns an empty list for blank input, which clears the invite list", () => {
    expect(parseShareList("  \n ")).toEqual([]);
  });
});

describe("selectableVisibilities", () => {
  it("offers public only when the gateway allows public links", () => {
    expect(selectableVisibilities(false, true, "private")).toEqual(["private", "team", "org"]);
    expect(selectableVisibilities(true, true, "private")).toEqual(["private", "team", "org", "public"]);
  });

  it("offers team only for an artifact that has a team", () => {
    expect(selectableVisibilities(false, false, "private")).toEqual(["private", "org"]);
  });

  it("keeps the current visibility selectable even when it could not be chosen again", () => {
    expect(selectableVisibilities(false, false, "public")).toEqual(["private", "org", "public"]);
  });
});
