import { describe, expect, it } from "vitest";

import { bareSavedToolNames } from "./savedToolNames";

const prefixes = ["ocean", "Blue Ocean", "ocean-1", null];

describe("bareSavedToolNames", () => {
  it.each([
    { saved: ["ocean-search", "fetch"], listed: ["search", "fetch"], bare: ["search", "fetch"] },
    { saved: ["Blue_Ocean-search"], listed: ["search"], bare: ["search"] },
    { saved: ["ocean-1-search", "search"], listed: ["search"], bare: ["search"] },
    { saved: ["ocean-search"], listed: ["ocean-search", "search"], bare: ["ocean-search"] },
    { saved: ["ocean-gone", "river-search"], listed: ["search"], bare: ["ocean-gone", "river-search"] },
  ])("reads $saved as $bare when the server lists $listed", ({ saved, listed, bare }) => {
    expect(bareSavedToolNames(saved, listed, prefixes)).toEqual(bare);
  });
});
