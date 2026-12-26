import { describe, expect, it } from "vitest";

import { bareSavedToolNames, savedSpellingsOf } from "./savedToolNames";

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

describe("savedSpellingsOf", () => {
  it.each([
    {
      selected: ["search", "fetch"],
      saved: ["ocean-search"],
      listed: ["search", "fetch"],
      sends: ["ocean-search", "fetch"],
    },
    { selected: ["fetch"], saved: ["ocean-search", "fetch"], listed: ["search", "fetch"], sends: ["fetch"] },
    { selected: [], saved: ["ocean-1-search", "search"], listed: ["search"], sends: [] },
    {
      selected: ["ocean-search", "fetch"],
      saved: ["ocean-ocean-search"],
      listed: ["ocean-search", "search", "fetch"],
      sends: ["ocean-ocean-search", "fetch"],
    },
    { selected: ["ocean-gone", "search"], saved: ["ocean-gone"], listed: ["search"], sends: ["ocean-gone", "search"] },
  ])("saves $sends when $selected is chosen over $saved", ({ selected, saved, listed, sends }) => {
    expect(savedSpellingsOf(selected, saved, listed, prefixes)).toEqual(sends);
  });
});
