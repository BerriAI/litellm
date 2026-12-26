import { describe, expect, it } from "vitest";

import { serviceGrantChange } from "./serviceGrant";

describe("serviceGrantChange", () => {
  it.each([
    ["nothing was granted or chosen", null, []],
    ["the field was never shown", ["stripe"], undefined],
    ["the same services are listed in another order", ["stripe", "warehouse"], ["warehouse", "stripe"]],
  ])("sends nothing when %s", (_, before, after) => {
    expect(serviceGrantChange(before, after)).toEqual({});
  });

  it.each([
    ["one is added", ["stripe"], ["stripe", "warehouse"]],
    ["one is swapped for another", ["stripe"], ["warehouse"]],
    ["the last one is removed", ["stripe"], []],
  ])("sends the whole new list when %s", (_, before, after) => {
    expect(serviceGrantChange(before, after)).toEqual({ services: after });
  });
});
