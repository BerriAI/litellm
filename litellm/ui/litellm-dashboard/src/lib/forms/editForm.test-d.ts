import { describe, expectTypeOf, it } from "vitest";

import { type BodyOf, kindsFor, type ValuesOf } from "./editForm";

interface Patch {
  alias?: string | null;
  budget?: number | null;
  permission?: { servers?: string[] };
}
const { text, limit, list, together } = kindsFor<Patch>();

describe("an edit form's types", () => {
  it("derives the values and the request from the fields", () => {
    const fields = {
      alias: text("alias"),
      money: together({ cap: limit("budget") }),
      servers: list("permission.servers"),
    };
    expectTypeOf<ValuesOf<typeof fields>>().toEqualTypeOf<{
      alias: string;
      money: { cap: string | null };
      servers: string[];
    }>();
    expectTypeOf<BodyOf<typeof fields>>().toEqualTypeOf<Patch>();
  });

  it("refuses a path that is not in the request, or holds another type", () => {
    // @ts-expect-error the request has no such key
    text("alais");
    // @ts-expect-error a number is not text
    text("budget");
  });
});
