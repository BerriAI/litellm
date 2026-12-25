import { describe, expect, it } from "vitest";

import { accountsToSend } from "./accountsToSend";

const list = [{ id: "build", auth_type: "bearer_token" as const }];

describe("accountsToSend", () => {
  it.each([
    ["an untouched editor", null, true, undefined],
    ["an edit the form hides", { list, isValid: true }, false, undefined],
    ["an invalid edit the form hides", { list, isValid: false }, false, undefined],
    ["a valid edit", { list, isValid: true }, true, list],
    ["an edit that empties the set", { list: [], isValid: true }, true, []],
    ["an invalid edit", { list, isValid: false }, true, "invalid"],
  ])("answers %s", (_name, edit, shown, sent) => {
    expect(accountsToSend(edit, shown)).toStrictEqual(sent);
  });
});
