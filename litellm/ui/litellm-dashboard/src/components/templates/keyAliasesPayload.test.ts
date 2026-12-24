import { describe, expect, it } from "vitest";

import { keyAliasesUpdate, storedKeyAliases } from "./keyAliasesPayload";

describe("storedKeyAliases", () => {
  it("keeps every alias that maps to a model name", () => {
    expect(storedKeyAliases({ "team-fast": "gpt-4o-mini", "team-smart": "gpt-4o" })).toEqual({
      "team-fast": "gpt-4o-mini",
      "team-smart": "gpt-4o",
    });
  });

  it("drops entries whose target is not a model name", () => {
    expect(storedKeyAliases({ "team-fast": "gpt-4o-mini", nested: { model: "gpt-4o" }, count: 3 })).toEqual({
      "team-fast": "gpt-4o-mini",
    });
  });

  it.each([undefined, null, "gpt-4o", ["gpt-4o"]])("reads %j as no aliases", (aliases) => {
    expect(storedKeyAliases(aliases)).toEqual({});
  });
});

describe("keyAliasesUpdate", () => {
  const stored = { "team-fast": "gpt-4o-mini", "team-smart": "gpt-4o" };

  it("leaves aliases off the update when the editor still holds the stored map", () => {
    expect(keyAliasesUpdate({ "team-smart": "gpt-4o", "team-fast": "gpt-4o-mini" }, stored)).toBeUndefined();
  });

  it("sends the whole edited map when an alias is added", () => {
    const edited = { ...stored, "team-cheap": "gpt-4.1-nano" };
    expect(keyAliasesUpdate(edited, stored)).toEqual(edited);
  });

  it("sends the edited map when an alias is retargeted", () => {
    expect(keyAliasesUpdate({ "team-fast": "gpt-4.1-nano", "team-smart": "gpt-4o" }, stored)).toEqual({
      "team-fast": "gpt-4.1-nano",
      "team-smart": "gpt-4o",
    });
  });

  it("sends the edited map when an alias is renamed", () => {
    expect(keyAliasesUpdate({ "team-quick": "gpt-4o-mini", "team-smart": "gpt-4o" }, stored)).toEqual({
      "team-quick": "gpt-4o-mini",
      "team-smart": "gpt-4o",
    });
  });

  it("sends an empty map when every stored alias is removed", () => {
    expect(keyAliasesUpdate({}, stored)).toEqual({});
  });

  it("sends nothing for a key that never had aliases and still has none", () => {
    expect(keyAliasesUpdate({}, {})).toBeUndefined();
  });
});
