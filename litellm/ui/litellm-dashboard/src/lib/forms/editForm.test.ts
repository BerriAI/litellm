import { describe, expect, it } from "vitest";
import { z } from "zod";

import { checkEditForm } from "../../../tests/forms/checkEditForm";
import { changedFields, type EditFormFields, kindsFor, openValues, requestBody, rulesFor } from "./editForm";

interface Patch {
  alias?: string | null;
  role?: string | null;
  budget?: number | null;
  period?: string | null;
  tpm?: number | null;
  models?: string[] | null;
  metadata?: Record<string, unknown> | null;
  permission?: { servers?: string[]; tools?: Record<string, string[]> };
}
const { text, choice, number, limit, list, listsByKey, json, together } = kindsFor<Patch>();
const fields = {
  alias: text("alias"),
  role: choice("role"),
  money: together({ budget: limit("budget"), period: choice("period") }),
  tpm: number("tpm", { rule: z.string().regex(/^\d*$/) }),
  models: list("models"),
  metadata: json("metadata"),
  servers: list("permission.servers"),
  tools: listsByKey("permission.tools"),
};
const record = {
  alias: "a",
  role: "admin",
  budget: 0.004,
  period: "30d",
  tpm: 5,
  models: ["m"],
  metadata: { team: "x" },
  permission: { servers: ["s"], tools: { s: ["read"] }, skills: ["kept"] },
};

const edit = (patch: Record<string, unknown>, from: object = record, form: EditFormFields = fields) => {
  const values = { ...openValues(form, from), ...patch };
  return requestBody(
    changedFields(form, from, values, (name) => name in patch),
    values,
  );
};

describe("the shared check", () => checkEditForm(fields, record));

describe("what an edit form sends", () => {
  it.each([
    ["an empty number as null", { tpm: "" }, { tpm: null }],
    ["zero as zero", { tpm: "0" }, { tpm: 0 }],
    ["no choice as null", { role: "" }, { role: null }],
    ["an emptied list", { models: [] }, { models: [] }],
    ["an emptied JSON box as null", { metadata: " " }, { metadata: null }],
    ["a key with an empty list", { tools: { s: [] } }, { permission: { tools: { s: [] } } }],
    [
      "two fields of one object together",
      { servers: ["s", "t"], tools: {} },
      { permission: { servers: ["s", "t"], tools: {} } },
    ],
    [
      "every member of a group when one changes",
      { money: { budget: null, period: "30d" } },
      { budget: null, period: "30d" },
    ],
  ])("%s", (_, patch, body) => expect(edit(patch)).toStrictEqual(body));

  it.each([
    ["a number written another way", { tpm: "5.0" }],
    ["JSON with other spacing", { metadata: '{"team":"x"}' }],
    ["map keys in the same state", { tools: { s: ["read"] } }],
  ])("nothing for %s", (_, patch) => expect(edit(patch)).toStrictEqual({}));

  it("nothing for a value that differs but was not edited by the person", () => {
    const values = { ...openValues(fields, record), alias: "written on load" };
    expect(changedFields(fields, record, values, () => false)).toEqual([]);
  });
});

describe("opening a record", () => {
  it("shows a missing value as empty and sends nothing for it", () => {
    const empty = {
      alias: "",
      role: "",
      money: { budget: null, period: "" },
      tpm: "",
      models: [],
      metadata: "",
      servers: [],
      tools: {},
    };
    expect(openValues(fields, {})).toEqual(empty);
    expect(changedFields(fields, {}, openValues(fields, {}), () => true)).toEqual([]);
  });

  it("opens with a stored value of the wrong type, and keeps it when another field is edited", () => {
    const damaged = { ...record, models: "all" };
    expect(openValues(fields, damaged).models).toEqual([]);
    expect(edit({ alias: "b" }, damaged)).toStrictEqual({ alias: "b" });
  });
});

describe("rules", () => {
  const values = { ...openValues(fields, record), tpm: "x" };
  it("check an edited field", () =>
    expect(rulesFor(fields, (name) => name === "tpm").safeParse(values).success).toBe(false));
  it.each([
    ["text that does not parse", '{"a"', false],
    ["JSON that is not an object", "[1]", false],
    ["an object", '{"a":1}', true],
    ["an empty box", " ", true],
  ])("a JSON box: %s", (_, metadata, ok) =>
    expect(rulesFor(fields, (name) => name === "metadata").safeParse({ ...values, metadata }).success).toBe(ok),
  );
  it("leave an untouched field alone", () =>
    expect(rulesFor(fields, (name) => name === "alias").safeParse(values).success).toBe(true));
});
