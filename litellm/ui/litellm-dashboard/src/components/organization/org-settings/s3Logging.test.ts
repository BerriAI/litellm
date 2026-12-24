import { describe, expect, it } from "vitest";

import { metadataWithLogging, storedLogging, withoutLogging } from "./s3Logging";

const s3 = {
  callback_name: "s3_v2",
  callback_type: "success_and_failure",
  callback_vars: { s3_bucket_name: "org-logs" },
};
const langfuse = { callback_name: "langfuse", callback_type: "success", callback_vars: { langfuse_host: "h" } };
const unknown = { callback_name: "unknown", callback_type: "success_and_failure", callback_vars: {} };

describe("storedLogging", () => {
  it.each([
    ["no metadata", null],
    ["no logging", { cost_center: "eng" }],
    ["null logging", { logging: null }],
    ["an empty list", { logging: [] }],
    ["an empty object", { logging: {} }],
    ["an empty string", { logging: "" }],
  ])("reads %s as no entries", (_name, metadata) => {
    expect(storedLogging(metadata)).toEqual([]);
  });

  it("returns every stored entry, whether it is a list or a JSON string", () => {
    expect(storedLogging({ logging: [s3, langfuse] })).toEqual([s3, langfuse]);
    expect(storedLogging({ logging: JSON.stringify([langfuse]) })).toEqual([langfuse]);
  });

  it("reads optional fields saved as null through the API", () => {
    const vars = { s3_bucket_name: "org-logs", s3_region_name: null };

    expect(storedLogging({ logging: [{ callback_name: "s3_v2", callback_type: null, callback_vars: vars }] })).toEqual([
      { ...s3, callback_vars: { s3_bucket_name: "org-logs", s3_region_name: "" } },
    ]);
  });

  it.each([
    ["text that is not JSON", "broken"],
    ["an object in place of the list", { a: 1 }],
    ["a list item that is not an object", ["broken"]],
  ])("still shows %s", (_name, logging) => {
    expect(storedLogging({ logging })).toEqual([expect.objectContaining(unknown)]);
  });
});

describe("withoutLogging", () => {
  it("leaves out logging and nothing else", () => {
    expect(withoutLogging({ a: 1, logging: [s3] })).toEqual({ a: 1 });
    expect(withoutLogging(null)).toEqual({});
  });
});

describe("metadataWithLogging", () => {
  it("saves the entries it is given and keeps the other metadata", () => {
    const next = { ...s3, callback_vars: { s3_bucket_name: "new-logs" } };

    expect(metadataWithLogging({ a: 1, logging: [s3] }, [next])).toEqual({ a: 1, logging: [next] });
    expect(metadataWithLogging(null, [next])).toEqual({ logging: [next] });
  });

  it("drops logging when no entry is left", () => {
    expect(metadataWithLogging({ a: 1, logging: [s3] }, [])).toEqual({ a: 1 });
  });

  it.each([
    ["success", "success"],
    ["failure", "failure"],
    ["success_and_failure", "success_and_failure"],
    ["sometimes", "success_and_failure"],
  ])("saves a bucket stored with the event type %s as %s", (stored, saved) => {
    expect(metadataWithLogging({}, [{ ...s3, callback_type: stored }])).toEqual({
      logging: [{ ...s3, callback_type: saved }],
    });
  });

  it("drops blank values so they fall back to the proxy's settings", () => {
    const typed = {
      ...s3,
      callback_vars: { s3_bucket_name: " org-logs ", s3_region_name: "", s3_path: "  " },
    };

    expect(metadataWithLogging({}, [typed])).toEqual({ logging: [s3] });
  });

  it("sends an entry it does not support unchanged so the proxy can reject it", () => {
    const entry = { ...langfuse, callback_vars: { langfuse_host: "" } };

    expect(metadataWithLogging({}, [entry, s3])).toEqual({ logging: [entry, s3] });
  });
});
