import { describe, expect, it } from "vitest";

import { buildCloudZeroCreatePayload, buildCloudZeroUpdatePayload } from "./cloudZeroPayload";

describe.each([
  ["create", buildCloudZeroCreatePayload],
  ["update", buildCloudZeroUpdatePayload],
])("CloudZero %s payload", (_label, build) => {
  it("passes a filled form through verbatim", () => {
    const values = { api_key: "cz-key", connection_id: "conn-1", timezone: "America/New_York" };

    expect(build(values)).toStrictEqual(values);
  });

  it("falls back to UTC when the timezone is blank", () => {
    expect(build({ api_key: "cz-key", connection_id: "conn-1", timezone: "" }).timezone).toBe("UTC");
  });
});

describe("buildCloudZeroUpdatePayload", () => {
  it("omits the api_key key entirely when the field is blank, so a stored secret survives an untouched save", () => {
    const payload = buildCloudZeroUpdatePayload({ api_key: "", connection_id: "conn-1", timezone: "UTC" });

    expect(payload).toStrictEqual({ connection_id: "conn-1", timezone: "UTC" });
  });
});
