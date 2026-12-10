import { describe, expect, it } from "vitest";
import type { KeyResponse } from "../key_team_helpers/key_list";
import { keyEditFormSchema, toKeyEditFormValues, toSubmittedValues } from "./keyEditFormValues";

const parse = (values: Record<string, unknown>) => keyEditFormSchema.safeParse(values);

it("loads the stored IP allowlist and clears it only when edited", () => {
  const values = toKeyEditFormValues({ allowed_ips: ["192.0.2.1", "2001:db8::/32"] } as KeyResponse);
  const gates = { canViewPolicies: true, canViewPrompts: true };
  expect(values.allowed_ips).toBe("192.0.2.1, 2001:db8::/32");
  expect(toSubmittedValues(values, gates)).not.toHaveProperty("allowed_ips");
  expect(toSubmittedValues({ ...values, allowed_ips: "" }, { ...gates, allowedIpsChanged: true })).toHaveProperty(
    "allowed_ips",
    [],
  );
});

describe("tpd_limit round trip", () => {
  const keyData = { token: "tok", models: [], rpm_limit: 5, tpd_limit: 250000 } as unknown as KeyResponse;

  it("hydrates the stored daily batch budget into the edit form", () => {
    expect(toKeyEditFormValues(keyData)).toMatchObject({ rpm_limit: 5, tpd_limit: 250000 });
  });

  it("submits tpd_limit next to the minute limits", () => {
    const submitted = toSubmittedValues(toKeyEditFormValues(keyData), { canViewPolicies: true, canViewPrompts: true });
    expect(submitted).toMatchObject({ rpm_limit: 5, tpd_limit: 250000 });
  });

  it("submits null when the operator cleared tpd_limit", () => {
    const submitted = toSubmittedValues(
      { ...toKeyEditFormValues(keyData), tpd_limit: null },
      { canViewPolicies: true, canViewPrompts: true },
    );
    expect(submitted.tpd_limit).toBeNull();
  });
});

describe("disallowed_models round trip", () => {
  const gates = { canViewPolicies: true, canViewPrompts: true };
  const keyData = { token: "tok", models: ["gpt-4o"], disallowed_models: ["gpt-4o-mini"] } as unknown as KeyResponse;

  it("hydrates the stored disallowed models and submits them unchanged", () => {
    const values = toKeyEditFormValues(keyData);
    expect(values.disallowed_models).toEqual(["gpt-4o-mini"]);
    expect(toSubmittedValues(values, gates).disallowed_models).toEqual(["gpt-4o-mini"]);
  });

  it("submits an empty list when the operator clears every disallowed model", () => {
    const values = keyEditFormSchema.parse({ ...toKeyEditFormValues(keyData), disallowed_models: [] });
    expect(JSON.parse(JSON.stringify(toSubmittedValues(values, gates)))).toHaveProperty("disallowed_models", []);
  });
});

describe("keyEditFormSchema", () => {
  it("accepts an empty form", () => {
    expect(parse({}).success).toBe(true);
  });

  it("rejects a fractional estimated output tokens value", () => {
    expect(parse({ default_estimated_output_tokens: "12.5" }).success).toBe(false);
  });

  it("rejects a zero or negative estimated output tokens value", () => {
    expect(parse({ default_estimated_output_tokens: "-5" }).success).toBe(false);
    expect(parse({ default_estimated_output_tokens: 0 }).success).toBe(false);
  });

  it("accepts a blank or absent estimated output tokens value", () => {
    expect(parse({ default_estimated_output_tokens: "" }).success).toBe(true);
    expect(parse({ default_estimated_output_tokens: null }).success).toBe(true);
  });

  it("rejects a per-model estimate that is not a JSON object of positive integers", () => {
    expect(parse({ default_estimated_output_tokens_per_model: "not json" }).success).toBe(false);
    expect(parse({ default_estimated_output_tokens_per_model: '{"gpt-4": 0}' }).success).toBe(false);
  });

  it("accepts a per-model estimate that is a JSON object of positive integers", () => {
    expect(parse({ default_estimated_output_tokens_per_model: '{"gpt-4": 4096}' }).success).toBe(true);
  });
});

describe("duration submission", () => {
  const submit = (duration: string | null) =>
    toSubmittedValues({ duration }, { canViewPolicies: false, canViewPrompts: false });

  it.each(["", "  "])("omits a blank duration value %j", (duration) => {
    expect(submit(duration)).not.toHaveProperty("duration");
  });

  it("preserves a typed duration and null", () => {
    expect(submit("30d")).toHaveProperty("duration", "30d");
    expect(submit(null)).toHaveProperty("duration", null);
  });
});
