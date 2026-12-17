import { describe, expect, it } from "vitest";
import { buildCreateUserPayload } from "./mapper";
import { USER_ALIAS_PATTERN, type CreateUserFormValues } from "./schema";

const baseValues: CreateUserFormValues = {
  supply_user_id: false,
  user_id: "",
  user_email: "jane@example.com",
  user_alias: undefined,
  user_role: "internal_user_viewer",
  team_id: undefined,
  organization_ids: undefined,
  metadata: undefined,
  send_invite_email: true,
};

describe("buildCreateUserPayload user_alias handling", () => {
  it("omits user_alias when empty or whitespace", () => {
    const omitted = buildCreateUserPayload({ ...baseValues, user_alias: "   " }, false);
    expect("user_alias" in omitted).toBe(false);
  });

  it("includes trimmed user_alias when provided", () => {
    const payload = buildCreateUserPayload({ ...baseValues, user_alias: "  mubashir.osmani  " }, false);
    expect(payload).toMatchObject({ user_alias: "mubashir.osmani" });
  });
});

describe("USER_ALIAS_PATTERN", () => {
  it("allows letters, numbers, and dots only", () => {
    expect(USER_ALIAS_PATTERN.test("mubashir.osmani")).toBe(true);
    expect(USER_ALIAS_PATTERN.test("mubashir1osmani")).toBe(true);
    expect(USER_ALIAS_PATTERN.test("alice@example.com")).toBe(false);
    expect(USER_ALIAS_PATTERN.test("mubashir osmani")).toBe(false);
    expect(USER_ALIAS_PATTERN.test("mubashir_osmani")).toBe(false);
  });
});
