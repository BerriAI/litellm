import { describe, expect, it } from "vitest";
import { bulkGenerateKeysSchema } from "./bulk-generate-keys-form/schema";
import {
  buildBulkGenerateKeysRequest,
  buildCreatedKeysCsv,
  EMPTY_BULK_GENERATE_KEYS_FORM,
  keysNotEmailed,
  memberIdsWithoutEmail,
} from "./bulkGenerateTeamKeys";

describe("buildBulkGenerateKeysRequest", () => {
  it("targets every member without a key and sends no key settings for an untouched form", () => {
    const expected = {
      team_id: "team-1",
      all_members_without_key: true,
      send_invite_email: false,
      key_fields: {},
    };

    expect(buildBulkGenerateKeysRequest("team-1", EMPTY_BULK_GENERATE_KEYS_FORM)).toEqual(expected);
  });

  it("sends each filled field under the API's name, with numbers as numbers and text trimmed", () => {
    const filled = {
      keyAliasTemplate: " {user_id}-key ",
      duration: " 30d ",
      maxBudget: "12.5",
      tpmLimit: "1000",
      rpmLimit: "0",
      sendInviteEmail: true,
    };
    const expected = {
      team_id: "team-1",
      all_members_without_key: true,
      send_invite_email: true,
      key_alias_template: "{user_id}-key",
      key_fields: { duration: "30d", max_budget: 12.5, tpm_limit: 1000, rpm_limit: 0 },
    };

    expect(buildBulkGenerateKeysRequest("team-1", filled)).toEqual(expected);
  });
});

const schemaErrors = (values: typeof EMPTY_BULK_GENERATE_KEYS_FORM) => {
  const result = bulkGenerateKeysSchema.safeParse(values);
  return result.success ? [] : result.error.issues.map((issue) => issue.message);
};

describe("bulkGenerateKeysSchema", () => {
  it("accepts an untouched form", () => {
    expect(schemaErrors(EMPTY_BULK_GENERATE_KEYS_FORM)).toEqual([]);
  });

  it("rejects an alias pattern that would give every member the same alias", () => {
    expect(schemaErrors({ ...EMPTY_BULK_GENERATE_KEYS_FORM, keyAliasTemplate: "team-key" })).toEqual([
      "aliasNeedsUserId",
    ]);
  });

  it("rejects negative, fractional and non-numeric limits", () => {
    const invalid = { ...EMPTY_BULK_GENERATE_KEYS_FORM, maxBudget: "-1", tpmLimit: "1.5", rpmLimit: "abc" };

    expect(schemaErrors(invalid)).toEqual(["invalidBudget", "invalidTpm", "invalidRpm"]);
  });

  it("accepts a fractional budget and zero limits", () => {
    const valid = { ...EMPTY_BULK_GENERATE_KEYS_FORM, maxBudget: "0.5", tpmLimit: "0", rpmLimit: "0" };

    expect(schemaErrors(valid)).toEqual([]);
  });
});

describe("buildCreatedKeysCsv", () => {
  it("writes one row per created key with the key and why its email was not sent", () => {
    const csv = buildCreatedKeysCsv([
      { user_id: "alice", key: "sk-alice", key_alias: "alice-key", expires: null, email_status: "sent" },
      {
        user_id: "bob",
        key: "sk-bob",
        email_status: "not_sent",
        email_not_sent_reason: "Email is not configured on this proxy",
      },
    ]);

    expect(csv.split("\r\n")).toEqual([
      "user_id,key_alias,key,expires,email_status,email_not_sent_reason",
      "alice,alice-key,sk-alice,,sent,",
      "bob,,sk-bob,,not_sent,Email is not configured on this proxy",
    ]);
  });

  it("neutralises a user id that a spreadsheet would run as a formula", () => {
    const csv = buildCreatedKeysCsv([{ user_id: "=HYPERLINK(1)", key: "sk-x", email_status: "not_requested" }]);

    expect(csv.split("\r\n")[1]).toMatch(/^"'=HYPERLINK\(1\)",/);
  });
});

describe("memberIdsWithoutEmail", () => {
  it("lists members whose email is missing or blank and leaves out members with no user ID", () => {
    const members = [
      { user_id: "alice", user_email: "alice@example.com" },
      { user_id: "bob", user_email: null },
      { user_id: "carol" },
      { user_id: "dave", user_email: "  " },
      { user_id: null, user_email: null },
    ];

    expect(memberIdsWithoutEmail(members)).toEqual(["bob", "carol", "dave"]);
  });

  it("leaves out the default proxy admin, who never gets a key from this action", () => {
    const members = [
      { user_id: "default_user_id", user_email: null },
      { user_id: "bob", user_email: null },
    ];

    expect(memberIdsWithoutEmail(members)).toEqual(["bob"]);
  });
});

describe("keysNotEmailed", () => {
  it("keeps only the keys whose email was requested and not sent", () => {
    const createdKeys = [
      { user_id: "alice", key: "sk-a", email_status: "sent" as const },
      { user_id: "bob", key: "sk-b", email_status: "not_sent" as const },
      { user_id: "carol", key: "sk-c", email_status: "not_requested" as const },
    ];

    expect(keysNotEmailed(createdKeys).map((created) => created.user_id)).toEqual(["bob"]);
  });
});
