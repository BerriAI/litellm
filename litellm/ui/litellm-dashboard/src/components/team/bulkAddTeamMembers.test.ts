import { describe, expect, it } from "vitest";
import {
  buildBulkAddMembersRequest,
  chunkEmails,
  describeAddedMembers,
  isValidMemberBudget,
  parseMemberList,
} from "./bulkAddTeamMembers";

describe("parseMemberList", () => {
  it("reads emails separated by new lines, commas, semicolons and tabs", () => {
    const parsed = parseMemberList("a@uni.edu\nb@uni.edu, c@uni.edu;d@uni.edu\te@uni.edu\r\n\r\n", []);

    expect(parsed).toEqual({
      emails: ["a@uni.edu", "b@uni.edu", "c@uni.edu", "d@uni.edu", "e@uni.edu"],
      skipped: [],
    });
  });

  it("reads only the email column of a CSV that has a header row", () => {
    const parsed = parseMemberList('name,"Email",student_id\nAda,"ada@uni.edu",1\nBob,bob@uni.edu,2\n', []);

    expect(parsed).toEqual({ emails: ["ada@uni.edu", "bob@uni.edu"], skipped: [] });
  });

  it("keeps the email column aligned when a quoted name holds a comma", () => {
    const parsed = parseMemberList('name,email\n"Smith, Ada",ada@uni.edu\n"O""Neil, Bob",bob@uni.edu\n', []);

    expect(parsed).toEqual({ emails: ["ada@uni.edu", "bob@uni.edu"], skipped: [] });
  });

  it("reads the email column of a semicolon separated CSV", () => {
    const parsed = parseMemberList('name;email\n"Smith; Ada";ada@uni.edu\nBob;bob@uni.edu\n', []);

    expect(parsed).toEqual({ emails: ["ada@uni.edu", "bob@uni.edu"], skipped: [] });
  });

  it("skips invalid entries, repeats and current members, ignoring letter case", () => {
    const parsed = parseMemberList("new@uni.edu\nnot-an-email\nNEW@uni.edu\nMember@uni.edu\ntwo@@uni.edu", [
      "member@uni.edu",
    ]);

    expect(parsed).toEqual({
      emails: ["new@uni.edu"],
      skipped: [
        { value: "not-an-email", reason: "invalid" },
        { value: "NEW@uni.edu", reason: "duplicate" },
        { value: "Member@uni.edu", reason: "existing" },
        { value: "two@@uni.edu", reason: "invalid" },
      ],
    });
  });
});

describe("isValidMemberBudget", () => {
  it.each([
    ["", true],
    ["  ", true],
    ["0", true],
    ["12.5", true],
    ["-1", false],
    ["ten", false],
  ])("treats %j as valid=%s", (budget, expected) => {
    expect(isValidMemberBudget(budget)).toBe(expected);
  });
});

describe("buildBulkAddMembersRequest", () => {
  it("gives every email the chosen role and leaves the budget out when it is empty", () => {
    expect(buildBulkAddMembersRequest("team-1", ["a@uni.edu", "b@uni.edu"], "admin", " ")).toEqual({
      team_id: "team-1",
      member: [
        { user_email: "a@uni.edu", role: "admin" },
        { user_email: "b@uni.edu", role: "admin" },
      ],
    });
  });

  it("sends the budget as a number", () => {
    const request = buildBulkAddMembersRequest("team-1", ["a@uni.edu"], "user", "12.5");

    expect(request.max_budget_in_team).toBe(12.5);
  });
});

describe("describeAddedMembers", () => {
  it("marks an email the proxy did not return as already a member", () => {
    const outcomes = describeAddedMembers(["a@uni.edu", "B@uni.edu"], [{ user_id: "u1", user_email: "b@uni.edu" }]);

    expect(outcomes).toEqual([
      { email: "a@uni.edu", status: "existing" },
      { email: "B@uni.edu", status: "added" },
    ]);
  });
});

describe("chunkEmails", () => {
  it("splits a list into parts of at most the given size, in order", () => {
    expect(chunkEmails(["a", "b", "c", "d", "e"], 2)).toEqual([["a", "b"], ["c", "d"], ["e"]]);
    expect(chunkEmails([], 2)).toEqual([]);
  });
});
