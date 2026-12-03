import Papa from "papaparse";

import type { TeamAddMemberResponse, TeamMemberAddRequest } from "@/app/(dashboard)/hooks/teams/useBulkAddTeamMembers";

export const BULK_ADD_MEMBERS_LIMIT = 500;
export const BULK_ADD_MEMBERS_CHUNK_SIZE = 50;

export type MemberRole = "user" | "admin";
export type SkipReason = "invalid" | "duplicate" | "existing";
export type SkippedEntry = Readonly<{ value: string; reason: SkipReason }>;
export type ParsedMemberList = Readonly<{ emails: readonly string[]; skipped: readonly SkippedEntry[] }>;
export type AddedOutcome = Readonly<
  { email: string; status: "added" | "existing" } | { email: string; status: "failed"; error: string }
>;

const EMAIL_PATTERN = /^[^\s@<>"]+@[^\s@<>"]+\.[^\s@<>"]+$/;
const EMAIL_HEADERS: readonly string[] = ["email", "user_email", "e-mail", "email address"];

const rowsOf = (text: string): string[][] =>
  Papa.parse<string[]>(text, { skipEmptyLines: "greedy" }).data.map((cells) => cells.map((cell) => cell.trim()));

const candidateValues = (text: string): string[] => {
  const rows = rowsOf(text);
  const emailColumn = rows.length > 0 ? rows[0].findIndex((cell) => EMAIL_HEADERS.includes(cell.toLowerCase())) : -1;
  const values =
    emailColumn >= 0
      ? rows.slice(1).map((cells) => cells[emailColumn] ?? "")
      : rows.flat().flatMap((cell) => cell.split(/[,;\t]/).map((value) => value.trim()));
  return values.filter((value) => value !== "");
};

const skipReason = (value: string, seen: ReadonlySet<string>, existing: ReadonlySet<string>): SkipReason | null => {
  if (!EMAIL_PATTERN.test(value)) return "invalid";
  if (seen.has(value.toLowerCase())) return "duplicate";
  return existing.has(value.toLowerCase()) ? "existing" : null;
};

export const parseMemberList = (text: string, existingEmails: readonly string[]): ParsedMemberList => {
  const existing = new Set(existingEmails.map((email) => email.toLowerCase()));
  return candidateValues(text).reduce<ParsedMemberList>(
    (parsed, value) => {
      const seen = new Set(parsed.emails.map((email) => email.toLowerCase()));
      const reason = skipReason(value, seen, existing);
      return reason === null
        ? { ...parsed, emails: [...parsed.emails, value] }
        : { ...parsed, skipped: [...parsed.skipped, { value, reason }] };
    },
    { emails: [], skipped: [] },
  );
};

export const isValidMemberBudget = (budget: string): boolean =>
  budget.trim() === "" || (Number.isFinite(Number(budget)) && Number(budget) >= 0);

export const buildBulkAddMembersRequest = (
  teamId: string,
  emails: readonly string[],
  role: MemberRole,
  budget: string,
): TeamMemberAddRequest => ({
  team_id: teamId,
  member: emails.map((email) => ({ user_email: email, role })),
  ...(budget.trim() === "" ? {} : { max_budget_in_team: Number(budget) }),
});

export const describeAddedMembers = (
  emails: readonly string[],
  updatedUsers: TeamAddMemberResponse["updated_users"],
): AddedOutcome[] => {
  const added = new Set(updatedUsers.map((user) => user.user_email?.toLowerCase()));
  return emails.map((email) => ({ email, status: added.has(email.toLowerCase()) ? "added" : "existing" }));
};

export const chunkEmails = (emails: readonly string[], size: number): string[][] =>
  Array.from({ length: Math.ceil(emails.length / size) }, (_, index) => emails.slice(index * size, (index + 1) * size));
