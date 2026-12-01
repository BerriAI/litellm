import type { components } from "@/lib/http/schema";

export const TEAM_KEY_BULK_LIMIT = 500;

export type TeamKeyBulkEditAction = "budget" | "rateLimits" | "expiry";
export type TeamKeyBulkAction = TeamKeyBulkEditAction | "block" | "unblock" | "delete";
export type TeamKeyTarget = Readonly<{ token: string; key_alias?: string | null }>;
export type TeamKeyBulkInputs = Readonly<{ budget: string; tpm: string; rpm: string; duration: string }>;
export type TeamKeyUpdateFields =
  | { max_budget: number }
  | { tpm_limit?: number; rpm_limit?: number }
  | { duration: string };
export type TeamKeyOutcome = Readonly<{ key: string; error: string | null }>;

type BulkUpdateKeyResponse = components["schemas"]["BulkUpdateKeyResponse"];

const DURATION_PATTERN = /^[1-9]\d*(s|m|h|d|w|mo)$/;

const nonNegativeNumber = (input: string): number | null => {
  const value = Number(input);
  return input.trim() !== "" && Number.isFinite(value) && value >= 0 ? value : null;
};

const rateLimit = (input: string): number | null | undefined => {
  if (input.trim() === "") return undefined;
  const value = nonNegativeNumber(input);
  return value !== null && Number.isSafeInteger(value) ? value : null;
};

export function buildTeamKeyUpdateFields(
  action: TeamKeyBulkEditAction,
  inputs: TeamKeyBulkInputs,
): TeamKeyUpdateFields | null {
  switch (action) {
    case "budget": {
      const budget = nonNegativeNumber(inputs.budget);
      return budget === null ? null : { max_budget: budget };
    }
    case "rateLimits": {
      const tpm = rateLimit(inputs.tpm);
      const rpm = rateLimit(inputs.rpm);
      if (tpm === null || rpm === null) return null;
      if (tpm === undefined && rpm === undefined) return null;
      return { ...(tpm !== undefined && { tpm_limit: tpm }), ...(rpm !== undefined && { rpm_limit: rpm }) };
    }
    case "expiry": {
      const duration = inputs.duration.trim();
      return DURATION_PATTERN.test(duration) ? { duration } : null;
    }
  }
}

export function bulkUpdateOutcomes(
  targets: readonly TeamKeyTarget[],
  response: BulkUpdateKeyResponse,
  missingResult: string,
): TeamKeyOutcome[] {
  const failures = new Map(response.failed_updates.map((failure) => [failure.key, failure.failed_reason]));
  const succeeded = new Set(response.successful_updates.map((update) => update.key));
  return targets.map(({ token }) => {
    const failure = failures.get(token);
    if (failure !== undefined) return { key: token, error: failure };
    return { key: token, error: succeeded.has(token) ? null : missingResult };
  });
}

export async function applyToEachKey(
  targets: readonly TeamKeyTarget[],
  apply: (token: string) => Promise<unknown>,
  describeError: (error: unknown) => string,
): Promise<TeamKeyOutcome[]> {
  const outcomes: TeamKeyOutcome[] = [];
  for (const { token } of targets) {
    try {
      await apply(token);
      outcomes.push({ key: token, error: null });
    } catch (error) {
      outcomes.push({ key: token, error: describeError(error) });
    }
  }
  return outcomes;
}
