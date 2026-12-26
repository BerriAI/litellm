import { gatewayCall, mapApi, type ApiResult } from "./api";
import { formatResetDate, namedBudgetLabel, type BudgetResets, type NamedBudget } from "./failures";
import { isRecord, optionalNumber, optionalString } from "./http";
import { formatUsd } from "./models";
import type { SessionAccess, StoredSession } from "./session";

export type BudgetScope = "user" | "team" | "key";

export interface Spend {
  readonly spend: number;
  readonly maxBudget: number | undefined;
  readonly resetsAt: string | undefined;
}

export interface BudgetLine extends Spend {
  readonly scope: BudgetScope;
  readonly name: string;
}

export interface TeamInfo extends Spend {
  readonly teamId: string;
  readonly alias: string | undefined;
}

export interface UserInfo extends Spend {
  readonly email: string | undefined;
  readonly alias: string | undefined;
  readonly teams: readonly TeamInfo[];
}

export interface KeyInfo extends Spend {
  readonly userId: string | undefined;
  readonly teamId: string | undefined;
  readonly keyAlias: string | undefined;
}

export interface AccountSnapshot {
  readonly userLabel: string | undefined;
  readonly teamName: string | undefined;
  readonly budgets: readonly BudgetLine[];
  readonly statusScopes: readonly BudgetScope[];
}

export interface LastRequest {
  readonly model: string;
  readonly answeredBy: string | undefined;
  readonly cost: number | undefined;
}

export interface StatusView {
  readonly gateway: string;
  readonly organization: string | undefined;
  readonly account: AccountSnapshot | undefined;
  readonly lastRequest: LastRequest | undefined;
}

const spendOf = (row: Record<string, unknown>): Spend => ({
  spend: optionalNumber(row.spend) ?? 0,
  maxBudget: optionalNumber(row.effective_max_budget) ?? optionalNumber(row.max_budget),
  resetsAt: optionalString(row.budget_reset_at),
});

const parseTeam = (row: unknown): TeamInfo | undefined =>
  isRecord(row) && typeof row.team_id === "string"
    ? { ...spendOf(row), teamId: row.team_id, alias: optionalString(row.team_alias) }
    : undefined;

export const parseUserInfo = (body: unknown): UserInfo | undefined => {
  if (!isRecord(body)) {
    return undefined;
  }
  const row = isRecord(body.user_info) ? body.user_info : {};
  const teams = Array.isArray(body.teams) ? body.teams.map(parseTeam).filter((team): team is TeamInfo => team !== undefined) : [];
  return { ...spendOf(row), email: optionalString(row.user_email), alias: optionalString(row.user_alias), teams };
};

export const parseKeyInfo = (body: unknown): KeyInfo | undefined => {
  if (!isRecord(body) || !isRecord(body.info)) {
    return undefined;
  }
  const info = body.info;
  return {
    ...spendOf(info),
    userId: optionalString(info.user_id),
    teamId: optionalString(info.team_id),
    keyAlias: optionalString(info.key_alias),
  };
};

const userLabelFor = (session: StoredSession, user: UserInfo | undefined, key: KeyInfo | undefined): string | undefined =>
  session.kind === "sso"
    ? (session.userEmail ?? session.userAlias ?? user?.email ?? session.userId)
    : (user?.email ?? user?.alias ?? key?.userId ?? key?.keyAlias);

const budget = (scope: BudgetScope, name: string, source: Spend): BudgetLine => ({
  scope,
  name,
  spend: source.spend,
  maxBudget: source.maxBudget,
  resetsAt: source.resetsAt,
});

export const buildSnapshot = (session: StoredSession, user: UserInfo | undefined, key: KeyInfo | undefined): AccountSnapshot => {
  const teamId = session.kind === "sso" ? session.teamId : key?.teamId;
  const team = teamId === undefined ? undefined : user?.teams.find((candidate) => candidate.teamId === teamId);
  const teamName = team?.alias ?? teamId;
  const lines: readonly (BudgetLine | undefined)[] = [
    user === undefined ? undefined : budget("user", "Your personal budget", user),
    team === undefined ? undefined : budget("team", `${teamName ?? team.teamId} team budget`, team),
    key === undefined ? undefined : budget("key", key.keyAlias === undefined ? "Key budget" : `Key ${key.keyAlias} budget`, key),
  ];
  return {
    userLabel: userLabelFor(session, user, key),
    teamName,
    budgets: lines.filter((line): line is BudgetLine => line !== undefined),
    statusScopes: teamId === undefined ? ["user", "key"] : ["team", "key"],
  };
};

const remaining = (line: BudgetLine): number => (line.maxBudget ?? Number.POSITIVE_INFINITY) - line.spend;

export const bindingBudget = (budgets: readonly BudgetLine[]): BudgetLine | undefined =>
  budgets
    .filter((line) => line.maxBudget !== undefined)
    .reduce<BudgetLine | undefined>((tightest, line) => (tightest === undefined || remaining(line) < remaining(tightest) ? line : tightest), undefined);

export const formatBudgetLimit = (amount: number): string => (Number.isInteger(amount) ? `$${amount}` : formatUsd(amount));

export const statusBudget = (account: AccountSnapshot): BudgetLine | undefined =>
  bindingBudget(account.budgets.filter((line) => account.statusScopes.includes(line.scope)));

export const budgetResetsOf = (account: AccountSnapshot | undefined): BudgetResets =>
  Object.fromEntries((account?.budgets ?? []).flatMap((line) => (line.resetsAt === undefined ? [] : [[line.scope, line.resetsAt] as const])));

export const budgetDetails = (account: AccountSnapshot | undefined, blockedBy: NamedBudget | undefined): readonly string[] => {
  const blockedLine = (blocked: NamedBudget): string =>
    `Your last request was stopped by ${namedBudgetLabel(blocked, account?.teamName)}`;
  if (account === undefined) {
    return [
      ...(blockedBy === undefined ? [] : [blockedLine(blockedBy)]),
      "Your budget could not be read from the gateway. Check the LiteLLM log for details",
    ];
  }
  const listed = account.budgets.map((line) => (line.scope === blockedBy ? `${budgetLine(line)} (stopped your last request)` : budgetLine(line)));
  const unlisted = blockedBy !== undefined && !account.budgets.some((line) => line.scope === blockedBy) ? [blockedLine(blockedBy)] : [];
  return listed.length === 0 && unlisted.length === 0 ? ["No budget applies to you on this gateway"] : [...unlisted, ...listed];
};

export const statusBarText = (account: AccountSnapshot | undefined): string => {
  const binding = account === undefined ? undefined : statusBudget(account);
  return binding?.maxBudget === undefined ? "LiteLLM" : `LiteLLM ${formatUsd(binding.spend)} / ${formatBudgetLimit(binding.maxBudget)}`;
};

const resetSuffix = (resetsAt: string | undefined): string => {
  const date = resetsAt === undefined ? undefined : formatResetDate(resetsAt);
  return date === undefined ? "" : `, resets on ${date}`;
};

export const budgetLine = (line: BudgetLine): string =>
  line.maxBudget === undefined
    ? `${line.name}: ${formatUsd(line.spend)} spent, no limit`
    : `${line.name}: ${formatUsd(line.spend)} of ${formatBudgetLimit(line.maxBudget)}${resetSuffix(line.resetsAt)}`;

export const BUDGET_UNREADABLE = "Your budget could not be read from the gateway";

const budgetSummary = (account: AccountSnapshot | undefined, binding: BudgetLine | undefined): string => {
  if (account === undefined) {
    return BUDGET_UNREADABLE;
  }
  return binding === undefined ? "No budget limit applies" : `Budget: ${budgetLine(binding)}`;
};

export const tooltipLines = (view: StatusView): readonly string[] => {
  const binding = view.account === undefined ? undefined : statusBudget(view.account);
  return [
    view.account?.userLabel === undefined ? "Signed in to LiteLLM" : `Signed in as ${view.account.userLabel}`,
    ...(view.account?.teamName === undefined ? [] : [`Team: ${view.account.teamName}`]),
    budgetSummary(view.account, binding),
    view.organization === undefined ? `Gateway: ${view.gateway}` : `Gateway: ${view.gateway} (set by ${view.organization})`,
    ...(view.lastRequest === undefined ? [] : [lastRequestLine(view.lastRequest)]),
  ];
};

const lastRequestLine = (request: LastRequest): string => {
  const model = request.answeredBy === undefined ? request.model : `${request.answeredBy} instead of ${request.model}`;
  return `Last request: ${model}, ${request.cost === undefined ? "cost unknown" : formatUsd(request.cost)}`;
};

type FailedRead = Extract<ApiResult<unknown>, { kind: "failed" }>;

const UNKNOWN_USER: FailedRead = {
  kind: "failed",
  failure: { kind: "other", message: "the sign-in does not say which LiteLLM user it belongs to, so the budget was not read" },
  status: undefined,
};

export const fetchAccount = async (
  fetchImpl: typeof fetch,
  sessions: SessionAccess,
  root: string,
  session: StoredSession,
): Promise<ApiResult<AccountSnapshot>> => {
  const get = (path: string): Promise<ApiResult<unknown>> =>
    gatewayCall(fetchImpl, sessions, root, (apiKey) => ({ method: "GET", url: `${root}${path}`, bearer: apiKey }));
  const key = session.kind === "key" ? mapApi(await get("/key/info"), parseKeyInfo, "/key/info") : undefined;
  const userId = session.kind === "sso" ? session.userId : key?.kind === "ok" ? key.value.userId : undefined;
  const user =
    userId === undefined ? undefined : mapApi(await get(`/user/info?user_id=${encodeURIComponent(userId)}`), parseUserInfo, "/user/info");
  const keyInfo = key?.kind === "ok" ? key.value : undefined;
  const userInfo = user?.kind === "ok" ? user.value : undefined;
  if (keyInfo === undefined && userInfo === undefined) {
    return [user, key].find((result): result is FailedRead => result?.kind === "failed") ?? UNKNOWN_USER;
  }
  return { kind: "ok", value: buildSnapshot(session, userInfo, keyInfo) };
};
