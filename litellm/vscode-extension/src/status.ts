import * as vscode from "vscode";
import { budgetResetsOf, fetchAccount, statusBarText, tooltipLines, type AccountSnapshot, type LastRequest } from "./account";
import type { NamedBudget } from "./failures";
import type { ApiResult } from "./api";
import { createCopilotApi, seatAnswer, seatReady, type CopilotConnection, type SeatResult } from "./copilot";
import { Commands, ContextKeys, type Logger } from "./ids";
import { signInModeRefusal, type EffectiveSettings } from "./policy";
import type { AccountContext, RequestSummary } from "./provider";
import type { SessionAccess, StoredSession } from "./session";

export const BUDGET_REFRESH_INTERVAL_MS = 60_000;

export interface Cancel {
  cancel(): void;
}

export type Freshness = "reuse" | "now";

export interface RefreshOptions {
  readonly budget: Freshness;
  readonly seat: Freshness;
}

export const ON_CHANGE: RefreshOptions = { budget: "reuse", seat: "reuse" };

interface BudgetRead {
  readonly identity: string;
  readonly at: number;
  readonly result: Promise<ApiResult<AccountSnapshot>>;
}

interface SeatRead {
  readonly identity: string;
  readonly result: Promise<ApiResult<readonly CopilotConnection[]>>;
}

export interface StatusSessions extends SessionAccess {
  session(root: string): Promise<StoredSession | undefined>;
  noCopilotSeat(root: string): Promise<boolean>;
  rememberNoCopilotSeat(root: string, owner: string): Promise<boolean>;
  forgetNoCopilotSeat(root: string, owner: string): Promise<boolean>;
}

export interface StatusDeps {
  readonly fetch: typeof fetch;
  readonly settings: { current(): EffectiveSettings };
  readonly sessions: StatusSessions;
  readonly log: Logger;
  readonly onSignedIn: () => void;
  readonly now: () => number;
  readonly schedule: (run: () => void, delayMs: number) => Cancel;
}

const sessionIdentity = (root: string, session: StoredSession | undefined): string | undefined => {
  switch (session?.kind) {
    case undefined:
      return undefined;
    case "key":
      return `${root} key ${session.apiKey}`;
    case "sso":
      return `${root} sso ${session.clientId}`;
  }
};

const setContext = (key: string, value: boolean): Thenable<unknown> => vscode.commands.executeCommand("setContext", key, value);

export const policyOrganization = (settings: EffectiveSettings): string | undefined =>
  settings.gatewaySource === "policy" ? (settings.organization ?? "your organization") : undefined;

export class StatusController implements vscode.Disposable {
  private readonly item = vscode.window.createStatusBarItem("litellm.status", vscode.StatusBarAlignment.Right, 100);
  private account: AccountSnapshot | undefined;
  private lastRequest: LastRequest | undefined;
  private signedIn: boolean | undefined;
  private identity: string | undefined;
  private budgetRead: BudgetRead | undefined;
  private seatRead: SeatRead | undefined;
  private pendingBudget: Cancel | undefined;
  private renderedRoot: string | undefined;
  private blockedBy: NamedBudget | undefined;
  private noCopilotSeat = false;
  private generation = 0;

  constructor(private readonly deps: StatusDeps) {
    this.item.name = "LiteLLM";
    this.renderSignedOut();
    this.item.show();
  }

  get snapshot(): AccountSnapshot | undefined {
    return this.account;
  }

  get lastBlockedBy(): NamedBudget | undefined {
    return this.blockedBy;
  }

  accountContext(): AccountContext {
    return { teamName: this.account?.teamName, budgetResets: budgetResetsOf(this.account), noCopilotSeat: this.noCopilotSeat };
  }

  async recordSeatResult(root: string, owner: string | undefined, result: SeatResult): Promise<void> {
    if (owner === undefined) {
      return;
    }
    switch (seatAnswer(result)) {
      case "no_seat":
        if (await this.deps.sessions.rememberNoCopilotSeat(root, owner)) {
          this.noCopilotSeat = true;
        }
        return;
      case "has_seat":
        if (await this.deps.sessions.forgetNoCopilotSeat(root, owner)) {
          this.noCopilotSeat = false;
        }
        return;
      case undefined:
        return;
    }
  }

  async seatConnections(): Promise<readonly CopilotConnection[] | undefined> {
    const read = this.seatRead === undefined ? undefined : await this.seatRead.result;
    return read?.kind === "ok" ? read.value : undefined;
  }

  recordRequest(summary: RequestSummary): void {
    if (summary.blockedBy !== undefined) {
      this.blockedBy = summary.blockedBy;
    }
    if (summary.answered) {
      this.blockedBy = undefined;
      this.lastRequest = { model: summary.model, answeredBy: summary.answeredBy, cost: summary.cost };
      if (this.renderedRoot !== undefined) {
        this.renderSignedIn(this.deps.settings.current(), this.renderedRoot);
      }
    }
    this.scheduleBudgetRefresh();
  }

  async refresh(options: RefreshOptions = ON_CHANGE): Promise<void> {
    this.generation += 1;
    const generation = this.generation;
    const current = (): boolean => generation === this.generation;
    const settings = this.deps.settings.current();
    if (settings.blocked !== undefined) {
      await this.updateSignedIn(false);
      await setContext(ContextKeys.copilotSeatReady, false);
      this.renderBlocked(settings.blocked);
      return;
    }
    const root = settings.gatewayRoot;
    const stored = root === undefined ? undefined : await this.deps.sessions.session(root);
    if (!current()) {
      return;
    }
    const session = stored !== undefined && signInModeRefusal(settings, stored.kind) === undefined ? stored : undefined;
    const identity = root === undefined ? undefined : sessionIdentity(root, session);
    this.trackSession(identity);
    await this.updateSignedIn(session !== undefined);
    if (!current()) {
      return;
    }
    if (root === undefined || session === undefined || identity === undefined) {
      this.account = undefined;
      this.budgetRead = undefined;
      this.seatRead = undefined;
      this.noCopilotSeat = false;
      this.renderSignedOut();
      await setContext(ContextKeys.copilotSeatReady, false);
      return;
    }
    const [account, connections, noCopilotSeat] = await Promise.all([
      this.budgetFor(identity, root, session, options.budget).result,
      this.seatFor(identity, root, options.seat).result,
      this.deps.sessions.noCopilotSeat(root),
    ]);
    if (!current()) {
      return;
    }
    this.noCopilotSeat = noCopilotSeat;
    if (account.kind === "ok") {
      this.account = account.value;
    } else {
      this.deps.log.warn(`Could not read your LiteLLM budget from ${root}: ${JSON.stringify(account.failure)}`);
    }
    await setContext(ContextKeys.copilotSeatReady, connections.kind === "ok" ? seatReady(connections.value) : connections.status === 404);
    if (current()) {
      this.renderSignedIn(settings, root);
    }
  }

  dispose(): void {
    this.pendingBudget?.cancel();
    this.item.dispose();
  }

  private scheduleBudgetRefresh(): void {
    if (this.pendingBudget !== undefined) {
      return;
    }
    const lastRead = this.budgetRead?.at ?? Number.NEGATIVE_INFINITY;
    const delay = Math.max(0, lastRead + BUDGET_REFRESH_INTERVAL_MS - this.deps.now());
    this.pendingBudget = this.deps.schedule(() => {
      this.pendingBudget = undefined;
      void this.refresh({ budget: "now", seat: "reuse" });
    }, delay);
  }

  private budgetFor(identity: string, root: string, session: StoredSession, freshness: Freshness): BudgetRead {
    if (freshness === "reuse" && this.budgetRead?.identity === identity) {
      return this.budgetRead;
    }
    this.budgetRead = { identity, at: this.deps.now(), result: fetchAccount(this.deps.fetch, this.deps.sessions, root, session) };
    return this.budgetRead;
  }

  private seatFor(identity: string, root: string, freshness: Freshness): SeatRead {
    if (freshness === "reuse" && this.seatRead?.identity === identity) {
      return this.seatRead;
    }
    this.seatRead = { identity, result: createCopilotApi(this.deps.fetch, this.deps.sessions, root).listConnections() };
    return this.seatRead;
  }

  private trackSession(identity: string | undefined): void {
    if (identity !== this.identity) {
      this.lastRequest = undefined;
      this.account = undefined;
      this.blockedBy = undefined;
    }
    this.identity = identity;
  }

  private async updateSignedIn(signedIn: boolean): Promise<void> {
    const signedInNow = this.signedIn === false && signedIn;
    this.signedIn = signedIn;
    await setContext(ContextKeys.signedIn, signedIn);
    if (signedInNow) {
      this.deps.onSignedIn();
    }
  }

  private renderBlocked(message: string): void {
    this.renderedRoot = undefined;
    this.item.text = "LiteLLM: Policy error";
    this.item.tooltip = message;
    this.item.command = Commands.showLog;
  }

  private renderSignedOut(): void {
    this.renderedRoot = undefined;
    this.item.text = "LiteLLM: Sign in";
    this.item.tooltip = "Sign in to your company's LiteLLM AI Gateway";
    this.item.command = Commands.signIn;
  }

  private renderSignedIn(settings: EffectiveSettings, root: string): void {
    this.renderedRoot = root;
    this.item.text = statusBarText(this.account);
    this.item.tooltip = tooltipLines({
      gateway: root,
      organization: policyOrganization(settings),
      account: this.account,
      lastRequest: this.lastRequest,
    }).join("\n");
    this.item.command = Commands.showMenu;
  }
}
