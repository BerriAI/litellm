import * as vscode from "vscode";
import { bindingBudget, fetchAccount, statusBarText, tooltipLines, type AccountSnapshot, type LastRequest } from "./account";
import { createCopilotApi, seatReady } from "./copilot";
import { Commands, ContextKeys, type Logger } from "./ids";
import type { EffectiveSettings } from "./policy";
import type { AccountContext, RequestSummary } from "./provider";
import type { SessionManager } from "./session";
import type { SettingsState } from "./settings";

export const REFRESH_DEBOUNCE_MS = 1500;

export interface StatusDeps {
  readonly fetch: typeof fetch;
  readonly settings: SettingsState;
  readonly sessions: SessionManager;
  readonly log: Logger;
  readonly onSignedInChanged: () => void;
}

const setContext = (key: string, value: boolean): Thenable<unknown> => vscode.commands.executeCommand("setContext", key, value);

export const policyOrganization = (settings: EffectiveSettings): string | undefined =>
  settings.gatewaySource === "policy" ? (settings.organization ?? "your organization") : undefined;

export class StatusController implements vscode.Disposable {
  private readonly item = vscode.window.createStatusBarItem("litellm.status", vscode.StatusBarAlignment.Right, 100);
  private account: AccountSnapshot | undefined;
  private accountRoot: string | undefined;
  private lastRequest: LastRequest | undefined;
  private signedIn: boolean | undefined;
  private pendingRefresh: ReturnType<typeof setTimeout> | undefined;

  constructor(private readonly deps: StatusDeps) {
    this.item.name = "LiteLLM";
    this.renderSignedOut();
    this.item.show();
  }

  get snapshot(): AccountSnapshot | undefined {
    return this.account;
  }

  accountContext(): AccountContext {
    const binding = this.account === undefined ? undefined : bindingBudget(this.account.budgets);
    return { teamName: this.account?.teamName, budgetResetsAt: binding?.resetsAt };
  }

  recordRequest(summary: RequestSummary): void {
    if (summary.answered) {
      this.lastRequest = { model: summary.model, answeredBy: summary.answeredBy, cost: summary.cost };
    }
    this.scheduleRefresh();
  }

  scheduleRefresh(): void {
    clearTimeout(this.pendingRefresh);
    this.pendingRefresh = setTimeout(() => void this.refresh(), REFRESH_DEBOUNCE_MS);
  }

  async refresh(): Promise<void> {
    const settings = this.deps.settings.current();
    const root = settings.gatewayRoot;
    const session = root === undefined ? undefined : await this.deps.sessions.session(root);
    await this.updateSignedIn(session !== undefined);
    if (root === undefined || session === undefined) {
      this.account = undefined;
      this.renderSignedOut();
      await setContext(ContextKeys.copilotSeatReady, false);
      return;
    }
    const [account, connections] = await Promise.all([
      fetchAccount(this.deps.fetch, this.deps.sessions, root, session),
      createCopilotApi(this.deps.fetch, this.deps.sessions, root).listConnections(),
    ]);
    if (account.kind === "ok") {
      this.account = account.value;
    } else {
      this.deps.log.warn(`Could not read your LiteLLM budget from ${root}: ${JSON.stringify(account.failure)}`);
      this.account = this.accountRoot === root ? this.account : undefined;
    }
    this.accountRoot = root;
    await setContext(ContextKeys.copilotSeatReady, connections.kind === "ok" ? seatReady(connections.value) : connections.status === 404);
    this.renderSignedIn(settings, root);
  }

  dispose(): void {
    clearTimeout(this.pendingRefresh);
    this.item.dispose();
  }

  private async updateSignedIn(signedIn: boolean): Promise<void> {
    const changed = this.signedIn !== undefined && this.signedIn !== signedIn;
    this.signedIn = signedIn;
    await setContext(ContextKeys.signedIn, signedIn);
    if (changed) {
      this.deps.onSignedInChanged();
    }
  }

  private renderSignedOut(): void {
    this.item.text = "LiteLLM: Sign in";
    this.item.tooltip = "Sign in to your company's LiteLLM AI Gateway";
    this.item.command = Commands.signIn;
  }

  private renderSignedIn(settings: EffectiveSettings, root: string): void {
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
