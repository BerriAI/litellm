import * as vscode from "vscode";
import { budgetDetails } from "./account";
import {
  SYSTEM_CLOCK,
  connectCopilotSeats,
  copilotConnections,
  createCopilotApi,
  reconnectCopilotSeat,
  type CopilotApi,
  type ConnectOutcome,
  type OneAtATime,
  type SeatPrompt,
  type SeatResult,
} from "./copilot";
import { describeFailure, type FailureNotice, type GatewayFailure, type Notifier } from "./failures";
import { gatewayRoot } from "./gateway";
import { Commands, WALKTHROUGH_ID } from "./ids";
import type { LiteLLMChatProvider } from "./provider";
import { pickModel, retryGateway, type RecoveryDeps } from "./recovery";
import type { SessionManager } from "./session";
import type { SettingsState } from "./settings";
import { SIGN_IN_TIMEOUT_MS, noSsoNext, plainHttpNext, runSsoSignIn, type SignInResult } from "./sso";
import type { StatusController } from "./status";

export interface CommandDeps {
  readonly fetch: typeof fetch;
  readonly log: vscode.LogOutputChannel;
  readonly settings: SettingsState;
  readonly sessions: SessionManager;
  readonly status: StatusController;
  readonly provider: LiteLLMChatProvider;
  readonly seatFlow: OneAtATime;
}

const openExternal = (url: string): Promise<boolean> => Promise.resolve(vscode.env.openExternal(vscode.Uri.parse(url)));

const externalUri = async (localUri: string): Promise<string> => (await vscode.env.asExternalUri(vscode.Uri.parse(localUri))).toString(true);

const withCancellableProgress = <T>(title: string, run: (progress: vscode.Progress<{ message?: string }>, signal: AbortSignal) => Promise<T>): Thenable<T> =>
  vscode.window.withProgress({ location: vscode.ProgressLocation.Notification, title, cancellable: true }, async (progress, token) => {
    const controller = new AbortController();
    const subscription = token.onCancellationRequested(() => controller.abort());
    try {
      return await run(progress, controller.signal);
    } finally {
      subscription.dispose();
    }
  });

export const showNotice = async (show: typeof vscode.window.showErrorMessage, notice: FailureNotice): Promise<void> => {
  const picked = await show(notice.message, ...(notice.action === undefined ? [] : [notice.action.label]));
  if (picked !== undefined && notice.action !== undefined) {
    await vscode.commands.executeCommand(notice.action.command, ...(notice.action.args ?? []));
  }
};

export const vscodeNotifier: Notifier = {
  error: (notice) => void showNotice(vscode.window.showErrorMessage, notice),
  warning: (notice) => void showNotice(vscode.window.showWarningMessage, notice),
};

const promptGatewayUrl = async (deps: CommandDeps): Promise<string | undefined> => {
  const entered = await vscode.window.showInputBox({
    title: "Sign in to LiteLLM",
    prompt: "The address of your company's LiteLLM AI Gateway",
    placeHolder: "https://litellm.example.com",
    ignoreFocusOut: true,
    validateInput: (value) => (gatewayRoot(value) === undefined ? "Enter an http or https URL" : undefined),
  });
  const root = entered === undefined ? undefined : gatewayRoot(entered);
  if (root !== undefined) {
    await deps.settings.saveGatewayUrl(root);
  }
  return root;
};

const runSso = (deps: CommandDeps, root: string): Thenable<SignInResult> =>
  withCancellableProgress(`Signing in to ${root}`, (progress, signal) => {
    progress.report({ message: "Approve the sign-in in your browser" });
    return runSsoSignIn({ fetch: deps.fetch, openBrowser: openExternal, externalUri, now: Date.now, timeoutMs: SIGN_IN_TIMEOUT_MS }, root, signal);
  });

const offerCopilotSeat = async (deps: CommandDeps): Promise<void> => {
  if (!deps.settings.current().connectCopilotSeat || deps.status.accountContext().noCopilotSeat) {
    return;
  }
  const connections = (await deps.status.seatConnections()) ?? [];
  const unconnected = copilotConnections(connections).filter((connection) => !connection.connected);
  if (unconnected.length === 0) {
    return;
  }
  const picked = await vscode.window.showInformationMessage(
    "Your gateway has models that run on a GitHub Copilot seat. Connect yours to use them",
    "Connect Copilot seat",
  );
  if (picked !== undefined) {
    await vscode.commands.executeCommand(Commands.connectCopilotSeat);
  }
};

const signInWithoutSso = async (deps: CommandDeps, root: string): Promise<boolean> => {
  const next = noSsoNext(deps.settings.current().requiredSignIn === "sso");
  deps.log.info(`${root} has no SSO sign-in (its /.well-known/litellm-cli-auth answered 404)`);
  switch (next.kind) {
    case "ask_for_key":
      return signInWithKey(deps, root, next.prompt);
    case "ask_admin":
      void vscode.window.showErrorMessage(next.message);
      return false;
  }
};

const signInOverPlainHttp = async (deps: CommandDeps, root: string): Promise<boolean> => {
  const next = plainHttpNext(root, deps.settings.current().requiredSignIn === "sso");
  deps.log.warn(next.message);
  switch (next.kind) {
    case "ask_admin":
      void vscode.window.showErrorMessage(next.message);
      return false;
    case "offer_key": {
      const picked = await vscode.window.showErrorMessage(next.message, next.action);
      return picked === next.action ? signInWithKey(deps, root, next.prompt) : false;
    }
  }
};

const signInWithSso = async (deps: CommandDeps, root: string): Promise<boolean> => {
  const result = await runSso(deps, root);
  switch (result.kind) {
    case "cancelled":
      return false;
    case "no_sso":
      return signInWithoutSso(deps, root);
    case "https_required":
      return signInOverPlainHttp(deps, root);
    case "failed": {
      deps.log.error(`SSO sign-in to ${root} failed: ${result.reason}`);
      const picked = await vscode.window.showErrorMessage(`LiteLLM sign-in failed: ${result.reason}`, "Try again");
      if (picked !== undefined) {
        await vscode.commands.executeCommand(Commands.signIn);
      }
      return false;
    }
    case "ok":
      await deps.sessions.save(root, result.value);
      void vscode.window.showInformationMessage(`Signed in to LiteLLM as ${result.value.userEmail ?? result.value.userAlias ?? result.value.userId ?? "you"}`);
      return true;
  }
};

const signInWithKey = async (deps: CommandDeps, root: string, prompt = `Paste your LiteLLM virtual key for ${root}`): Promise<boolean> => {
  const key = await vscode.window.showInputBox({
    title: "Sign in to LiteLLM",
    prompt,
    password: true,
    ignoreFocusOut: true,
    validateInput: (value) => (value.trim() === "" ? "Paste a virtual key" : undefined),
  });
  if (key === undefined || key.trim() === "") {
    return false;
  }
  await deps.sessions.save(root, { kind: "key", apiKey: key.trim() });
  void vscode.window.showInformationMessage(`Signed in to LiteLLM at ${root} with a virtual key`);
  return true;
};

const policyBlocked = async (deps: CommandDeps): Promise<boolean> => {
  await deps.settings.ready;
  const blocked = deps.settings.current().blocked;
  if (blocked !== undefined) {
    void vscode.window.showErrorMessage(blocked);
  }
  return blocked !== undefined;
};

export const signIn = async (deps: CommandDeps): Promise<void> => {
  if (await policyBlocked(deps)) {
    return;
  }
  const settings = deps.settings.current();
  const root = settings.gatewayRoot ?? (await promptGatewayUrl(deps));
  if (root === undefined) {
    return;
  }
  const signedIn = settings.signIn === "sso" ? await signInWithSso(deps, root) : await signInWithKey(deps, root);
  if (signedIn) {
    await deps.status.refresh();
    await offerCopilotSeat(deps);
  }
};

export const signOut = async (deps: CommandDeps): Promise<void> => {
  const root = deps.settings.current().gatewayRoot;
  if (root === undefined || (await deps.sessions.session(root)) === undefined) {
    void vscode.window.showInformationMessage("You are not signed in to LiteLLM");
    return;
  }
  await deps.sessions.signOut(root);
  void vscode.window.showInformationMessage("Signed out of LiteLLM");
};

const seatFailure = (deps: CommandDeps, failure: GatewayFailure, root: string): Promise<void> =>
  showNotice(vscode.window.showErrorMessage, describeFailure(failure, { model: "This model", gateway: root, ...deps.status.accountContext() }));

const tryAgain = async (message: string): Promise<void> => {
  const picked = await vscode.window.showWarningMessage(message, "Try again");
  if (picked !== undefined) {
    await vscode.commands.executeCommand(Commands.connectCopilotSeat);
  }
};

const reportOutcome = async (deps: CommandDeps, outcome: ConnectOutcome, root: string): Promise<void> => {
  switch (outcome.kind) {
    case "connected":
      void vscode.window.showInformationMessage(`GitHub Copilot connected as ${outcome.githubLogin ?? "your GitHub account"}`);
      return;
    case "denied":
      return tryAgain("Not connected. The GitHub sign-in was denied");
    case "expired":
      return tryAgain("Not connected. The GitHub code expired before it was approved");
    case "no_copilot_seat":
      void vscode.window.showWarningMessage("Your GitHub account has no Copilot seat. The other gateway models still work");
      return;
    case "failed":
      return seatFailure(deps, outcome.failure, root);
    case "cancelled":
      return;
  }
};

const reportSeat = async (deps: CommandDeps, result: SeatResult, root: string): Promise<void> => {
  switch (result.kind) {
    case "none_needed":
      void vscode.window.showInformationMessage(
        result.connectedAs.length === 0
          ? "This gateway has no GitHub Copilot seat models to connect"
          : `GitHub Copilot is already connected as ${result.connectedAs.join(", ")}`,
      );
      return;
    case "failed":
      return seatFailure(deps, result.failure, root);
    case "finished":
      return reportOutcome(deps, result.outcome, root);
  }
};

type SeatFlow = (api: CopilotApi, prompt: SeatPrompt, signal: AbortSignal) => Promise<SeatResult>;

const runSeatFlow = async (deps: CommandDeps, title: string, flow: SeatFlow): Promise<void> => {
  if (await policyBlocked(deps)) {
    return;
  }
  const root = deps.settings.current().gatewayRoot;
  if (root === undefined || (await deps.sessions.session(root)) === undefined) {
    const picked = await vscode.window.showWarningMessage("Sign in to LiteLLM before you connect your GitHub Copilot seat", "Sign in");
    if (picked !== undefined) {
      await vscode.commands.executeCommand(Commands.signIn);
    }
    return;
  }
  const owner = await deps.sessions.copilotSeatOwner(root);
  const api = createCopilotApi(deps.fetch, deps.sessions, root);
  const guarded = await deps.seatFlow.run(() =>
    withCancellableProgress(title, (progress, signal) => {
      const prompt: SeatPrompt = async (started) => {
        await vscode.env.clipboard.writeText(started.userCode);
        progress.report({ message: `Enter code ${started.userCode} on GitHub. It is on your clipboard` });
        await openExternal(started.verificationUri);
      };
      return flow(api, prompt, signal);
    }),
  );
  if (guarded.kind === "busy") {
    void vscode.window.showInformationMessage("Your GitHub Copilot seat is already being connected. Finish the step on GitHub's device page");
    return;
  }
  await deps.status.recordSeatResult(root, owner, guarded.value);
  await deps.status.refresh({ budget: "reuse", seat: "now" });
  await reportSeat(deps, guarded.value, root);
};

export const connectCopilotSeat = (deps: CommandDeps): Promise<void> =>
  runSeatFlow(deps, "Connecting your GitHub Copilot seat", (api, prompt, signal) => connectCopilotSeats(api, prompt, SYSTEM_CLOCK, signal));

export const reconnectCopilotSeatCommand = (deps: CommandDeps, credentialName: string): Promise<void> =>
  runSeatFlow(deps, "Reconnecting your GitHub Copilot seat", (api, prompt, signal) =>
    reconnectCopilotSeat(api, credentialName, prompt, SYSTEM_CLOCK, signal),
  );

export const showBudget = async (deps: CommandDeps): Promise<void> => {
  if (await policyBlocked(deps)) {
    return;
  }
  await deps.status.refresh({ budget: "now", seat: "reuse" });
  const lines = budgetDetails(deps.status.snapshot, deps.status.lastBlockedBy);
  await vscode.window.showInformationMessage("LiteLLM budget", { modal: true, detail: lines.join("\n") });
};

interface MenuItem extends vscode.QuickPickItem {
  readonly command: string;
}

const MENU: readonly MenuItem[] = [
  { label: "View budget details", command: Commands.showBudget },
  { label: "Connect GitHub Copilot seat", command: Commands.connectCopilotSeat },
  { label: "Refresh models", command: Commands.refreshModels },
  { label: "Get started", command: Commands.getStarted },
  { label: "Show log", command: Commands.showLog },
  { label: "Sign out", command: Commands.signOut },
];

export const showMenu = async (): Promise<void> => {
  const picked = await vscode.window.showQuickPick(MENU, { title: "LiteLLM" });
  if (picked !== undefined) {
    await vscode.commands.executeCommand(picked.command);
  }
};

export const openGetStarted = (): Thenable<unknown> => vscode.commands.executeCommand(Commands.openWalkthrough, WALKTHROUGH_ID, false);

const recoveryDeps = (deps: CommandDeps): RecoveryDeps => ({
  fetch: deps.fetch,
  refreshModels: () => deps.provider.refresh(),
  execute: (command) => vscode.commands.executeCommand(command),
  notifier: vscodeNotifier,
});

export const registerCommands = (deps: CommandDeps): readonly vscode.Disposable[] => [
  vscode.commands.registerCommand(Commands.signIn, () => signIn(deps)),
  vscode.commands.registerCommand(Commands.signOut, () => signOut(deps)),
  vscode.commands.registerCommand(Commands.connectCopilotSeat, () => connectCopilotSeat(deps)),
  vscode.commands.registerCommand(Commands.reconnectCopilotSeat, (credentialName: unknown) =>
    typeof credentialName === "string" ? reconnectCopilotSeatCommand(deps, credentialName) : connectCopilotSeat(deps),
  ),
  vscode.commands.registerCommand(Commands.refreshModels, async () => {
    await deps.settings.reloadPolicy();
    deps.provider.refresh();
    await deps.status.refresh({ budget: "now", seat: "reuse" });
  }),
  vscode.commands.registerCommand(Commands.pickModel, () => pickModel(recoveryDeps(deps))),
  vscode.commands.registerCommand(Commands.retryGateway, async (root: unknown) => {
    const gateway = typeof root === "string" ? root : deps.settings.current().gatewayRoot;
    if (gateway !== undefined && (await retryGateway(recoveryDeps(deps), gateway))) {
      await deps.status.refresh();
    }
  }),
  vscode.commands.registerCommand(Commands.showBudget, () => showBudget(deps)),
  vscode.commands.registerCommand(Commands.showMenu, showMenu),
  vscode.commands.registerCommand(Commands.getStarted, openGetStarted),
  vscode.commands.registerCommand(Commands.showLog, () => deps.log.show()),
];
