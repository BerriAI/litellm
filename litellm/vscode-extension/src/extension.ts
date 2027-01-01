import * as vscode from "vscode";
import { openGetStarted, registerCommands, vscodeNotifier } from "./commands";
import { OneAtATime, createCopilotApi } from "./copilot";
import { createGatewayClient } from "./gateway";
import { SESSION_VENDOR, VENDOR } from "./ids";
import { policySource, signInModeRefusal } from "./policy";
import { LiteLLMChatProvider, type InputChange } from "./provider";
import { SESSION_KEY_PREFIX, SessionManager } from "./session";
import { SettingsState } from "./settings";
import { refreshSession, revokeSession } from "./sso";
import { StatusController } from "./status";

const WALKTHROUGH_SHOWN_KEY = "litellm.walkthroughShown";

export async function activate(context: vscode.ExtensionContext): Promise<void> {
  const log = vscode.window.createOutputChannel("LiteLLM", { log: true });
  const settings = new SettingsState(policySource(process.platform, process.env), log);
  const inputsChanged = new vscode.EventEmitter<InputChange>();
  const refreshStatus = (): void => void status.refresh();
  const inputsDidChange = (change: InputChange): void => {
    inputsChanged.fire(change);
    refreshStatus();
  };
  const sessions = new SessionManager({
    secrets: context.secrets,
    tokens: {
      refresh: (session) => refreshSession(fetch, session, Date.now),
      revoke: async (session) => {
        const result = await revokeSession(fetch, session);
        if (result.kind === "failed") {
          log.warn(`Could not revoke the LiteLLM sign-in: ${result.reason}`);
        }
      },
    },
    now: Date.now,
    sleep: (milliseconds) => new Promise((resolve) => setTimeout(resolve, milliseconds)),
    log,
    onDidChange: inputsDidChange,
    signInRefusal: (mode) => signInModeRefusal(settings.current(), mode),
  });
  const status: StatusController = new StatusController({
    fetch,
    settings,
    sessions,
    log,
    onSignedIn: () => provider.refresh(),
    now: Date.now,
    schedule: (run, delayMs) => {
      const timer = setTimeout(run, delayMs);
      return { cancel: () => clearTimeout(timer) };
    },
  });
  const provider: LiteLLMChatProvider = new LiteLLMChatProvider({
    gateway: createGatewayClient(),
    sessions,
    connection: () => settings.current(),
    notifier: vscodeNotifier,
    account: () => status.accountContext(),
    onRequestFinished: (summary) => status.recordRequest(summary),
    copilotApi: (gatewayRoot) => createCopilotApi(fetch, sessions, gatewayRoot),
    onDidChangeInputs: inputsChanged.event,
    ready: () => settings.ready,
  });
  context.subscriptions.push(
    log,
    settings,
    inputsChanged,
    status,
    provider,
    vscode.lm.registerLanguageModelChatProvider(VENDOR, provider.modelsOf("manual")),
    vscode.lm.registerLanguageModelChatProvider(SESSION_VENDOR, provider.modelsOf("session")),
    ...registerCommands({ fetch, log, settings, sessions, status, provider, seatFlow: new OneAtATime() }),
    settings.onDidChange(() => inputsDidChange("settings")),
    context.secrets.onDidChange((event) => {
      if (event.key.startsWith(SESSION_KEY_PREFIX)) {
        refreshStatus();
      }
    }),
  );
  await settings.ready;
  refreshStatus();
  const root = settings.current().gatewayRoot;
  const signedIn = root !== undefined && (await sessions.session(root)) !== undefined;
  if (!signedIn && context.globalState.get<boolean>(WALKTHROUGH_SHOWN_KEY) !== true) {
    await context.globalState.update(WALKTHROUGH_SHOWN_KEY, true);
    await openGetStarted();
  }
}

export function deactivate(): void {}
