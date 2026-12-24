import * as vscode from "vscode";
import { openGetStarted, registerCommands, vscodeNotifier } from "./commands";
import { OneAtATime, createCopilotApi } from "./copilot";
import { createGatewayClient } from "./gateway";
import { VENDOR } from "./ids";
import { policyFilePath } from "./policy";
import { LiteLLMChatProvider, type InputChange } from "./provider";
import { SESSION_KEY_PREFIX, SessionManager, fixedKeyAccess } from "./session";
import { SettingsState } from "./settings";
import { refreshSession, revokeSession } from "./sso";
import { StatusController } from "./status";

const WALKTHROUGH_SHOWN_KEY = "litellm.walkthroughShown";

export async function activate(context: vscode.ExtensionContext): Promise<void> {
  const log = vscode.window.createOutputChannel("LiteLLM", { log: true });
  const settings = new SettingsState(policyFilePath(process.platform, process.env), log);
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
    log,
    onDidChange: inputsDidChange,
  });
  const status: StatusController = new StatusController({
    fetch,
    settings,
    sessions,
    log,
    onSignedIn: () => provider.refresh(),
  });
  const provider: LiteLLMChatProvider = new LiteLLMChatProvider({
    gateway: createGatewayClient(),
    sessions,
    connection: () => settings.current(),
    notifier: vscodeNotifier,
    account: () => status.accountContext(),
    onRequestFinished: (summary) => status.recordRequest(summary),
    copilotApi: (route) =>
      route.kind === "session"
        ? createCopilotApi(fetch, sessions, route.gatewayRoot)
        : createCopilotApi(fetch, fixedKeyAccess(route.gateway.apiKey), route.gateway.baseUrl),
    onDidChangeInputs: inputsChanged.event,
  });
  context.subscriptions.push(
    log,
    settings,
    inputsChanged,
    status,
    provider,
    vscode.lm.registerLanguageModelChatProvider(VENDOR, provider),
    ...registerCommands({ fetch, log, settings, sessions, status, provider, seatFlow: new OneAtATime() }),
    settings.onDidChange(() => inputsDidChange("settings")),
    context.secrets.onDidChange((event) => {
      if (event.key.startsWith(SESSION_KEY_PREFIX)) {
        refreshStatus();
      }
    }),
  );
  await settings.reloadPolicy();
  refreshStatus();
  const root = settings.current().gatewayRoot;
  const signedIn = root !== undefined && (await sessions.session(root)) !== undefined;
  if (!signedIn && context.globalState.get<boolean>(WALKTHROUGH_SHOWN_KEY) !== true) {
    await context.globalState.update(WALKTHROUGH_SHOWN_KEY, true);
    await openGetStarted();
  }
}

export function deactivate(): void {}
