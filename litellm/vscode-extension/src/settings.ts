import { readFile } from "node:fs/promises";
import { basename, dirname } from "node:path";
import * as vscode from "vscode";
import type { Logger } from "./ids";
import { effectiveSettings, loadPolicy, policyLogLines, type EffectiveSettings, type PolicyFileRead, type PolicyLoad, type UserSettings } from "./policy";

export const SETTINGS_SECTION = "litellm";

const MISSING_FILE_CODES: ReadonlySet<string> = new Set(["ENOENT", "ENOTDIR"]);

const errorCode = (error: unknown): string | undefined =>
  error instanceof Error && "code" in error && typeof error.code === "string" ? error.code : undefined;

export const readPolicyFile = async (path: string): Promise<PolicyFileRead> => {
  try {
    return { kind: "read", text: await readFile(path, "utf8") };
  } catch (error) {
    const code = errorCode(error);
    return code !== undefined && MISSING_FILE_CODES.has(code)
      ? { kind: "missing" }
      : { kind: "unreadable", reason: error instanceof Error ? error.message : String(error) };
  }
};

const readUserSettings = (): UserSettings => {
  const configuration = vscode.workspace.getConfiguration(SETTINGS_SECTION);
  return {
    gatewayUrl: configuration.get("gatewayUrl"),
    signIn: configuration.get("signIn"),
    connectCopilotSeat: configuration.get("connectCopilotSeat"),
  };
};

export class SettingsState implements vscode.Disposable {
  private policy: PolicyLoad = { kind: "absent" };
  private readonly emitter = new vscode.EventEmitter<void>();
  private readonly subscriptions: readonly vscode.Disposable[];
  readonly onDidChange = this.emitter.event;

  constructor(
    private readonly policyPath: string,
    private readonly log: Logger,
  ) {
    const watcher = vscode.workspace.createFileSystemWatcher(
      new vscode.RelativePattern(vscode.Uri.file(dirname(policyPath)), basename(policyPath)),
    );
    this.subscriptions = [
      watcher,
      watcher.onDidCreate(() => void this.reloadPolicy()),
      watcher.onDidChange(() => void this.reloadPolicy()),
      watcher.onDidDelete(() => void this.reloadPolicy()),
      vscode.workspace.onDidChangeConfiguration((event) => {
        if (event.affectsConfiguration(SETTINGS_SECTION)) {
          this.emitter.fire();
        }
      }),
    ];
  }

  current(): EffectiveSettings {
    return effectiveSettings(this.policy, readUserSettings());
  }

  async reloadPolicy(): Promise<void> {
    this.policy = loadPolicy(await readPolicyFile(this.policyPath));
    policyLogLines(this.policyPath, this.policy).forEach((line) => this.log.info(line));
    this.emitter.fire();
  }

  async saveGatewayUrl(root: string): Promise<void> {
    await vscode.workspace.getConfiguration(SETTINGS_SECTION).update("gatewayUrl", root, vscode.ConfigurationTarget.Global);
  }

  dispose(): void {
    this.subscriptions.forEach((subscription) => subscription.dispose());
    this.emitter.dispose();
  }
}
