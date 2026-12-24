import { execFile } from "node:child_process";
import { readFile } from "node:fs/promises";
import { basename, dirname } from "node:path";
import * as vscode from "vscode";
import type { Logger } from "./ids";
import {
  describePolicySource,
  effectiveSettings,
  loadPolicy,
  policyLogLines,
  readRegistryPolicy,
  type EffectiveSettings,
  type PolicyFileRead,
  type PolicyLoad,
  type PolicySource,
  type RunCommand,
  type UserSettings,
} from "./policy";

const COMMAND_TIMEOUT_MS = 10_000;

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

export const runCommand: RunCommand = (file, args) =>
  new Promise((resolve) => {
    execFile(file, [...args], { windowsHide: true, timeout: COMMAND_TIMEOUT_MS, encoding: "utf8" }, (error, stdout, stderr) => {
      const exitCode = error === null ? 0 : typeof error.code === "number" ? error.code : -1;
      resolve({ exitCode, stdout, stderr: stderr === "" && error !== null ? error.message : stderr });
    });
  });

export const readPolicy = (source: PolicySource, run: RunCommand): Promise<PolicyFileRead> =>
  source.kind === "file" ? readPolicyFile(source.path) : readRegistryPolicy(run, source.regExe);

const watchPolicyFile = (path: string, reload: () => void): readonly vscode.Disposable[] => {
  const watcher = vscode.workspace.createFileSystemWatcher(new vscode.RelativePattern(vscode.Uri.file(dirname(path)), basename(path)));
  return [watcher, watcher.onDidCreate(reload), watcher.onDidChange(reload), watcher.onDidDelete(reload)];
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
    private readonly source: PolicySource,
    private readonly log: Logger,
    private readonly run: RunCommand = runCommand,
  ) {
    this.subscriptions = [
      ...(source.kind === "file" ? watchPolicyFile(source.path, () => void this.reloadPolicy()) : []),
      vscode.workspace.onDidChangeConfiguration((event) => {
        if (event.affectsConfiguration(SETTINGS_SECTION)) {
          this.emitter.fire();
        }
      }),
    ];
  }

  current(): EffectiveSettings {
    return effectiveSettings(this.policy, readUserSettings(), describePolicySource(this.source));
  }

  async reloadPolicy(): Promise<void> {
    this.policy = loadPolicy(await readPolicy(this.source, this.run));
    policyLogLines(describePolicySource(this.source), this.policy).forEach((line) => this.log.info(line));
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
