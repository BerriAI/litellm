import { basename, dirname } from "node:path";
import * as vscode from "vscode";
import type { Logger } from "./ids";
import { describePolicySource, effectiveSettings, policyLogLines, type EffectiveSettings, type PolicySource, type RunCommand, type UserSettings } from "./policy";
import { PolicyMonitor, policyCheckTiming, readPolicy, runCommand } from "./policyMonitor";

export const SETTINGS_SECTION = "litellm";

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

const onWindowFocus = (listener: () => void): vscode.Disposable =>
  vscode.window.onDidChangeWindowState((state) => {
    if (state.focused) {
      listener();
    }
  });

const every = (run: () => void, intervalMs: number): vscode.Disposable => {
  const timer = setInterval(run, intervalMs);
  return new vscode.Disposable(() => clearInterval(timer));
};

export class SettingsState implements vscode.Disposable {
  private readonly emitter = new vscode.EventEmitter<void>();
  private readonly monitor: PolicyMonitor;
  private readonly subscriptions: readonly vscode.Disposable[];
  readonly onDidChange = this.emitter.event;

  constructor(
    private readonly source: PolicySource,
    private readonly log: Logger,
    run: RunCommand = runCommand,
  ) {
    const location = describePolicySource(source);
    this.monitor = new PolicyMonitor({
      read: () => readPolicy(source, run),
      timing: policyCheckTiming(source),
      now: Date.now,
      onWindowFocus,
      every,
      onChange: (load) => {
        policyLogLines(location, load).forEach((line) => this.log.info(line));
        this.emitter.fire();
      },
      onUnchecked: (reason) => this.log.warn(`Could not check the managed policy at ${location} (${reason}), so the policy read before still applies`),
    });
    this.subscriptions = [
      this.monitor,
      ...(source.kind === "file" ? watchPolicyFile(source.path, () => void this.monitor.check()) : []),
      vscode.workspace.onDidChangeConfiguration((event) => {
        if (event.affectsConfiguration(SETTINGS_SECTION)) {
          this.emitter.fire();
        }
      }),
    ];
  }

  get ready(): Promise<void> {
    return this.monitor.ready;
  }

  current(): EffectiveSettings {
    return effectiveSettings(this.monitor.load, readUserSettings(), describePolicySource(this.source));
  }

  async reloadPolicy(): Promise<void> {
    await this.monitor.check();
  }

  async saveGatewayUrl(root: string): Promise<void> {
    await vscode.workspace.getConfiguration(SETTINGS_SECTION).update("gatewayUrl", root, vscode.ConfigurationTarget.Global);
  }

  dispose(): void {
    this.subscriptions.forEach((subscription) => subscription.dispose());
    this.emitter.dispose();
  }
}
