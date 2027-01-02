import { execFile } from "node:child_process";
import { readFile } from "node:fs/promises";
import { loadPolicy, readRegistryPolicy, type PolicyFileRead, type PolicyLoad, type PolicySource, type RunCommand } from "./policy";

export interface PolicyCheckTiming {
  readonly focusMinimumGapMs: number;
  readonly intervalMs: number;
}

export const FILE_POLICY_TIMING: PolicyCheckTiming = { focusMinimumGapMs: 0, intervalMs: 60_000 };
export const REGISTRY_POLICY_TIMING: PolicyCheckTiming = { focusMinimumGapMs: 30_000, intervalMs: 5 * 60_000 };

export const policyCheckTiming = (source: PolicySource): PolicyCheckTiming =>
  source.kind === "file" ? FILE_POLICY_TIMING : REGISTRY_POLICY_TIMING;

export const COMMAND_TIMEOUT_MS = 30_000;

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

export const commandRunner =
  (timeoutMs: number): RunCommand =>
  (file, args) =>
    new Promise((resolve) => {
      execFile(file, [...args], { windowsHide: true, timeout: timeoutMs, encoding: "utf8" }, (error, stdout, stderr) => {
        if (error !== null && typeof error.code === "string") {
          resolve({ kind: "not_started", reason: error.message });
          return;
        }
        if (error !== null && error.killed === true) {
          resolve({ kind: "timed_out", afterMs: timeoutMs });
          return;
        }
        if (error !== null && typeof error.signal === "string") {
          resolve({ kind: "killed", signal: error.signal, stdout, stderr });
          return;
        }
        const exitCode = error === null ? 0 : typeof error.code === "number" ? error.code : -1;
        resolve({ kind: "exited", exitCode, stdout, stderr: stderr === "" && error !== null ? error.message : stderr });
      });
    });

export const runCommand: RunCommand = commandRunner(COMMAND_TIMEOUT_MS);

export const readPolicy = (source: PolicySource, run: RunCommand): Promise<PolicyFileRead> =>
  source.kind === "file" ? readPolicyFile(source.path) : readRegistryPolicy(run, source.powershell);

interface Disposable {
  dispose(): void;
}

export interface PolicyMonitorDeps {
  readonly read: () => Promise<PolicyFileRead>;
  readonly timing: PolicyCheckTiming;
  readonly now: () => number;
  readonly onWindowFocus: (listener: () => void) => Disposable;
  readonly every: (run: () => void, intervalMs: number) => Disposable;
  readonly onChange: (load: PolicyLoad) => void;
  readonly onUnchecked: (reason: string) => void;
}

export class PolicyMonitor implements Disposable {
  private current: PolicyLoad | undefined;
  private lastCheckAt = Number.NEGATIVE_INFINITY;
  private readonly subscriptions: readonly Disposable[];
  readonly ready: Promise<void>;

  constructor(private readonly deps: PolicyMonitorDeps) {
    this.subscriptions = [deps.onWindowFocus(() => this.checkOnFocus()), deps.every(() => void this.check(), deps.timing.intervalMs)];
    this.ready = this.check().then(() => undefined);
  }

  get load(): PolicyLoad {
    return this.current ?? { kind: "absent" };
  }

  async check(): Promise<boolean> {
    this.lastCheckAt = this.deps.now();
    const next = loadPolicy(await this.deps.read());
    if (next.kind === "unchecked" && this.current !== undefined && this.current.kind !== "unchecked") {
      this.deps.onUnchecked(next.reason);
      return false;
    }
    if (this.current !== undefined && JSON.stringify(next) === JSON.stringify(this.current)) {
      return false;
    }
    this.current = next;
    this.deps.onChange(next);
    return true;
  }

  private checkOnFocus(): void {
    if (this.deps.now() - this.lastCheckAt >= this.deps.timing.focusMinimumGapMs) {
      void this.check();
    }
  }

  dispose(): void {
    this.subscriptions.forEach((subscription) => subscription.dispose());
  }
}
