import { execFile } from "node:child_process";
import { readFile } from "node:fs/promises";
import { loadPolicy, readRegistryPolicy, type PolicyFileRead, type PolicyLoad, type PolicySource, type RunCommand } from "./policy";

export const POLICY_CHECK_INTERVAL_MS = 60_000;

const COMMAND_TIMEOUT_MS = 10_000;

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

interface Disposable {
  dispose(): void;
}

export interface PolicyMonitorDeps {
  readonly read: () => Promise<PolicyFileRead>;
  readonly onWindowFocus: (listener: () => void) => Disposable;
  readonly every: (run: () => void, intervalMs: number) => Disposable;
  readonly onChange: (load: PolicyLoad) => void;
}

export class PolicyMonitor implements Disposable {
  private current: PolicyLoad | undefined;
  private readonly subscriptions: readonly Disposable[];

  constructor(private readonly deps: PolicyMonitorDeps) {
    this.subscriptions = [deps.onWindowFocus(() => void this.check()), deps.every(() => void this.check(), POLICY_CHECK_INTERVAL_MS)];
  }

  get load(): PolicyLoad {
    return this.current ?? { kind: "absent" };
  }

  async check(): Promise<boolean> {
    const next = loadPolicy(await this.deps.read());
    if (this.current !== undefined && JSON.stringify(next) === JSON.stringify(this.current)) {
      return false;
    }
    this.current = next;
    this.deps.onChange(next);
    return true;
  }

  dispose(): void {
    this.subscriptions.forEach((subscription) => subscription.dispose());
  }
}
