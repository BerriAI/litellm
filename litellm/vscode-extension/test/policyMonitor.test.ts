import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, describe, expect, it, vi } from "vitest";
import { effectiveSettings, type PolicyFileRead, type PolicyLoad, type UserSettings } from "../src/policy";
import { POLICY_CHECK_INTERVAL_MS, PolicyMonitor, readPolicy } from "../src/policyMonitor";

const scratch = mkdtempSync(join(tmpdir(), "litellm-vscode-policy-"));

afterAll(() => {
  rmSync(scratch, { recursive: true, force: true });
});

const user: UserSettings = { gatewayUrl: "https://mine.example.com", signIn: "key", connectCopilotSeat: true };

class Trigger {
  private listeners: (() => void)[] = [];
  intervals: number[] = [];

  readonly subscribe = (listener: () => void): { dispose(): void } => {
    this.listeners = [...this.listeners, listener];
    return {
      dispose: () => {
        this.listeners = this.listeners.filter((candidate) => candidate !== listener);
      },
    };
  };

  readonly every = (run: () => void, intervalMs: number): { dispose(): void } => {
    this.intervals = [...this.intervals, intervalMs];
    return this.subscribe(run);
  };

  fire(): void {
    this.listeners.forEach((listener) => listener());
  }
}

const monitorOver = (read: () => Promise<PolicyFileRead>): { readonly monitor: PolicyMonitor; readonly focus: Trigger; readonly timer: Trigger; readonly changes: PolicyLoad[] } => {
  const focus = new Trigger();
  const timer = new Trigger();
  const changes: PolicyLoad[] = [];
  const monitor = new PolicyMonitor({ read, onWindowFocus: focus.subscribe, every: timer.every, onChange: (load) => changes.push(load) });
  return { monitor, focus, timer, changes };
};

const lockPolicy = JSON.stringify({ "litellm.gatewayUrl": "https://litellm.corp.example.com", "litellm.lockConnection": true });

describe("PolicyMonitor", () => {
  it("applies a lock pushed into a folder that did not exist when VS Code started, on the next window focus", async () => {
    const folder = join(scratch, "focus", "litellm");
    const path = join(folder, "vscode-policy.json");
    const { monitor, focus, changes } = monitorOver(() => readPolicy({ kind: "file", path }, async () => ({ exitCode: 1, stdout: "", stderr: "" })));
    await monitor.check();
    expect(changes).toEqual([{ kind: "absent" }]);
    mkdirSync(folder, { recursive: true });
    writeFileSync(path, lockPolicy);
    focus.fire();
    await vi.waitFor(() => expect(changes).toHaveLength(2));
    expect(effectiveSettings(monitor.load, user, path).lockedGateway).toBe("https://litellm.corp.example.com");
  });

  it("applies a policy on the next timer tick about once a minute, the registry included", async () => {
    const reads: PolicyFileRead[] = [{ kind: "missing" }, { kind: "read", text: lockPolicy }];
    const { monitor, timer, changes } = monitorOver(async () => reads.shift() ?? { kind: "read", text: lockPolicy });
    expect(timer.intervals).toEqual([POLICY_CHECK_INTERVAL_MS]);
    expect(POLICY_CHECK_INTERVAL_MS).toBe(60_000);
    await monitor.check();
    timer.fire();
    await vi.waitFor(() => expect(changes).toHaveLength(2));
    expect(effectiveSettings(monitor.load, user, "HKLM\\SOFTWARE\\Policies\\LiteLLM\\VSCode\\Policy").lockedGateway).toBe("https://litellm.corp.example.com");
  });

  it("fires nothing when the policy did not change", async () => {
    const folder = join(scratch, "unchanged");
    mkdirSync(folder, { recursive: true });
    const path = join(folder, "vscode-policy.json");
    writeFileSync(path, lockPolicy);
    const { monitor, focus, timer, changes } = monitorOver(() => readPolicy({ kind: "file", path }, async () => ({ exitCode: 1, stdout: "", stderr: "" })));
    await monitor.check();
    focus.fire();
    timer.fire();
    expect(await monitor.check()).toBe(false);
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(changes).toHaveLength(1);
  });

  it("stops checking once disposed", async () => {
    const read = vi.fn(async (): Promise<PolicyFileRead> => ({ kind: "missing" }));
    const { monitor, focus, timer } = monitorOver(read);
    monitor.dispose();
    focus.fire();
    timer.fire();
    expect(read).not.toHaveBeenCalled();
  });
});
