import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, describe, expect, it, vi } from "vitest";
import { effectiveSettings, type CommandResult, type PolicyFileRead, type PolicyLoad, type UserSettings } from "../src/policy";
import { FILE_POLICY_TIMING, PolicyMonitor, REGISTRY_POLICY_TIMING, policyCheckTiming, readPolicy, type PolicyCheckTiming } from "../src/policyMonitor";

const scratch = mkdtempSync(join(tmpdir(), "litellm-vscode-policy-"));

afterAll(() => {
  rmSync(scratch, { recursive: true, force: true });
});

const user: UserSettings = { gatewayUrl: "https://mine.example.com", signIn: "key", connectCopilotSeat: true };
const noRegistry = async (): Promise<CommandResult> => ({ kind: "not_started", reason: "not Windows" });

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

interface Monitored {
  readonly monitor: PolicyMonitor;
  readonly focus: Trigger;
  readonly timer: Trigger;
  readonly changes: PolicyLoad[];
  readonly clock: { now: number };
}

const monitorOver = (read: () => Promise<PolicyFileRead>, timing: PolicyCheckTiming = FILE_POLICY_TIMING): Monitored => {
  const focus = new Trigger();
  const timer = new Trigger();
  const changes: PolicyLoad[] = [];
  const clock = { now: 0 };
  const monitor = new PolicyMonitor({ read, timing, now: () => clock.now, onWindowFocus: focus.subscribe, every: timer.every, onChange: (load) => changes.push(load) });
  return { monitor, focus, timer, changes, clock };
};

const lockPolicy = JSON.stringify({ "litellm.gatewayUrl": "https://litellm.corp.example.com", "litellm.lockConnection": true });

describe("PolicyMonitor", () => {
  it("applies a lock pushed into a folder that did not exist when VS Code started, on the next window focus", async () => {
    const folder = join(scratch, "focus", "litellm");
    const path = join(folder, "vscode-policy.json");
    const { monitor, focus, changes } = monitorOver(() => readPolicy({ kind: "file", path }, noRegistry));
    await monitor.ready;
    expect(changes).toEqual([{ kind: "absent" }]);
    mkdirSync(folder, { recursive: true });
    writeFileSync(path, lockPolicy);
    focus.fire();
    await vi.waitFor(() => expect(changes).toHaveLength(2));
    expect(effectiveSettings(monitor.load, user, path).lockedGateway).toBe("https://litellm.corp.example.com");
  });

  it("checks a file policy every minute and the Windows registry every five minutes", () => {
    expect(policyCheckTiming({ kind: "file", path: "/etc/litellm/vscode-policy.json" })).toEqual({ focusMinimumGapMs: 0, intervalMs: 60_000 });
    expect(policyCheckTiming({ kind: "registry", powershell: "powershell.exe" })).toEqual({ focusMinimumGapMs: 30_000, intervalMs: 300_000 });
    expect(monitorOver(async () => ({ kind: "missing" }), REGISTRY_POLICY_TIMING).timer.intervals).toEqual([300_000]);
  });

  it("applies a registry policy on the next timer tick", async () => {
    const reads: PolicyFileRead[] = [{ kind: "missing" }, { kind: "read", text: lockPolicy }];
    const { monitor, timer, changes } = monitorOver(async () => reads.shift() ?? { kind: "read", text: lockPolicy }, REGISTRY_POLICY_TIMING);
    await monitor.ready;
    timer.fire();
    await vi.waitFor(() => expect(changes).toHaveLength(2));
    expect(effectiveSettings(monitor.load, user, "HKLM\\SOFTWARE\\Policies\\LiteLLM\\VSCode\\Policy").lockedGateway).toBe("https://litellm.corp.example.com");
  });

  it("starts PowerShell for the registry at most once every 30 seconds on window focus", async () => {
    const read = vi.fn(async (): Promise<PolicyFileRead> => ({ kind: "missing" }));
    const { monitor, focus, clock } = monitorOver(read, REGISTRY_POLICY_TIMING);
    await monitor.ready;
    clock.now = 10_000;
    focus.fire();
    expect(read).toHaveBeenCalledTimes(1);
    clock.now = 30_000;
    focus.fire();
    expect(read).toHaveBeenCalledTimes(2);
    clock.now = 45_000;
    focus.fire();
    expect(read).toHaveBeenCalledTimes(2);
  });

  it("fires nothing when the policy did not change", async () => {
    const folder = join(scratch, "unchanged");
    mkdirSync(folder, { recursive: true });
    const path = join(folder, "vscode-policy.json");
    writeFileSync(path, lockPolicy);
    const { monitor, focus, timer, changes } = monitorOver(() => readPolicy({ kind: "file", path }, noRegistry));
    await monitor.ready;
    focus.fire();
    timer.fire();
    expect(await monitor.check()).toBe(false);
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(changes).toHaveLength(1);
  });

  it("stops checking once disposed", async () => {
    const read = vi.fn(async (): Promise<PolicyFileRead> => ({ kind: "missing" }));
    const { monitor, focus, timer, clock } = monitorOver(read);
    await monitor.ready;
    monitor.dispose();
    clock.now = 1_000_000;
    focus.fire();
    timer.fire();
    expect(read).toHaveBeenCalledTimes(1);
  });
});
