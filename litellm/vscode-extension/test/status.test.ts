import { afterEach, describe, expect, it } from "vitest";
import { ContextKeys } from "../src/ids";
import { budgetDetails } from "../src/account";
import { effectiveSettings } from "../src/policy";
import type { CredentialLookup, SessionEnd, StoredSession } from "../src/session";
import { StatusController, type StatusSessions } from "../src/status";
import { createdStatusBarItems, executedCommands, type MockStatusBarItem } from "./vscode-mock";

const ROOT = "https://litellm.example.com";

class SwitchableSessions implements StatusSessions {
  current: StoredSession | undefined;

  constructor(initial: StoredSession | undefined) {
    this.current = initial;
  }

  async session(): Promise<StoredSession | undefined> {
    return this.current;
  }

  async credential(): Promise<CredentialLookup> {
    return this.current?.kind === "key" ? { kind: "ok", apiKey: this.current.apiKey, mode: "key" } : { kind: "signed_out" };
  }

  async renewAfterRejection(): Promise<CredentialLookup> {
    return { kind: "signed_out" };
  }

  async endSession(): Promise<SessionEnd> {
    this.current = undefined;
    return "ended";
  }

  async noCopilotSeat(): Promise<boolean> {
    return false;
  }

  async rememberNoCopilotSeat(): Promise<boolean> {
    return false;
  }

  async forgetNoCopilotSeat(): Promise<boolean> {
    return false;
  }
}

const controllers: StatusController[] = [];

afterEach(() => {
  controllers.splice(0).forEach((controller) => controller.dispose());
  executedCommands.splice(0);
});

interface Scheduled {
  readonly run: () => void;
  readonly delayMs: number;
  cancelled: boolean;
}

interface Harness {
  readonly controller: StatusController;
  readonly item: MockStatusBarItem;
  readonly signIns: number[];
  readonly reads: string[];
  readonly scheduled: Scheduled[];
  readonly clock: { now: number };
}

const statusFor = (sessions: SwitchableSessions, blocked: string | undefined = undefined): Harness => {
  const signIns: number[] = [];
  const reads: string[] = [];
  const scheduled: Scheduled[] = [];
  const clock = { now: 1_000_000 };
  const settings = effectiveSettings({ kind: "absent" }, { gatewayUrl: ROOT, signIn: "key", connectCopilotSeat: true }, "/etc/litellm/vscode-policy.json");
  const controller = new StatusController({
    fetch: async (input) => {
      const path = new URL(String(input)).pathname;
      reads.push(path);
      return path === "/key/info"
        ? new Response(JSON.stringify({ info: { user_id: "u-1", spend: 1, max_budget: 10 } }))
        : new Response('{"detail":"Not Found"}', { status: 404 });
    },
    settings: { current: () => ({ ...settings, blocked }) },
    sessions,
    log: { info: () => undefined, warn: () => undefined, error: () => undefined },
    onSignedIn: () => signIns.push(1),
    now: () => clock.now,
    schedule: (run, delayMs) => {
      const task: Scheduled = { run, delayMs, cancelled: false };
      scheduled.push(task);
      return {
        cancel: () => {
          task.cancelled = true;
        },
      };
    },
  });
  controllers.push(controller);
  const item = createdStatusBarItems.at(-1);
  if (item === undefined) {
    throw new Error("no status bar item");
  }
  return { controller, item, signIns, reads, scheduled, clock };
};

const settle = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 0));

const answered = { model: "claude-sonnet-5-6", answeredBy: undefined, answered: true, cost: 0.5, blockedBy: undefined } as const;

describe("StatusController", () => {
  it("drops the last request's cost when the session ends and does not bring it back for the next sign-in", async () => {
    const sessions = new SwitchableSessions({ kind: "key", apiKey: "test-key-first" });
    const { controller, item } = statusFor(sessions);
    await controller.refresh();
    controller.recordRequest(answered);
    await controller.refresh();
    expect(item.tooltip).toContain("Last request: claude-sonnet-5-6, $0.50");

    sessions.current = undefined;
    await controller.refresh();
    expect(item.text).toBe("LiteLLM: Sign in");

    sessions.current = { kind: "key", apiKey: "test-key-second" };
    await controller.refresh();
    expect(item.text).toBe("LiteLLM $1.00 / $10");
    expect(item.tooltip).not.toContain("Last request");
  });

  it("drops the last request when another sign-in replaced the session without a sign-out in between", async () => {
    const sessions = new SwitchableSessions({ kind: "key", apiKey: "test-key-first" });
    const { controller, item } = statusFor(sessions);
    await controller.refresh();
    controller.recordRequest(answered);
    sessions.current = { kind: "key", apiKey: "test-key-replacement" };
    await controller.refresh();
    expect(item.tooltip).not.toContain("Last request");
  });

  it("keeps the signed-in context key current and asks for a model refresh only when someone signs in", async () => {
    const sessions = new SwitchableSessions({ kind: "key", apiKey: "test-key-first" });
    const { controller, signIns } = statusFor(sessions);
    await controller.refresh();
    sessions.current = undefined;
    await controller.refresh();
    expect(signIns).toEqual([]);
    sessions.current = { kind: "key", apiKey: "test-key-second" };
    await controller.refresh();
    expect(signIns).toEqual([1]);
    const signedInValues = executedCommands.filter((args) => args[0] === "setContext" && args[1] === ContextKeys.signedIn).map((args) => args[2]);
    expect(signedInValues).toEqual([true, false, true]);
  });
});

describe("StatusController gateway reads", () => {
  it("reads the budget and the Copilot connections once per sign-in, not on every change event", async () => {
    const sessions = new SwitchableSessions({ kind: "key", apiKey: "test-key-first" });
    const { controller, reads } = statusFor(sessions);
    await controller.refresh();
    await controller.refresh();
    await controller.refresh();
    expect(reads.sort()).toEqual(["/credentials/user_connections", "/key/info", "/user/info"]);
    sessions.current = { kind: "key", apiKey: "test-key-second" };
    await controller.refresh();
    expect(reads.filter((path) => path === "/credentials/user_connections")).toHaveLength(2);
  });

  it("refreshes the budget after answers at most once a minute and never rereads the Copilot connections for it", async () => {
    const { controller, reads, scheduled, clock } = statusFor(new SwitchableSessions({ kind: "key", apiKey: "test-key-first" }));
    await controller.refresh();
    reads.splice(0);
    controller.recordRequest(answered);
    controller.recordRequest(answered);
    controller.recordRequest(answered);
    expect(scheduled.map((task) => task.delayMs)).toEqual([60_000]);
    expect(reads).toEqual([]);
    clock.now += 60_000;
    scheduled[0]?.run();
    await settle();
    expect(reads.sort()).toEqual(["/key/info", "/user/info"]);
    clock.now += 61_000;
    controller.recordRequest(answered);
    expect(scheduled.at(-1)?.delayMs).toBe(0);
  });

  it("reads the budget at once for View budget details and the connections at once after Connect Copilot seat", async () => {
    const { controller, reads } = statusFor(new SwitchableSessions({ kind: "key", apiKey: "test-key-first" }));
    await controller.refresh();
    reads.splice(0);
    await controller.refresh({ budget: "now", seat: "reuse" });
    expect(reads.sort()).toEqual(["/key/info", "/user/info"]);
    reads.splice(0);
    await controller.refresh({ budget: "reuse", seat: "now" });
    expect(reads).toEqual(["/credentials/user_connections"]);
  });

  it("sends nothing and says so while the managed policy cannot be read", async () => {
    const message = "Your organization's LiteLLM policy at /etc/litellm/vscode-policy.json could not be read (it is not valid JSON). Ask your admin to fix it";
    const { controller, item, reads } = statusFor(new SwitchableSessions({ kind: "key", apiKey: "test-key-first" }), message);
    await controller.refresh();
    expect(reads).toEqual([]);
    expect(item.text).toBe("LiteLLM: Policy error");
    expect(item.tooltip).toBe(message);
  });
});

describe("the last request in the tooltip", () => {
  it("shows the answer's model and cost as soon as the request finishes, before the throttled budget read", async () => {
    const { controller, item, scheduled } = statusFor(new SwitchableSessions({ kind: "key", apiKey: "test-key-first" }));
    await controller.refresh();
    controller.recordRequest({ model: "copilot-gpt-5", answeredBy: "claude-sonnet-4-5", answered: true, cost: 0.18, blockedBy: undefined });
    expect(item.tooltip).toContain("Last request: claude-sonnet-4-5 instead of copilot-gpt-5, $0.18");
    expect(scheduled.every((task) => task.delayMs > 0)).toBe(true);
  });
});

describe("the budget that stopped the last request", () => {
  it("is marked until a later request on the same session is answered, and kept through other failures", async () => {
    const { controller } = statusFor(new SwitchableSessions({ kind: "key", apiKey: "test-key-first" }));
    await controller.refresh();
    const blocked = { model: "m", answeredBy: undefined, answered: false, cost: undefined, blockedBy: "key" } as const;
    const marked = "Key budget: $1.00 of $10 (stopped your last request)";

    controller.recordRequest(blocked);
    expect(budgetDetails(controller.snapshot, controller.lastBlockedBy)).toEqual([marked]);
    controller.recordRequest({ model: "m", answeredBy: undefined, answered: true, cost: 0.1, blockedBy: undefined });
    expect(budgetDetails(controller.snapshot, controller.lastBlockedBy)).toEqual(["Key budget: $1.00 of $10"]);

    controller.recordRequest(blocked);
    controller.recordRequest({ model: "m", answeredBy: undefined, answered: false, cost: undefined, blockedBy: undefined });
    expect(budgetDetails(controller.snapshot, controller.lastBlockedBy)).toEqual([marked]);
  });

  it("is forgotten when the session changes", async () => {
    const sessions = new SwitchableSessions({ kind: "key", apiKey: "test-key-first" });
    const { controller } = statusFor(sessions);
    await controller.refresh();
    controller.recordRequest({ model: "m", answeredBy: undefined, answered: false, cost: undefined, blockedBy: "user" });
    sessions.current = { kind: "key", apiKey: "test-key-second" };
    await controller.refresh();
    expect(controller.lastBlockedBy).toBeUndefined();
  });
});

describe("an older status refresh that finishes late", () => {
  it("does not redraw the previous account as signed in after a sign-out", async () => {
    const gate = { open: (): void => undefined };
    const opened = new Promise<void>((resolve) => {
      gate.open = resolve;
    });
    const sessions = new SwitchableSessions({ kind: "key", apiKey: "test-key-first" });
    const signIns: number[] = [];
    const controller = new StatusController({
      fetch: async (input) => {
        await opened;
        const path = new URL(String(input)).pathname;
        return path === "/key/info"
          ? new Response(JSON.stringify({ info: { user_id: "u-1", spend: 1, max_budget: 10 } }))
          : new Response('{"detail":"Not Found"}', { status: 404 });
      },
      settings: { current: () => effectiveSettings({ kind: "absent" }, { gatewayUrl: ROOT, signIn: "key", connectCopilotSeat: true }, "/p") },
      sessions,
      log: { info: () => undefined, warn: () => undefined, error: () => undefined },
      onSignedIn: () => signIns.push(1),
      now: () => 0,
      schedule: () => ({ cancel: () => undefined }),
    });
    controllers.push(controller);
    const item = createdStatusBarItems.at(-1);
    const older = controller.refresh();
    await new Promise((resolve) => setTimeout(resolve, 0));
    sessions.current = undefined;
    await controller.refresh();
    expect(item?.text).toBe("LiteLLM: Sign in");
    gate.open();
    await older;
    expect(item?.text).toBe("LiteLLM: Sign in");
    expect(controller.snapshot).toBeUndefined();
  });

  it("treats a stored session of a mode the policy does not allow as signed out", async () => {
    const sessions = new SwitchableSessions({ kind: "key", apiKey: "test-key-old" });
    const lockedSettings = effectiveSettings(
      { kind: "loaded", policy: { gatewayUrl: ROOT, signIn: undefined, lockConnection: true, connectCopilotSeat: undefined, hideModelsOutsideGateway: undefined, organization: undefined }, warnings: [] },
      { gatewayUrl: undefined, signIn: "key", connectCopilotSeat: true },
      "/p",
    );
    const controller = new StatusController({
      fetch: async () => new Response("{}", { status: 404 }),
      settings: { current: () => lockedSettings },
      sessions,
      log: { info: () => undefined, warn: () => undefined, error: () => undefined },
      onSignedIn: () => undefined,
      now: () => 0,
      schedule: () => ({ cancel: () => undefined }),
    });
    controllers.push(controller);
    await controller.refresh();
    expect(createdStatusBarItems.at(-1)?.text).toBe("LiteLLM: Sign in");
  });
});
