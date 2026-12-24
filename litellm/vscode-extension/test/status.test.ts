import { afterEach, describe, expect, it } from "vitest";
import { ContextKeys } from "../src/ids";
import { effectiveSettings } from "../src/policy";
import type { CredentialLookup, StoredSession } from "../src/session";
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

  async endSession(): Promise<void> {
    this.current = undefined;
  }
}

const controllers: StatusController[] = [];

afterEach(() => {
  controllers.splice(0).forEach((controller) => controller.dispose());
  executedCommands.splice(0);
});

const statusFor = (sessions: SwitchableSessions): { readonly controller: StatusController; readonly item: MockStatusBarItem; readonly signIns: number[] } => {
  const signIns: number[] = [];
  const controller = new StatusController({
    fetch: async () => new Response('{"detail":"Not Found"}', { status: 404 }),
    settings: { current: () => effectiveSettings({ kind: "absent" }, { gatewayUrl: ROOT, signIn: "key", connectCopilotSeat: true }) },
    sessions,
    log: { info: () => undefined, warn: () => undefined, error: () => undefined },
    onSignedIn: () => signIns.push(1),
  });
  controllers.push(controller);
  const item = createdStatusBarItems.at(-1);
  if (item === undefined) {
    throw new Error("no status bar item");
  }
  return { controller, item, signIns };
};

const answered = { model: "claude-sonnet-5-6", answeredBy: undefined, answered: true, cost: 0.5 } as const;

describe("StatusController", () => {
  it("drops the last request's cost when the session ends and does not bring it back for the next sign-in", async () => {
    const sessions = new SwitchableSessions({ kind: "key", apiKey: "sk-first" });
    const { controller, item } = statusFor(sessions);
    await controller.refresh();
    controller.recordRequest(answered);
    await controller.refresh();
    expect(item.tooltip).toContain("Last request: claude-sonnet-5-6, $0.50");

    sessions.current = undefined;
    await controller.refresh();
    expect(item.text).toBe("LiteLLM: Sign in");

    sessions.current = { kind: "key", apiKey: "sk-second" };
    await controller.refresh();
    expect(item.text).toBe("LiteLLM");
    expect(item.tooltip).not.toContain("Last request");
  });

  it("drops the last request when another sign-in replaced the session without a sign-out in between", async () => {
    const sessions = new SwitchableSessions({ kind: "key", apiKey: "sk-first" });
    const { controller, item } = statusFor(sessions);
    await controller.refresh();
    controller.recordRequest(answered);
    sessions.current = { kind: "key", apiKey: "sk-replacement" };
    await controller.refresh();
    expect(item.tooltip).not.toContain("Last request");
  });

  it("keeps the signed-in context key current and asks for a model refresh only when someone signs in", async () => {
    const sessions = new SwitchableSessions({ kind: "key", apiKey: "sk-first" });
    const { controller, signIns } = statusFor(sessions);
    await controller.refresh();
    sessions.current = undefined;
    await controller.refresh();
    expect(signIns).toEqual([]);
    sessions.current = { kind: "key", apiKey: "sk-second" };
    await controller.refresh();
    expect(signIns).toEqual([1]);
    const signedInValues = executedCommands.filter((args) => args[0] === "setContext" && args[1] === ContextKeys.signedIn).map((args) => args[2]);
    expect(signedInValues).toEqual([true, false, true]);
  });
});
