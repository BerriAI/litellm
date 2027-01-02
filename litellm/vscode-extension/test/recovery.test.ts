import { describe, expect, it } from "vitest";
import type { FailureNotice } from "../src/failures";
import { Commands } from "../src/ids";
import { LIVELINESS_PATH, pickModel, retryGateway, type RecoveryDeps } from "../src/recovery";

const ROOT = "https://litellm.example.com";

interface Recorded {
  readonly deps: RecoveryDeps;
  readonly steps: string[];
  readonly errors: FailureNotice[];
  readonly probes: { readonly url: string; readonly authorization: string | null }[];
}

const recorded = (answer: () => Promise<Response>): Recorded => {
  const steps: string[] = [];
  const errors: FailureNotice[] = [];
  const probes: { url: string; authorization: string | null }[] = [];
  return {
    steps,
    errors,
    probes,
    deps: {
      fetch: async (input, init) => {
        probes.push({ url: String(input), authorization: new Headers(init?.headers).get("authorization") });
        return answer();
      },
      refreshModels: () => steps.push("refresh"),
      execute: async (command) => steps.push(command),
      notifier: { error: (notice) => errors.push(notice), warning: () => undefined },
    },
  };
};

describe("pickModel", () => {
  it("refreshes the model list before it opens the picker, so a denied model is gone", async () => {
    const { deps, steps } = recorded(async () => new Response("{}"));
    await pickModel(deps);
    expect(steps).toEqual(["refresh", Commands.openModelPicker]);
    expect(Commands.openModelPicker).toBe("workbench.action.chat.openModelPicker");
  });
});

describe("retryGateway", () => {
  it("leaves the model list alone and says so again while the gateway is still down", async () => {
    const { deps, steps, errors, probes } = recorded(() => Promise.reject(new TypeError("fetch failed", { cause: { code: "ENOTFOUND" } })));
    expect(await retryGateway(deps, ROOT)).toBe(false);
    expect(steps).toEqual([]);
    expect(errors).toEqual([
      {
        message: `Could not reach ${ROOT}. Check your VPN. The request was not sent anywhere else`,
        action: { label: "Try again", command: Commands.retryGateway, args: [ROOT] },
      },
    ]);
    expect(probes).toEqual([{ url: `${ROOT}${LIVELINESS_PATH}`, authorization: null }]);
  });

  it("refreshes the model list once the gateway answers, whatever its status", async () => {
    const healthy = recorded(async () => new Response('"I\'m alive!"'));
    expect(await retryGateway(healthy.deps, ROOT)).toBe(true);
    expect(healthy.steps).toEqual(["refresh"]);
    const protectedHealth = recorded(async () => new Response('{"detail":"Unauthorized"}', { status: 401 }));
    expect(await retryGateway(protectedHealth.deps, ROOT)).toBe(true);
    expect(protectedHealth.errors).toEqual([]);
  });
});
