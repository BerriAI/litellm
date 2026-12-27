import { describe, expect, it } from "vitest";

import { slackToPayload, webhookText, type SavedSlackAlerting } from "./mapper";
import type { SlackWebhook } from "./types";

const savedWithOneWebhook: SavedSlackAlerting = {
  alertTypes: ["llm_exceptions"],
  webhooks: { llm_exceptions: "https://example.invalid/x" },
  catchAllWebhook: "",
  destinations: ["slack"],
  destinationsSetInConfig: false,
};

describe("slackToPayload", () => {
  it.each<[string, SlackWebhook]>([
    ["os.environ/HOOK_A, os.environ/HOOK_B", ["os.environ/HOOK_A", "os.environ/HOOK_B"]],
    ["https://example.invalid/a,", "https://example.invalid/a"],
    ["https://example.invalid/hook?channels=ops,dev", "https://example.invalid/hook?channels=ops,dev"],
    [
      "https://example.invalid/relay?targets=https://example.invalid/a,https://example.invalid/b",
      "https://example.invalid/relay?targets=https://example.invalid/a,https://example.invalid/b",
    ],
    [
      "https://example.invalid/a, https://example.invalid/b?thread=1,2",
      ["https://example.invalid/a", "https://example.invalid/b?thread=1,2"],
    ],
    [
      "https://example.invalid/a?thread=1, https://example.invalid/b",
      ["https://example.invalid/a?thread=1", "https://example.invalid/b"],
    ],
    [
      "https://example.invalid/a?thread=1 , https://example.invalid/b",
      ["https://example.invalid/a?thread=1", "https://example.invalid/b"],
    ],
  ])("saves the webhook text %s as %j", (typed, saved) => {
    expect(
      slackToPayload(
        { activeAlerts: ["llm_exceptions"], llm_exceptions: typed },
        ["llm_exceptions"],
        savedWithOneWebhook,
      ),
    ).toEqual({ general_settings: { alert_to_webhook_url: { llm_exceptions: saved } } });
  });

  it("leaves out a saved list typed back with commas and no spaces", () => {
    const saved = ["https://example.invalid/a", "https://example.invalid/b"];
    expect(
      slackToPayload({ activeAlerts: ["llm_exceptions"], llm_exceptions: saved.join(",") }, ["llm_exceptions"], {
        ...savedWithOneWebhook,
        webhooks: { llm_exceptions: saved },
      }),
    ).toEqual({ general_settings: {} });
  });

  it("saves a saved webhook whose trailing comma was removed", () => {
    expect(
      slackToPayload(
        { activeAlerts: ["llm_exceptions"], llm_exceptions: "https://example.invalid/trail" },
        ["llm_exceptions"],
        { ...savedWithOneWebhook, webhooks: { llm_exceptions: "https://example.invalid/trail," } },
      ),
    ).toEqual({ general_settings: { alert_to_webhook_url: { llm_exceptions: "https://example.invalid/trail" } } });
  });

  it("keeps every URL of a saved list whose first URL has a query string when that row is edited", () => {
    const saved = ["https://example.invalid/a?thread=1", "https://example.invalid/b"];
    const { general_settings } = slackToPayload(
      { activeAlerts: ["llm_exceptions"], llm_exceptions: `${webhookText(saved)}, https://example.invalid/c` },
      ["llm_exceptions"],
      { ...savedWithOneWebhook, webhooks: { llm_exceptions: saved } },
    );
    expect(general_settings.alert_to_webhook_url).toEqual({ llm_exceptions: [...saved, "https://example.invalid/c"] });
  });
});

describe("webhookText", () => {
  it.each<[unknown, string]>([
    [5, ""],
    [{ url: "https://example.invalid/a" }, ""],
    [["https://example.invalid/a", 5], "https://example.invalid/a"],
    [
      ["https://example.invalid/a?thread=1", "https://example.invalid/b"],
      "https://example.invalid/a?thread=1, https://example.invalid/b",
    ],
  ])("shows the saved webhook %j as %j", (saved, shown) => {
    expect(webhookText(saved)).toBe(shown);
  });
});

describe("slackToPayload with agent change alerts", () => {
  const agentChangeRows = ["agent_change_proposed", "agent_change_decided"] as const;
  const savedWith = (webhooks: SavedSlackAlerting["webhooks"], catchAllWebhook: string): SavedSlackAlerting => ({
    alertTypes: [],
    webhooks,
    catchAllWebhook,
    destinations: ["slack"],
    destinationsSetInConfig: false,
  });

  it("leaves an untouched agent change webhook as stored or unset", () => {
    const stored = ["https://example.invalid/one", "https://example.invalid/two"];
    expect(
      slackToPayload(
        { activeAlerts: [], agent_change_proposed: stored.join(", "), agent_change_decided: "inherited" },
        agentChangeRows,
        savedWith({ agent_change_proposed: stored }, "inherited"),
      ),
    ).toEqual({ general_settings: {} });
  });

  it("sends an edited agent change webhook, including a cleared one", () => {
    const { general_settings } = slackToPayload(
      { activeAlerts: [], agent_change_proposed: "", agent_change_decided: "https://example.invalid/new" },
      agentChangeRows,
      savedWith({ agent_change_proposed: "https://example.invalid/old" }, ""),
    );
    expect(general_settings.alert_to_webhook_url).toEqual({
      agent_change_proposed: "",
      agent_change_decided: "https://example.invalid/new",
    });
  });

  it("sends back what is stored for an agent change alert whose row is hidden", () => {
    const { general_settings } = slackToPayload(
      { activeAlerts: [] },
      ["llm_exceptions"],
      savedWith(
        { agent_change_proposed: "https://example.invalid/kept", llm_exceptions: "https://example.invalid/old" },
        "",
      ),
    );
    expect(general_settings.alert_to_webhook_url).toEqual({
      agent_change_proposed: "https://example.invalid/kept",
      llm_exceptions: "",
    });
  });
});
