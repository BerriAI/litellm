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
  ])("saves the webhook text %s as %j", (typed, saved) => {
    expect(
      slackToPayload(
        { activeAlerts: ["llm_exceptions"], llm_exceptions: typed },
        ["llm_exceptions"],
        savedWithOneWebhook,
      ),
    ).toEqual({ general_settings: { alert_to_webhook_url: { llm_exceptions: saved } } });
  });
});

describe("webhookText", () => {
  it.each<[unknown, string]>([
    [5, ""],
    [{ url: "https://example.invalid/a" }, ""],
    [["https://example.invalid/a", 5], "https://example.invalid/a"],
  ])("shows the saved webhook %j as %j", (saved, shown) => {
    expect(webhookText(saved)).toBe(shown);
  });
});
