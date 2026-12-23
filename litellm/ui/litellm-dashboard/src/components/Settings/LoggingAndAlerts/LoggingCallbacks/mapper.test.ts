import { expect, it } from "vitest";

import { slackToPayload } from "./mapper";

const keys = ["agent_change_proposed" as const, "agent_change_decided" as const];

it("leaves an untouched agent change webhook as stored or unset", () => {
  const stored = ["https://example.invalid/one", "https://example.invalid/two"];
  const { general_settings } = slackToPayload(
    { activeAlerts: [], agent_change_proposed: stored.join(","), agent_change_decided: "inherited" },
    keys,
    [],
    { saved: { agent_change_proposed: stored }, fallback: "inherited" },
  );
  expect(general_settings.alert_to_webhook_url).toEqual({ agent_change_proposed: stored });
});

it("sends an edited agent change webhook, including a cleared one", () => {
  const { general_settings } = slackToPayload(
    { activeAlerts: [], agent_change_proposed: "", agent_change_decided: "https://example.invalid/new" },
    keys,
    [],
    { saved: { agent_change_proposed: "https://example.invalid/old" }, fallback: null },
  );
  expect(general_settings.alert_to_webhook_url).toEqual({
    agent_change_proposed: "",
    agent_change_decided: "https://example.invalid/new",
  });
});

it("sends back what is stored for an agent change alert whose row is hidden", () => {
  const { general_settings } = slackToPayload({ activeAlerts: [] }, ["llm_exceptions"], [], {
    saved: { agent_change_proposed: "https://example.invalid/kept", llm_exceptions: "https://example.invalid/old" },
  });
  expect(general_settings.alert_to_webhook_url).toEqual({
    agent_change_proposed: "https://example.invalid/kept",
    llm_exceptions: "",
  });
});
