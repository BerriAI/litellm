import { expect, it } from "vitest";
import { slackToPayload } from "./mapper";

it("keeps multiple agent alert destinations and leaves inherited webhooks unset", () => {
  const saved = ["https://example.com/one", "https://example.com/two"];
  const { general_settings } = slackToPayload(
    {
      activeAlerts: ["agent_change_proposed"],
      agent_change_proposed: saved.join(","),
      agent_change_decided: "REDACTED",
    },
    ["agent_change_proposed", "agent_change_decided"],
    { saved: { agent_change_proposed: saved }, fallback: "REDACTED", previousAlerts: ["agent_change_proposed"] },
  );
  expect(general_settings.alert_to_webhook_url).toEqual({ agent_change_proposed: saved });
});

it("leaves inherited alerts unset after a switch is turned off and back on", () => {
  const { general_settings } = slackToPayload(
    { activeAlerts: ["llm_too_slow", "llm_exceptions"] },
    ["llm_exceptions", "llm_too_slow"],
    { previousAlerts: ["llm_exceptions", "llm_too_slow"] },
  );
  expect(general_settings).not.toHaveProperty("alert_types");
});
