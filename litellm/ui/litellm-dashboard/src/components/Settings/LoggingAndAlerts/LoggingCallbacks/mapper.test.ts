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
    { agent_change_proposed: saved },
    "REDACTED",
  );
  expect(general_settings.alert_to_webhook_url).toEqual({ agent_change_proposed: saved });
});
