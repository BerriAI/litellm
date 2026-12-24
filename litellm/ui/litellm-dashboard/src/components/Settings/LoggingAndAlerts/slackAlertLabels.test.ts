import { expect, it } from "vitest";

import { slackAlertKeys } from "./slackAlertLabels";

it("lists the agent change alerts only when the server offers them", () => {
  expect(slackAlertKeys(false).filter((key) => key.startsWith("agent_change_"))).toEqual([]);
  expect(slackAlertKeys(true)).toEqual(
    expect.arrayContaining([...slackAlertKeys(false), "agent_change_proposed", "agent_change_decided"]),
  );
});
