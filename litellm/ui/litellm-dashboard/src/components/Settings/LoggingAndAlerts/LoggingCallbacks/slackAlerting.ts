import { getCallbacksCall, setCallbacksCall } from "@/components/networking";

import { slackToPayload, type SavedSlackAlerting } from "./mapper";
import type { AlertType, SlackFormValues } from "./schema";

type Session = { accessToken: string; userID: string; userRole: string };

export const saveSlackAlerting = async (
  { accessToken, userID, userRole }: Session,
  values: SlackFormValues,
  rows: readonly AlertType[],
  saved: Omit<SavedSlackAlerting, "destinations">,
) => {
  const currentConfig = await getCallbacksCall(accessToken, userID, userRole);
  const destinations: string[] = currentConfig.active_alerting_destinations ?? [];
  const payload = slackToPayload(values, rows, { ...saved, destinations });
  if (Object.keys(payload.general_settings).length > 0) {
    await setCallbacksCall(accessToken, payload);
  }
  return payload;
};
