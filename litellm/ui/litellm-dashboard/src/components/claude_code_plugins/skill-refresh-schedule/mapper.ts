import type { z } from "zod";
import type { components } from "@/lib/http/schema";
import type { refreshScheduleSchema } from "./schema";

type RefreshSchedule = components["schemas"]["SkillHubRefreshSchedule"];

const DEFAULT_HOURS = 6;

export const initialRefreshScheduleValues: z.output<typeof refreshScheduleSchema> = { typedHours: null };

export const toDisplayedHours = (typedHours: string | null, schedule: RefreshSchedule | undefined): string =>
  typedHours ?? String(schedule?.interval_hours ?? DEFAULT_HOURS);
