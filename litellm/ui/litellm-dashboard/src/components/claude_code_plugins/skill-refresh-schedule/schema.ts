import { z } from "zod";

const MAX_HOURS = 168;

export const parseRefreshHours = (value: string): number | null => {
  const hours = Number(value);
  return /^\d+$/.test(value.trim()) && hours >= 1 && hours <= MAX_HOURS ? hours : null;
};

export const refreshScheduleSchema = z.object({
  typedHours: z
    .string()
    .refine((value) => parseRefreshHours(value) !== null)
    .nullable(),
});
