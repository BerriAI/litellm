import { z } from "zod";

const rpm = z.number().int().min(0).max(2_147_483_647);
const toolCallRateLimits = z
  .strictObject({
    per_tool_rpm: z.record(z.string(), rpm).nullish(),
    per_user_rpm: rpm.nullish(),
    per_team_rpm: rpm.nullish(),
  })
  .nullable();

type ParseResult = { kind: "ok"; value: z.infer<typeof toolCallRateLimits> | undefined } | { kind: "invalid" };

export const parseToolCallRateLimits = (raw: unknown): ParseResult => {
  if (raw === undefined) return { kind: "ok", value: undefined };
  if (typeof raw !== "string") return { kind: "invalid" };
  if (!raw.trim()) return { kind: "ok", value: null };
  try {
    const value = toolCallRateLimits.safeParse(JSON.parse(raw));
    return value.success ? { kind: "ok", value: value.data } : { kind: "invalid" };
  } catch {
    return { kind: "invalid" };
  }
};
