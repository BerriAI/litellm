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

const draftSchema = z.strictObject({
  perUser: z.string(),
  perTeam: z.string(),
  tools: z.array(z.strictObject({ name: z.string(), rpm: z.string() })),
});

export type ToolCallRateLimitsDraft = z.infer<typeof draftSchema>;

const parseJsonLimits = (raw: unknown): ParseResult => {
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

export const getToolCallRateLimitsDraft = (raw: unknown): ToolCallRateLimitsDraft => {
  const draft = draftSchema.safeParse(raw);
  if (draft.success) return draft.data;
  const parsed = parseJsonLimits(raw);
  const limits = parsed.kind === "ok" ? parsed.value : null;
  return {
    perUser: limits?.per_user_rpm?.toString() ?? "",
    perTeam: limits?.per_team_rpm?.toString() ?? "",
    tools: Object.entries(limits?.per_tool_rpm ?? {}).map(([name, limit]) => ({ name, rpm: limit.toString() })),
  };
};

export const parseToolCallRateLimits = (raw: unknown): ParseResult => {
  if (typeof raw === "string" || raw === undefined) return parseJsonLimits(raw);
  const draft = draftSchema.safeParse(raw);
  if (!draft.success) return { kind: "invalid" };
  const { perUser, perTeam, tools } = draft.data;
  const names = tools.map((tool) => tool.name.trim());
  if (names.some((name) => !name) || new Set(names).size !== names.length || tools.some((tool) => !tool.rpm.trim())) {
    return { kind: "invalid" };
  }
  const limits = {
    ...(perUser.trim() ? { per_user_rpm: Number(perUser) } : {}),
    ...(perTeam.trim() ? { per_team_rpm: Number(perTeam) } : {}),
    ...(tools.length
      ? { per_tool_rpm: Object.fromEntries(tools.map((tool) => [tool.name.trim(), Number(tool.rpm)])) }
      : {}),
  };
  const parsed = toolCallRateLimits.safeParse(limits);
  if (!parsed.success) return { kind: "invalid" };
  return { kind: "ok", value: Object.keys(limits).length ? parsed.data : null };
};
