import { z } from "zod";
import i18n from "@/i18n/i18n";
import type { MCPServer } from "../mcp_tools/types";

export const mcpRateLimitRowsSchema = z
  .array(z.object({ id: z.string(), server: z.string().nullable(), rpm: z.number().nullable() }))
  .refine(
    (rows) =>
      rows.every(({ server, rpm }) => {
        const hasServer = server !== null && server.trim().length > 0;
        const hasValidRpm = rpm !== null && Number.isSafeInteger(rpm) && rpm >= 0;
        return hasServer && hasValidRpm;
      }) && new Set(rows.map(({ server }) => server)).size === rows.length,
    { error: () => i18n.t("mcpRateLimits.invalid") },
  );

export type McpRateLimitRow = z.infer<typeof mcpRateLimitRowsSchema>[number];

export const mcpLimitsToRows = (raw: unknown): McpRateLimitRow[] => {
  const parsed = z.record(z.string(), z.number()).safeParse(raw);
  return parsed.success ? Object.entries(parsed.data).map(([server, rpm]) => ({ id: server, server, rpm })) : [];
};

export const mcpRowsToLimits = (raw: unknown): Record<string, number> =>
  Object.fromEntries(
    mcpRateLimitRowsSchema
      .parse(raw ?? [])
      .flatMap(({ server, rpm }) => (server !== null && rpm !== null ? [[server, rpm]] : [])),
  );

export const sameMcpLimits = (left: Record<string, number>, right: Record<string, number>): boolean =>
  Object.keys(left).length === Object.keys(right).length &&
  Object.entries(left).every(([server, rpm]) => right[server] === rpm);

export const mcpRateLimitOptions = (servers: readonly Pick<MCPServer, "server_name" | "alias">[]) =>
  servers
    .flatMap((server) => {
      const name = server.alias || server.server_name;
      return name ? [{ label: server.server_name || name, value: name, sublabel: server.alias || undefined }] : [];
    })
    .filter((option, index, options) => options.findIndex((other) => other.value === option.value) === index);
