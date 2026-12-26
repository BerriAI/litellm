import { MCP_TOOL_PREFIX_SEPARATOR } from "./MCPToolsetTableColumns";

/**
 * The gateway honors a saved tool name with or without the server's prefix. Saved names the server
 * lists under their bare name are returned bare, so a prefixed one shows and switches like the tool it is.
 */
export const bareSavedToolNames = (
  saved: readonly string[],
  listed: readonly string[],
  serverPrefixes: readonly (string | null | undefined)[],
): string[] => {
  const listedNames = new Set(listed);
  const starts = serverPrefixes.flatMap((prefix) =>
    prefix ? [`${prefix.replaceAll(" ", "_")}${MCP_TOOL_PREFIX_SEPARATOR}`] : [],
  );
  const bare = (name: string) =>
    listedNames.has(name)
      ? name
      : starts
          .filter((start) => name.startsWith(start))
          .map((start) => name.slice(start.length))
          .find((rest) => listedNames.has(rest)) ?? name;
  return [...new Set(saved.map(bare))];
};
