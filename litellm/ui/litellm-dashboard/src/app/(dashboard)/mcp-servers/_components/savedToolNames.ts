import { MCP_TOOL_PREFIX_SEPARATOR } from "./MCPToolsetTableColumns";

type Prefixes = readonly (string | null | undefined)[];

const bareNameReader = (listed: readonly string[], serverPrefixes: Prefixes) => {
  const listedNames = new Set(listed);
  const starts = serverPrefixes.flatMap((prefix) =>
    prefix ? [`${prefix.replaceAll(" ", "_")}${MCP_TOOL_PREFIX_SEPARATOR}`] : [],
  );
  return (name: string) =>
    listedNames.has(name)
      ? name
      : starts
          .filter((start) => name.startsWith(start))
          .map((start) => name.slice(start.length))
          .find((rest) => listedNames.has(rest)) ?? name;
};

/**
 * The gateway honors a saved tool name with or without the server's prefix. Saved names the server
 * lists under their bare name are returned bare, so a prefixed one shows and switches like the tool it is.
 */
export const bareSavedToolNames = (saved: readonly string[], listed: readonly string[], serverPrefixes: Prefixes) => [
  ...new Set(saved.map(bareNameReader(listed, serverPrefixes))),
];

/** The names to save for a selection of bare names: every kept tool stays spelled the way it was saved. */
export const savedSpellingsOf = (
  selected: readonly string[],
  saved: readonly string[],
  listed: readonly string[],
  serverPrefixes: Prefixes,
) => {
  const bare = bareNameReader(listed, serverPrefixes);
  const [chosen, known] = [new Set(selected), new Set(saved.map(bare))];
  return [...saved.filter((name) => chosen.has(bare(name))), ...selected.filter((name) => !known.has(name))];
};
