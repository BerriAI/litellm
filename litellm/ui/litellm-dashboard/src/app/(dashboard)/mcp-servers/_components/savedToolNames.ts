import { MCP_TOOL_PREFIX_SEPARATOR } from "./MCPToolsetTableColumns";

type Prefixes = readonly (string | null | undefined)[];

/** Every way the gateway reads a listed tool's name: bare, then behind each of the server's prefixes. */
const spellingsReader = (serverPrefixes: Prefixes) => {
  const starts = serverPrefixes.flatMap((prefix) =>
    prefix ? [`${prefix.replaceAll(" ", "_")}${MCP_TOOL_PREFIX_SEPARATOR}`] : [],
  );
  return (tool: string) => [tool, ...starts.map((start) => `${start}${tool}`)];
};

/** The listed tools a saved name switches on. One name can switch on two, such as `search` and `ocean-search`. */
const switchedOnReader = (listed: readonly string[], serverPrefixes: Prefixes) => {
  const spellingsOf = spellingsReader(serverPrefixes);
  const tools = new Map<string, string[]>();
  for (const tool of listed) {
    for (const spelling of spellingsOf(tool)) tools.set(spelling, [...(tools.get(spelling) ?? []), tool]);
  }
  return (name: string) => tools.get(name) ?? [];
};

/**
 * The gateway honors a saved tool name with or without the server's prefix. Each saved name is returned as
 * the listed tools it switches on, so a prefixed one shows and switches like the tools it stands for.
 */
export const bareSavedToolNames = (saved: readonly string[], listed: readonly string[], serverPrefixes: Prefixes) => {
  const switchedOn = switchedOnReader(listed, serverPrefixes);
  return [...new Set(saved.flatMap((name) => (switchedOn(name).length ? switchedOn(name) : [name])))];
};

/**
 * The names to save for a selection of bare names. A saved name is kept, spelled the way it was saved, while
 * every tool it switches on is still selected, and a newly selected tool gets a spelling that switches on
 * nothing outside the selection.
 */
export const savedSpellingsOf = (
  selected: readonly string[],
  saved: readonly string[],
  listed: readonly string[],
  serverPrefixes: Prefixes,
) => {
  const [switchedOn, spellingsOf, chosen] = [
    switchedOnReader(listed, serverPrefixes),
    spellingsReader(serverPrefixes),
    new Set(selected),
  ];
  const staysInside = (name: string) => switchedOn(name).every((tool) => chosen.has(tool));
  const kept = saved.filter((name) => (switchedOn(name).length ? staysInside(name) : chosen.has(name)));
  const covered = new Set(kept.flatMap((name) => [name, ...switchedOn(name)]));
  const added = selected
    .filter((name) => !covered.has(name))
    .map((name) => spellingsOf(name).find(staysInside) ?? name);
  return [...kept, ...added];
};
