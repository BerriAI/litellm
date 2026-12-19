export type KeyModelAliases = Record<string, string>;

export const storedKeyAliases = (aliases: unknown): KeyModelAliases => {
  if (aliases === null || typeof aliases !== "object" || Array.isArray(aliases)) return {};
  return Object.fromEntries(
    Object.entries(aliases).filter((entry): entry is [string, string] => typeof entry[1] === "string"),
  );
};

const aliasSignature = (aliases: KeyModelAliases): string =>
  JSON.stringify(Object.entries(aliases).sort(([left], [right]) => left.localeCompare(right)));

export const keyAliasesUpdate = (edited: KeyModelAliases, stored: KeyModelAliases): KeyModelAliases | undefined =>
  aliasSignature(edited) === aliasSignature(stored) ? undefined : edited;
