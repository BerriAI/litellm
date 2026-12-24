export interface GroupedModels {
  wildcard: string[];
  regular: string[];
}

export const splitWildcardModels = (models: string[]): GroupedModels => {
  const wildcard: string[] = [];
  const regular: string[] = [];

  for (const model of models) {
    if (model.endsWith("/*")) {
      wildcard.push(model);
    } else {
      regular.push(model);
    }
  }

  return { wildcard, regular };
};

const matchesWildcardPattern = (value: string, pattern: string): boolean => {
  const parts = pattern.split("*");
  if (parts.length === 1) return value === pattern;
  if (!value.startsWith(parts[0])) return false;
  const last = parts[parts.length - 1];
  if (!value.endsWith(last) || value.length < parts[0].length + last.length) return false;
  let cursor = parts[0].length;
  const end = value.length - last.length;
  for (let i = 1; i < parts.length - 1; i++) {
    const part = parts[i];
    if (!part) continue;
    const found = value.indexOf(part, cursor);
    if (found === -1 || found + part.length > end) return false;
    cursor = found + part.length;
  }
  return true;
};

const matchesRouterWildcardPattern = (value: string, pattern: string): boolean => {
  const parts = pattern.split("*");
  if (!value.startsWith(parts[0])) return false;
  let cursor = parts[0].length;
  for (let i = 1; i < parts.length; i++) {
    const part = parts[i];
    if (!part) continue;
    const found = value.indexOf(part, cursor);
    if (found === -1) return false;
    cursor = found + part.length;
  }
  return true;
};

const REGEX_ESCAPED_CHARS = new Set("()[]{}?+-|^$\\.&~# \t\n\r\x0b\x0c");
const REGEX_COMPLEXITY_CHARS = new Set("*+?\\^$|()");

const patternSpecificity = (pattern: string): [number, number] => {
  let regexLength = 0;
  let complexity = 0;
  for (const ch of pattern) {
    if (ch === "*") {
      regexLength += 4;
      complexity += 3;
    } else if (REGEX_ESCAPED_CHARS.has(ch)) {
      regexLength += 2;
      complexity += 1 + (REGEX_COMPLEXITY_CHARS.has(ch) ? 1 : 0);
    } else {
      regexLength += 1;
    }
  }
  return [regexLength, complexity];
};

export const filterTeamModelsByOrganization = (
  allProxyModels: string[],
  organizationModels: string[],
  accessGroupMembers?: ReadonlyMap<string, ReadonlySet<string>>,
  deployedModelNames?: ReadonlySet<string>,
): string[] => {
  const directOrganizationModels = new Set(organizationModels);
  const allowedConcrete = new Set<string>();
  const directWildcardPatterns: string[] = [];
  const groupedWildcardPatterns = new Set<string>();

  for (const entry of organizationModels) {
    if (entry.includes("*")) {
      directWildcardPatterns.push(entry);
    } else {
      allowedConcrete.add(entry);
    }

    const members = accessGroupMembers?.get(entry);
    if (members) {
      for (const member of members) {
        if (member.includes("*")) {
          groupedWildcardPatterns.add(member);
        } else {
          allowedConcrete.add(member);
        }
      }
    }
  }

  const deployedWildcards = deployedModelNames
    ? Array.from(deployedModelNames)
        .filter((name) => name.includes("*"))
        .sort((a, b) => {
          const [lenA, compA] = patternSpecificity(a);
          const [lenB, compB] = patternSpecificity(b);
          return lenB - lenA || compB - compA;
        })
    : undefined;

  return allProxyModels.filter((model) => {
    if (model.includes("*")) {
      return directOrganizationModels.has(model);
    }
    if (allowedConcrete.has(model)) {
      return true;
    }
    if (directWildcardPatterns.some((pattern) => matchesWildcardPattern(model, pattern))) {
      return true;
    }
    if (deployedModelNames?.has(model)) {
      return false;
    }
    if (deployedWildcards) {
      const winningPattern = deployedWildcards.find((pattern) => matchesRouterWildcardPattern(model, pattern));
      return winningPattern !== undefined && groupedWildcardPatterns.has(winningPattern);
    }
    return Array.from(groupedWildcardPatterns).some((pattern) => matchesRouterWildcardPattern(model, pattern));
  });
};
