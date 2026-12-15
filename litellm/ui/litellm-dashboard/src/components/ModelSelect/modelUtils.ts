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

export const filterTeamModelsByOrganization = (
  allProxyModels: string[],
  organizationModels: string[],
  accessGroupMembers?: ReadonlyMap<string, ReadonlySet<string>>,
): string[] => {
  const directOrganizationModels = new Set(organizationModels);
  const allowedConcrete = new Set<string>();
  const wildcardPatterns: string[] = [];

  const addAllowedEntry = (entry: string) => {
    if (entry.includes("*")) {
      wildcardPatterns.push(entry);
    } else {
      allowedConcrete.add(entry);
    }
  };

  for (const entry of organizationModels) {
    addAllowedEntry(entry);
    const members = accessGroupMembers?.get(entry);
    if (members) {
      for (const member of members) {
        addAllowedEntry(member);
      }
    }
  }

  return allProxyModels.filter((model) => {
    if (model.includes("*")) {
      return directOrganizationModels.has(model);
    }
    return allowedConcrete.has(model) || wildcardPatterns.some((pattern) => matchesWildcardPattern(model, pattern));
  });
};
