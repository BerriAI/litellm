import { DEFAULT_PROXY_ADMIN_USER_ID } from "@/utils/sentinels";
import type { KeyResponse } from "../key_team_helpers/key_list";

export type OwnerKind = "user" | "service_account" | "unassigned";

export interface OwnerKeyGroup {
  id: string;
  kind: OwnerKind;
  displayName: string;
  secondaryLabel: string | null;
  userId: string | null;
  keys: KeyResponse[];
  keyCount: number;
  totalSpend: number;
  spendShare: number;
}

export type OwnerRollupSortField = "owner" | "spend";

export interface OwnerRollupSort {
  field: OwnerRollupSortField;
  desc: boolean;
}

export interface OwnerRollupLabels {
  unassigned: string;
  defaultProxyAdmin: string;
}

interface ResolvedOwner {
  id: string;
  kind: OwnerKind;
  displayName: string;
  secondaryLabel: string | null;
  userId: string | null;
  searchableTerms: string[];
}

const DEFAULT_LABELS: OwnerRollupLabels = {
  unassigned: "Unassigned",
  defaultProxyAdmin: "Default Proxy Admin",
};

const safeSpend = (value: number | null | undefined): number =>
  typeof value === "number" && Number.isFinite(value) ? value : 0;

const readServiceAccountId = (metadata: KeyResponse["metadata"] | null | undefined): string => {
  if (!metadata || typeof metadata !== "object") return "";
  const raw = metadata.service_account_id;
  return typeof raw === "string" ? raw.trim() : "";
};

export const resolveKeyOwner = (
  key: KeyResponse,
  labels: OwnerRollupLabels = DEFAULT_LABELS,
): ResolvedOwner => {
  const userId = key.user_id?.trim() ?? "";
  if (userId) {
    const userAlias = key.user?.user_alias?.trim() || null;
    const userEmail = (key.user?.user_email ?? key.user_email)?.trim() || null;
    const isDefaultAdmin = userId === DEFAULT_PROXY_ADMIN_USER_ID && !userAlias && !userEmail;
    const displayName = isDefaultAdmin ? labels.defaultProxyAdmin : userAlias || userEmail || userId;
    const secondaryLabel = userEmail && userEmail !== displayName ? userEmail : null;
    const searchableTerms = [displayName, secondaryLabel, userAlias, userEmail, userId]
      .filter((term): term is string => Boolean(term))
      .map((term) => term.toLowerCase());

    return {
      id: `user:${userId}`,
      kind: "user",
      displayName,
      secondaryLabel,
      userId,
      searchableTerms,
    };
  }

  const serviceAccountId = readServiceAccountId(key.metadata);
  if (serviceAccountId) {
    return {
      id: `service:${serviceAccountId}`,
      kind: "service_account",
      displayName: serviceAccountId,
      secondaryLabel: null,
      userId: null,
      searchableTerms: [serviceAccountId.toLowerCase()],
    };
  }

  return {
    id: "unassigned",
    kind: "unassigned",
    displayName: labels.unassigned,
    secondaryLabel: null,
    userId: null,
    searchableTerms: [labels.unassigned.toLowerCase()],
  };
};

const mergeOwnerMetadata = (existing: { owner: ResolvedOwner; keys: KeyResponse[] }, incoming: ResolvedOwner) => {
  const existingUsesRawId = existing.owner.kind === "user" && existing.owner.displayName === existing.owner.userId;
  if (existingUsesRawId && incoming.displayName !== incoming.userId) {
    existing.owner = incoming;
    return;
  }
  for (const term of incoming.searchableTerms) {
    if (!existing.owner.searchableTerms.includes(term)) {
      existing.owner.searchableTerms.push(term);
    }
  }
};

const keyDisplayLabel = (key: KeyResponse): string => {
  if (key.key_alias) return key.key_alias;
  if (key.key_name) return key.key_name;
  return key.token || "";
};

const keyMatchesQuery = (key: KeyResponse, lowerQuery: string): boolean => {
  const candidates = [key.key_alias, key.key_name, key.token, key.token_id];
  return candidates.some((candidate) => typeof candidate === "string" && candidate.toLowerCase().includes(lowerQuery));
};

const compareKeysBySpend = (a: KeyResponse, b: KeyResponse): number => {
  const spendDiff = safeSpend(b.spend) - safeSpend(a.spend);
  if (spendDiff !== 0) return spendDiff;
  return keyDisplayLabel(a).localeCompare(keyDisplayLabel(b));
};

export const rollupKeysByOwner = (
  keys: readonly KeyResponse[],
  options: {
    searchQuery?: string;
    sort?: OwnerRollupSort;
    labels?: OwnerRollupLabels;
  } = {},
): OwnerKeyGroup[] => {
  const labels = options.labels ?? DEFAULT_LABELS;
  const sort: OwnerRollupSort = options.sort ?? { field: "spend", desc: true };
  const lowerQuery = (options.searchQuery ?? "").trim().toLowerCase();

  const buckets = new Map<string, { owner: ResolvedOwner; keys: KeyResponse[] }>();

  for (const key of keys) {
    const owner = resolveKeyOwner(key, labels);
    const existing = buckets.get(owner.id);
    if (existing) {
      existing.keys.push(key);
      mergeOwnerMetadata(existing, owner);
    } else {
      buckets.set(owner.id, { owner, keys: [key] });
    }
  }

  const filtered: Array<{ owner: ResolvedOwner; keys: KeyResponse[]; totalSpend: number }> = [];

  for (const { owner, keys: ownerKeys } of buckets.values()) {
    const ownerMatches = !lowerQuery || owner.searchableTerms.some((term) => term.includes(lowerQuery));
    const matchedKeys = ownerMatches ? ownerKeys : ownerKeys.filter((key) => keyMatchesQuery(key, lowerQuery));
    if (matchedKeys.length === 0) continue;

    const sortedKeys = [...matchedKeys].sort(compareKeysBySpend);
    const totalSpend = sortedKeys.reduce((sum, key) => sum + safeSpend(key.spend), 0);
    filtered.push({ owner, keys: sortedKeys, totalSpend });
  }

  const grandTotalSpend = filtered.reduce((sum, entry) => sum + Math.max(0, entry.totalSpend), 0);

  const groups: OwnerKeyGroup[] = filtered.map(({ owner, keys: ownerKeys, totalSpend }) => ({
    id: owner.id,
    kind: owner.kind,
    displayName: owner.displayName,
    secondaryLabel: owner.secondaryLabel,
    userId: owner.userId,
    keys: ownerKeys,
    keyCount: ownerKeys.length,
    totalSpend,
    spendShare: grandTotalSpend > 0 ? Math.max(0, totalSpend) / grandTotalSpend : 0,
  }));

  groups.sort((a, b) => {
    if (sort.field === "owner") {
      const nameDiff = a.displayName.localeCompare(b.displayName);
      if (nameDiff !== 0) return sort.desc ? -nameDiff : nameDiff;
      return b.totalSpend - a.totalSpend;
    }

    const spendDiff = sort.desc ? b.totalSpend - a.totalSpend : a.totalSpend - b.totalSpend;
    if (spendDiff !== 0) return spendDiff;
    if (a.kind === "unassigned" && b.kind !== "unassigned") return 1;
    if (b.kind === "unassigned" && a.kind !== "unassigned") return -1;
    const countDiff = b.keyCount - a.keyCount;
    if (countDiff !== 0) return countDiff;
    return a.displayName.localeCompare(b.displayName);
  });

  return groups;
};
