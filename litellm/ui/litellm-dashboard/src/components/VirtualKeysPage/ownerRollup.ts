import type { KeyResponse } from "../key_team_helpers/key_list";

export type KeyOwnerType = "user" | "service_account" | "unassigned";

export interface OwnerKeyGroup {
  id: string;
  ownerType: KeyOwnerType;
  ownerId: string | null;
  label: string;
  userAlias: string | null;
  userEmail: string | null;
  keys: KeyResponse[];
  keyCount: number;
  totalSpend: number;
  totalLifetimeSpend: number;
  spendShare: number;
}

interface ResolvedOwner {
  id: string;
  ownerType: KeyOwnerType;
  ownerId: string | null;
  label: string;
  userAlias: string | null;
  userEmail: string | null;
}

const nonEmpty = (value: unknown): string | null => {
  if (typeof value !== "string") return null;
  const trimmed = value.trim();
  return trimmed.length > 0 ? trimmed : null;
};

const safeSpend = (value: number | null | undefined): number =>
  typeof value === "number" && Number.isFinite(value) && value > 0 ? value : 0;

export function resolveKeyOwner(key: KeyResponse, unassignedLabel = "Unassigned"): ResolvedOwner {
  const userId = nonEmpty(key.user_id);
  if (userId) {
    const userAlias = nonEmpty(key.user?.user_alias);
    const userEmail = nonEmpty(key.user?.user_email) ?? nonEmpty(key.user_email);
    return {
      id: `user:${userId}`,
      ownerType: "user",
      ownerId: userId,
      label: userAlias ?? userEmail ?? userId,
      userAlias,
      userEmail,
    };
  }

  const serviceAccountId = nonEmpty(key.metadata?.service_account_id);
  if (serviceAccountId) {
    return {
      id: `service_account:${serviceAccountId}`,
      ownerType: "service_account",
      ownerId: serviceAccountId,
      label: serviceAccountId,
      userAlias: null,
      userEmail: null,
    };
  }

  return {
    id: "unassigned",
    ownerType: "unassigned",
    ownerId: null,
    label: unassignedLabel,
    userAlias: null,
    userEmail: null,
  };
}

const compareKeysBySpend = (a: KeyResponse, b: KeyResponse): number => {
  const spendDiff = safeSpend(b.spend) - safeSpend(a.spend);
  if (spendDiff !== 0) return spendDiff;
  const aLabel = a.key_alias || a.key_name || a.token;
  const bLabel = b.key_alias || b.key_name || b.token;
  return (aLabel ?? "").localeCompare(bLabel ?? "");
};

const compareOwnerGroups = (a: OwnerKeyGroup, b: OwnerKeyGroup): number => {
  const spendDiff = b.totalSpend - a.totalSpend;
  if (spendDiff !== 0) return spendDiff;
  const countDiff = b.keyCount - a.keyCount;
  if (countDiff !== 0) return countDiff;
  return a.label.localeCompare(b.label);
};

export function groupKeysByOwner(keys: readonly KeyResponse[], unassignedLabel = "Unassigned"): OwnerKeyGroup[] {
  const buckets = new Map<string, OwnerKeyGroup>();

  for (const key of keys) {
    const owner = resolveKeyOwner(key, unassignedLabel);
    const spend = safeSpend(key.spend);
    const lifetimeSpend = safeSpend(key.total_spend);
    const existing = buckets.get(owner.id);

    if (existing) {
      existing.keys.push(key);
      existing.keyCount += 1;
      existing.totalSpend += spend;
      existing.totalLifetimeSpend += lifetimeSpend;
      if (!existing.userAlias && owner.userAlias) {
        existing.userAlias = owner.userAlias;
        existing.label = owner.userAlias;
      } else if (!existing.userEmail && owner.userEmail) {
        existing.userEmail = owner.userEmail;
        if (!existing.userAlias) {
          existing.label = owner.userEmail;
        }
      }
    } else {
      const nextGroup: OwnerKeyGroup = {
        ...owner,
        keys: [key],
        keyCount: 1,
        totalSpend: spend,
        totalLifetimeSpend: lifetimeSpend,
        spendShare: 0,
      };
      buckets.set(owner.id, nextGroup);
    }
  }

  const groups = Array.from(buckets.values());
  const grandTotalSpend = groups.reduce((sum, group) => sum + group.totalSpend, 0);

  for (const group of groups) {
    group.keys.sort(compareKeysBySpend);
    group.spendShare = grandTotalSpend > 0 ? Math.min(1, Math.max(0, group.totalSpend / grandTotalSpend)) : 0;
  }

  groups.sort(compareOwnerGroups);
  return groups;
}
