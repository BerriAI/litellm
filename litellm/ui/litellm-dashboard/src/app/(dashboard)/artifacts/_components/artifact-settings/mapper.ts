import type { ArtifactDomains } from "../../api";
import { dataOrigin, isDomain } from "../../domains";
import type { ArtifactSettingsValues, DomainDraft, DomainKind } from "./schema";

export const domainFields = [
  { kind: "links", name: "allowed_link_domains" },
  { kind: "images", name: "allowed_image_domains" },
  { kind: "data", name: "allowed_data_origins" },
] as const;

function draft(domains: string[]): DomainDraft {
  if (domains[0] === "*") return { mode: "any", text: "" };
  return { mode: domains.length ? "specific" : "off", text: domains.join("\n") };
}

export function parseDomains(kind: DomainKind, { mode, text }: DomainDraft): string[] | null {
  if (mode === "off") return [];
  if (mode === "any") return kind === "links" ? ["*"] : null;
  const entries = text
    .trim()
    .toLowerCase()
    .split(/[\s,]+/);
  const values = entries.map((entry) => {
    if (kind === "data") return dataOrigin(entry);
    return isDomain(entry) ? entry : undefined;
  });
  if (!values.every((value) => value !== undefined)) return null;
  const unique = [...new Set(values)];
  return unique.length <= 100 ? unique : null;
}

export const toArtifactSettingsForm = (policy: ArtifactDomains): ArtifactSettingsValues => ({
  links: draft(policy.allowed_link_domains),
  images: draft(policy.allowed_image_domains),
  data: draft(policy.allowed_data_origins ?? []),
});

export function toChangedDomains(values: ArtifactSettingsValues, policy: ArtifactDomains, managed: string[]) {
  const changes: Partial<ArtifactDomains> = {};
  for (const { kind, name } of domainFields) {
    if (managed.includes(name)) continue;
    const entries = parseDomains(kind, values[kind]);
    if (!entries) return null;
    if (entries.join() !== (policy[name] ?? []).join()) changes[name] = entries;
  }
  return Object.keys(changes).length ? changes : null;
}
