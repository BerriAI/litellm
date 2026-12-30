const label = /^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$/;

export function isDomain(pattern: string): boolean {
  if (/[^a-z0-9.*-]/.test(pattern)) return false;
  const host = pattern.replace(/^\*\./, "");
  const labels = host.split(".");
  if (host.length > 253 || labels.length < 2) return false;
  return !/^(?:\d+|0x[0-9a-f]*)$/.test(labels.at(-1) ?? "") && labels.every((part) => label.test(part));
}

/** Require the whole input to be an origin. Dropping a path would silently broaden the permission. */
export function dataOrigin(value: string): string | undefined {
  const match = /^https:\/\/([a-z0-9.-]+)(?::[1-9][0-9]{0,4})?\/?$/.exec(value);
  if (!match || !isDomain(match[1]) || !URL.canParse(value)) return;
  return new URL(value).origin;
}

export function allowedDestination(raw: string, domains: readonly string[]): URL | undefined {
  if (!/^https:\/\//i.test(raw) || !URL.canParse(raw)) return;
  const url = new URL(raw);
  if (url.protocol !== "https:" || url.username || url.password) return;
  if (domains.length === 1 && domains[0] === "*") return url;
  if (url.port) return;
  const matches = domains.some(
    (domain) =>
      isDomain(domain) && (domain.startsWith("*.") ? url.hostname.endsWith(domain.slice(1)) : url.hostname === domain),
  );
  return matches ? url : undefined;
}
