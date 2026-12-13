const label = /^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$/;

export function isDomain(pattern: string): boolean {
  if (/[^a-z0-9.*-]/.test(pattern)) return false;
  const host = pattern.replace(/^\*\./, "");
  const labels = host.split(".");
  if (host.length > 253 || labels.length < 2) return false;
  return !/^\d+$/.test(labels.at(-1) ?? "") && labels.every((part) => label.test(part));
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
