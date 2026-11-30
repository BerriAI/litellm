/** A `return_to` is followed only when it is a path on this origin: anything else (another
 * origin, a protocol-relative or backslash form) is dropped. */
export function safeReturnTo(raw: string | null | undefined, origin: string): string | undefined {
  if (raw === null || raw === undefined || !raw.startsWith('/')) return undefined;
  if (raw.startsWith('//') || raw.includes('\\')) return undefined;
  try {
    const url = new URL(raw, origin);
    return url.origin === origin ? `${url.pathname}${url.search}${url.hash}` : undefined;
  } catch {
    return undefined;
  }
}

export function loginPath(returnTo: string): string {
  return `/login?return_to=${encodeURIComponent(returnTo)}`;
}
