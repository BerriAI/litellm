/** `If-Match` takes the quoted decimal version the last read returned (`"3"`); `*` and weak
 * validators are not accepted by the gateway. */
export function ifMatchOf(version: number | string): string {
  const raw = String(version).replace(/^"|"$/g, '');
  if (!/^\d+$/.test(raw)) throw new Error(`not a resource version: ${String(version)}`);
  return `"${raw}"`;
}

/** The ETag of a response as it must be sent back, or undefined when the response had none. */
export function etagOf(resp: Response): string | undefined {
  const etag = resp.headers.get('etag');
  return etag !== null && /^"\d+"$/.test(etag) ? etag : undefined;
}
