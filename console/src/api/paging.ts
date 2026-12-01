/** A keyset page: `?cursor=&limit=` in, `{items, next_cursor}` out (no totals). */
export interface Page<T> {
  items: T[];
  next_cursor: string | null;
}

export interface PageQuery {
  cursor?: string;
  limit?: number;
  q?: string;
}

export function pagePath(path: string, query: PageQuery = {}): string {
  const params = new URLSearchParams();
  if (query.cursor !== undefined) params.set('cursor', query.cursor);
  if (query.limit !== undefined) params.set('limit', String(query.limit));
  if (query.q !== undefined) params.set('q', query.q);
  const encoded = params.toString();
  return encoded === '' ? path : `${path}?${encoded}`;
}
