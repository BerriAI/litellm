/** The one way tenant-controlled text (names, tags, model ids, log fields) reaches the page: a
 * React text node, never markup. */
export function Text({ children }: { children: string | number | null | undefined }) {
  return <>{children ?? ''}</>;
}
