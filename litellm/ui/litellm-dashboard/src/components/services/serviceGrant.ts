type Names = readonly string[] | null | undefined;

/** Only a proxy admin may change which services are granted, so a grant that stayed the same is left out. */
export const serviceGrantChange = (before: Names, after: Names): { readonly services?: string[] } => {
  const granted = new Set(before ?? []);
  const chosen = [...new Set(after ?? before ?? [])];
  const same = chosen.length === granted.size && chosen.every((name) => granted.has(name));
  return same ? {} : { services: chosen };
};
