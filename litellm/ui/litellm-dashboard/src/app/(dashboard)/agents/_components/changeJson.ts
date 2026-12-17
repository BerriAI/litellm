import { isRawJSON, parse, rawJSON, stringify } from "core-js-pure/actual/json";

// Keep versions as numbers. Preserve a numeric token when a browser round trip
// would change the proposed value or turn a float into an integer.
export function parseChangeJson(text: string) {
  return parse(text, (_, value, { source }) => {
    if (typeof value !== "number") return value;
    if (!Number.isFinite(value) || source === undefined) throw new Error("Invalid change request number");
    return source === String(value) ? value : rawJSON(source);
  });
}

export { isRawJSON, stringify as stringifyChangeJson };
