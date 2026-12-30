export const MASKED_SECRET = "***REDACTED***";

type JsonObject = Record<string, unknown>;

const isJsonObject = (value: unknown): value is JsonObject =>
  typeof value === "object" && value !== null && !Array.isArray(value);

const isSameJson = (left: unknown, right: unknown): boolean => {
  if (Array.isArray(left) && Array.isArray(right)) {
    return left.length === right.length && left.every((item, index) => isSameJson(item, right[index]));
  }
  if (isJsonObject(left) && isJsonObject(right)) {
    return Object.keys(mergePatch(left, right)).length === 0;
  }
  return left === right;
};

/** The RFC 7386 merge patch that turns `stored` into `wanted`. */
export const mergePatch = (stored: JsonObject, wanted: JsonObject): JsonObject => {
  const removed = Object.keys(stored)
    .filter((key) => stored[key] !== undefined && wanted[key] === undefined)
    .map((key) => [key, null]);
  const changed = Object.entries(wanted)
    .filter(([key, value]) => value !== undefined && !isSameJson(stored[key], value))
    .map(([key, value]) => {
      const storedValue = stored[key];
      return [key, isJsonObject(storedValue) && isJsonObject(value) ? mergePatch(storedValue, value) : value];
    });
  return Object.fromEntries([...removed, ...changed]);
};

const holdsMaskedSecret = (value: unknown): boolean => {
  if (typeof value !== "object" || value === null) return value === MASKED_SECRET;
  return Object.values(value).some(holdsMaskedSecret);
};

/** A merge patch reads null as "remove this key", so it can store one only inside a list. */
const addsNull = (stored: unknown, wanted: unknown): boolean => {
  if (wanted === null) return stored !== null;
  if (!isJsonObject(wanted)) return false;
  const storedFields = isJsonObject(stored) ? stored : {};
  return Object.entries(wanted).some(([key, value]) => addsNull(storedFields[key], value));
};

export type TeamSaveRequest =
  | { kind: "update" }
  | { kind: "patch"; body: JsonObject }
  | { kind: "refused"; reason: "masked_secret" | "null_value" };

/**
 * How to save a team without sending back the masked secrets it shows.
 *
 * During a rolling upgrade a save can reach an older proxy, which stores a mask it is sent in place of the
 * credential. PATCH /team/{team_id} takes only what changed, so the masks stay out of the request.
 */
export const teamSaveRequest = (
  storedMetadata: JsonObject | null | undefined,
  updateData: JsonObject,
): TeamSaveRequest => {
  const { metadata, ...fields } = updateData;
  if (!isJsonObject(metadata) || !isJsonObject(storedMetadata)) return { kind: "update" };
  if (!holdsMaskedSecret(storedMetadata.secret_manager_settings)) return { kind: "update" };
  if (addsNull(storedMetadata, metadata)) return { kind: "refused", reason: "null_value" };
  const changes = mergePatch(storedMetadata, metadata);
  if (holdsMaskedSecret(changes.secret_manager_settings)) return { kind: "refused", reason: "masked_secret" };
  return { kind: "patch", body: Object.keys(changes).length > 0 ? { ...fields, metadata: changes } : fields };
};
