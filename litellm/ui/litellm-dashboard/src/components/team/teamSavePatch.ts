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

/**
 * The PATCH /team/{team_id} body for a save, or null when the team shows no masked secret.
 *
 * During a rolling upgrade a save can reach an older proxy, which stores a mask it is sent in place of the
 * credential. Sending only what changed keeps the masks out of the request.
 */
export const maskFreeTeamPatch = (
  storedMetadata: JsonObject | null | undefined,
  updateData: JsonObject,
): JsonObject | null => {
  const { metadata, ...fields } = updateData;
  if (!isJsonObject(metadata) || !isJsonObject(storedMetadata)) return null;
  if (!holdsMaskedSecret(storedMetadata.secret_manager_settings)) return null;
  const changes = mergePatch(storedMetadata, metadata);
  return Object.keys(changes).length > 0 ? { ...fields, metadata: changes } : fields;
};

/** An edited list goes out whole, so a mask next to the edit goes with it and an older proxy would store it. */
export const sendsMaskedSecret = (patch: JsonObject): boolean =>
  isJsonObject(patch.metadata) && holdsMaskedSecret(patch.metadata.secret_manager_settings);
