export class OAuthClientMissingError extends Error {}

/** The gateway's reply when a vendor needs an OAuth client that no admin has added yet. */
export const oauthClientMissingError = (body: unknown): OAuthClientMissingError | null => {
  const detail = (body as { detail?: { error?: unknown; error_description?: unknown } } | null)?.detail;
  if (detail?.error !== "oauth_client_missing") return null;
  return new OAuthClientMissingError(String(detail.error_description));
};
