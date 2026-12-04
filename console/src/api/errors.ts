/** A failed API call, normalized from the `{"error": {"code", "message", "details"}}` envelope. */
export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly details: unknown;
  readonly retryAfterSeconds: number | undefined;
  /** The request field a 422 names (`error.field`). */
  readonly field: string | undefined;

  constructor(
    status: number,
    code: string,
    message: string,
    details: unknown = null,
    retryAfterSeconds?: number,
    field?: string,
  ) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
    this.details = details;
    this.retryAfterSeconds = retryAfterSeconds;
    this.field = field;
  }

  /** The licensed feature a 403 `license_required` names. */
  get licenseFeature(): string | undefined {
    if (this.status !== 403 || this.code !== 'license_required') return undefined;
    const details = this.details as { feature_id?: unknown } | null;
    return typeof details?.feature_id === 'string' ? details.feature_id : undefined;
  }
}

interface Envelope {
  error?: { code?: unknown; message?: unknown; details?: unknown; field?: unknown };
}

export async function toApiError(resp: Response): Promise<ApiError> {
  let envelope: Envelope = {};
  try {
    envelope = (await resp.json()) as Envelope;
  } catch {
    // A body that is not the envelope (a proxy page, an empty body) keeps the status only.
  }
  const retryAfter = Number(resp.headers.get('retry-after'));
  return new ApiError(
    resp.status,
    typeof envelope.error?.code === 'string' ? envelope.error.code : 'http_error',
    typeof envelope.error?.message === 'string' ? envelope.error.message : resp.statusText,
    envelope.error?.details ?? null,
    Number.isFinite(retryAfter) && retryAfter > 0 ? retryAfter : undefined,
    typeof envelope.error?.field === 'string' ? envelope.error.field : undefined,
  );
}
