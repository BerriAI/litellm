/** A tool result is shown to the user and handed back to the model as plain text: JSON, cut to a
 * bounded length. Nothing in it is ever rendered as markup. */
const MAX_RESULT_CHARS = 8000;

export function resultText(value: unknown): string {
  const text = JSON.stringify(value, null, 2) ?? 'null';
  return text.length <= MAX_RESULT_CHARS ? text : `${text.slice(0, MAX_RESULT_CHARS)}\n...`;
}

export function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}
