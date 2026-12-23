export const shellSingleQuote = (value: string): string => `'${value.replace(/'/g, `'\\''`)}'`;

export const formatRawRequestCurl = (
  apiBase: string,
  requestBody: Record<string, unknown>,
  requestHeaders: Record<string, string>,
): string => {
  const hasContentType = Object.keys(requestHeaders).some((name) => name.toLowerCase() === "content-type");
  const headers = hasContentType ? requestHeaders : { ...requestHeaders, "Content-Type": "application/json" };

  return [
    "curl -X POST",
    shellSingleQuote(apiBase),
    ...Object.entries(headers).map(([name, value]) => `-H ${shellSingleQuote(`${name}: ${value}`)}`),
    `-d ${shellSingleQuote(JSON.stringify(requestBody, null, 2))}`,
  ].join(" \\\n  ");
};
