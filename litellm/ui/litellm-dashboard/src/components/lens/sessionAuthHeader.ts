export const sessionAuthHeaderName = (session: Record<string, unknown> | null): string => {
  const configured = session?.auth_header_name;
  return typeof configured === "string" && configured.trim() ? configured : "Authorization";
};
