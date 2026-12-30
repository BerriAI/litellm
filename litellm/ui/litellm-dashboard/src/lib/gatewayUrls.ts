import { z } from "zod";

const isSingleHttpUrl = (value: string): boolean => {
  if (!/^https?:\/\/[^\s,?#]+$/i.test(value) || !URL.canParse(value)) return false;
  const { username, password } = new URL(value);
  return username === "" && password === "";
};

export const gatewayUrlSchema = (messages: { nameRequired: string; urlInvalid: string }) =>
  z.object({
    name: z.string().trim().min(1, messages.nameRequired),
    url: z.string().trim().refine(isSingleHttpUrl, messages.urlInvalid),
  });

export type GatewayUrl = z.output<ReturnType<typeof gatewayUrlSchema>>;

const storedGatewayUrl = gatewayUrlSchema({ nameRequired: "", urlInvalid: "" });

export const parseGatewayUrls = (values: Record<string, unknown> | undefined): readonly GatewayUrl[] => {
  const stored = values?.gateway_urls;
  if (!Array.isArray(stored)) return [];
  return stored.flatMap((entry) => {
    const parsed = storedGatewayUrl.safeParse(entry);
    return parsed.success ? [parsed.data] : [];
  });
};

export const selectedGatewayUrlIndex = (
  entries: readonly GatewayUrl[],
  picked: GatewayUrl | null,
  currentUrl: string,
): number => {
  const pickedIndex = entries.findIndex((entry) => entry.name === picked?.name && entry.url === picked.url);
  if (pickedIndex >= 0) return pickedIndex;
  return Math.max(
    entries.findIndex((entry) => entry.url === currentUrl),
    0,
  );
};
