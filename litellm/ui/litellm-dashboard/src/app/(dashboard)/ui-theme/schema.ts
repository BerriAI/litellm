import { z } from "zod";

const uiThemeFields = {
  logoUrl: z.string(),
  logoUrlDark: z.string(),
  faviconUrl: z.string(),
  cliPlatformName: z.string().trim(),
};

export const uiThemeSchema = z.object(uiThemeFields);
