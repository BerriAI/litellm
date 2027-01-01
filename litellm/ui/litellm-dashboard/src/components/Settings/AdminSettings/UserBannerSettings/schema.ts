import { z } from "zod";

export const isBannerMessageMissing = ({ enabled, message }: { enabled: boolean; message: string }) =>
  enabled && message.trim() === "";

export const createUserBannerSchema = (missingMessage: string) =>
  z
    .object({
      enabled: z.boolean(),
      message: z.string(),
      severity: z.enum(["info", "warning", "error"]),
    })
    .refine((draft) => !isBannerMessageMissing(draft), {
      path: ["message"],
      message: missingMessage,
    });

export const userBannerSchema = createUserBannerSchema("Enter a banner message before publishing.");

export type UserBannerFormValues = z.infer<typeof userBannerSchema>;
