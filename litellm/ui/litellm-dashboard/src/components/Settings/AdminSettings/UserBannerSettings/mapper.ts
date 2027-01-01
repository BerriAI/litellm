import type { UserBanner, UserBannerUpdate } from "@/app/(dashboard)/hooks/userBanner/useUserBanner";

export const toUserBannerFields = ({ enabled, message, severity }: UserBanner): UserBannerUpdate => ({
  enabled,
  message,
  severity,
});
