import i18n from "@/i18n/i18n";
import { z } from "zod";

export const autoRouterSchema = (requiresTeamScope: boolean) =>
  z.object({
    auto_router_name: z.string().min(1, { error: () => i18n.t("addModel.addAutoRouterTab.nameRequired") }),
    team_id: z
      .string()
      .nullable()
      .refine((teamId) => !requiresTeamScope || Boolean(teamId), {
        error: () => i18n.t("addModel.addAutoRouterTab.teamRequired"),
      }),
    model_access_group: z.array(z.string()).optional(),
  });

export const EMPTY_AUTO_ROUTER_FORM_VALUES: z.infer<ReturnType<typeof autoRouterSchema>> = {
  auto_router_name: "auto-router",
  team_id: null,
  model_access_group: undefined,
};
