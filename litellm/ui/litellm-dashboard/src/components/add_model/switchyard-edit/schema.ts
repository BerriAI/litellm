import { z } from "zod";
import i18n from "@/i18n/i18n";
import { parseToolSemantics, switchyardConfigSchema } from "../switchyard_config";

export const switchyardEditSchema = z
  .object({
    name: z
      .string()
      .trim()
      .min(1, { error: () => i18n.t("addModel.switchyardRouterForm.nameRequired") }),
    config: switchyardConfigSchema,
    toolSemanticsText: z.string(),
  })
  .superRefine(({ name, config, toolSemanticsText }, ctx) => {
    const trimmed = name.trim();
    if (trimmed) {
      if (config.models.capable === trimmed) {
        ctx.addIssue({
          code: "custom",
          path: ["config", "models", "capable"],
          message: i18n.t("addModel.switchyardRouterForm.selfSelection"),
        });
      }
      if (config.models.efficient === trimmed) {
        ctx.addIssue({
          code: "custom",
          path: ["config", "models", "efficient"],
          message: i18n.t("addModel.switchyardRouterForm.selfSelection"),
        });
      }
      if (config.models.judge === trimmed) {
        ctx.addIssue({
          code: "custom",
          path: ["config", "models", "judge"],
          message: i18n.t("addModel.switchyardRouterForm.selfSelection"),
        });
      }
    }
    if (toolSemanticsText.trim()) {
      try {
        parseToolSemantics(toolSemanticsText);
      } catch {
        ctx.addIssue({
          code: "custom",
          path: ["toolSemanticsText"],
          message: i18n.t("addModel.switchyardConfigFields.validation.toolSemanticsJson"),
        });
      }
    }
  });

export type SwitchyardEditInput = z.input<typeof switchyardEditSchema>;
export type SwitchyardEditValues = z.output<typeof switchyardEditSchema>;
