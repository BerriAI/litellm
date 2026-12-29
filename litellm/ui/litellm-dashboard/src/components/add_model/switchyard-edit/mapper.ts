import {
  emptySwitchyardConfig,
  parseToolSemantics,
  switchyardConfigSchema,
  switchyardRouterPayload,
} from "../switchyard_config";
import type { SwitchyardEditValues } from "./schema";

export function switchyardEditDefaults(initial: { name: string; config: unknown }) {
  const parsed = switchyardConfigSchema.safeParse(initial.config);
  const config = parsed.success ? parsed.data : emptySwitchyardConfig();
  return {
    values: {
      name: initial.name,
      config,
      toolSemanticsText: config.options.tool_semantics
        ? JSON.stringify(config.options.tool_semantics, null, 2)
        : "",
    },
    valid: parsed.success,
  };
}

export const toSwitchyardEditPayload = ({ name, config, toolSemanticsText }: SwitchyardEditValues) => {
  const parsedSemantics = toolSemanticsText.trim() ? parseToolSemantics(toolSemanticsText) : undefined;
  return switchyardRouterPayload(name, {
    ...config,
    options: {
      ...config.options,
      tool_semantics: parsedSemantics,
    },
  });
};
