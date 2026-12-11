import type { ParseKeys, TFunction } from "i18next";
import { modelPrompts } from "@/i18n/untranslated/modelText";

const labels: ReadonlyMap<string, ParseKeys> = new Map([
  [modelPrompts.chat[0], "playground.suggestionLabels.poem"],
  [modelPrompts.chat[1], "playground.suggestionLabels.quantum"],
  [modelPrompts.chat[2], "playground.suggestionLabels.meeting"],
  [modelPrompts.agent[0], "playground.suggestionLabels.agentHelp"],
  [modelPrompts.agent[1], "playground.suggestionLabels.agentAbout"],
  [modelPrompts.agent[2], "playground.suggestionLabels.agentTasks"],
  [modelPrompts.codeInterpreter[0], "playground.suggestionLabels.salesChart"],
  [modelPrompts.codeInterpreter[1], "playground.suggestionLabels.gatewayChart"],
  [modelPrompts.codeInterpreter[2], "playground.suggestionLabels.pricingChart"],
  [modelPrompts.compareFollowUps[0], "playground.suggestionLabels.summarize"],
  [modelPrompts.compareFollowUps[1], "playground.suggestionLabels.assumptions"],
  [modelPrompts.compareFollowUps[2], "playground.suggestionLabels.nextSteps"],
]);

export function suggestionLabel(prompt: string, t: TFunction): string {
  const key = labels.get(prompt);
  return key ? t(key) : prompt;
}
