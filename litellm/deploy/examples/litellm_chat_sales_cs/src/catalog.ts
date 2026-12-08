export const models = ["gpt-4.1-mini", "claude-haiku-4-5", "gpt-4.1"] as const;
export const tiers = [
  { name: "Auto", description: "Picks for you", model: models[0] },
  { name: "Fast", description: "Quick answers", model: models[1] },
  { name: "Balanced", description: "Everyday tasks", model: models[0] },
  { name: "Best", description: "Hardest questions", model: models[2] },
];

export const agents = [
  { id: "account", initials: "AR", name: "Account review", description: "Review adoption, milestones, and open risks" },
  { id: "renewal", initials: "RC", name: "Renewal coach", description: "Plan renewals and executive check-ins" },
  { id: "follow-up", initials: "FW", name: "Follow-up writer", description: "Draft clear follow-ups and next steps" },
] as const;
export type Agent = typeof agents[number];

export const titleForTool = (name: string) => {
  const words = name.replace(/^(lookup|get|search)_/, "").replaceAll("_", " ");
  return words.charAt(0).toUpperCase() + words.slice(1);
};
