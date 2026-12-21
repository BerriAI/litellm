import { z } from "zod";
import type { ChangeDetail, ManagedAgent, Proposal } from "./changeRequests";

const object = z.custom<Record<string, unknown>>(
  (value) => value !== null && typeof value === "object" && !Array.isArray(value),
);
const record = (value: unknown) => object.safeParse(value).data ?? {};
const text = (value: unknown) => (typeof value === "string" ? value : "");
const pretty = (value: unknown) => (value === undefined ? "" : JSON.stringify(value, null, 2));

function losesPrecision(value: unknown): boolean {
  if (typeof value === "number")
    return Number.isInteger(value) ? !Number.isSafeInteger(value) : !Number.isFinite(value);
  return value !== null && typeof value === "object" && Object.values(value).some(losesPrecision);
}

export function proposalDraft(agent?: ManagedAgent, earlier?: ChangeDetail) {
  const patch = earlier?.suggested_change;
  const card = record(patch?.agent_card_params);
  const { model, cost_per_query, ...options } = record(patch?.litellm_params);
  const cost = cost_per_query === undefined ? agent?.litellm_params?.cost_per_query : cost_per_query;
  return {
    name: text(patch?.agent_name),
    description: text(card.description ?? agent?.agent_card_params.description),
    // Members see the proxy URL, not the upstream. Send a URL only when explicitly entered.
    url: text(card.url),
    streaming: String(!agent && record(card.capabilities).streaming === true),
    skills: pretty(card.skills ?? agent?.agent_card_params.skills),
    model: text(model === undefined ? agent?.litellm_params?.model : model),
    cost: cost == null ? "" : pretty(cost),
    options: Object.keys(options).length ? pretty(options) : "",
    headers: pretty(patch?.static_headers),
    forward: pretty(patch?.extra_headers),
  };
}

type Draft = ReturnType<typeof proposalDraft>;

export function rebasedDraft(draft: Draft, before?: ManagedAgent, now?: ManagedAgent, earlier?: ChangeDetail): Draft {
  const shown: Record<string, string> = proposalDraft(before, earlier);
  const edits = Object.entries(draft).filter(([key, value]) => value !== shown[key]);
  return { ...proposalDraft(now, earlier), ...Object.fromEntries(edits) };
}
type Invalid = { invalid: keyof Draft | "empty" };
type Section = { fields: Record<string, unknown> } | Invalid;

function parse<T>(input: string, schema: z.ZodType<T>) {
  try {
    const value: unknown = JSON.parse(input);
    return losesPrecision(value) ? undefined : schema.safeParse(value).data;
  } catch {
    return undefined;
  }
}

function cardChanges(draft: Draft, original: Draft, creating: boolean, suggested: unknown): Section {
  if (!creating && draft.streaming === "true") return { invalid: "streaming" };
  const card = record(suggested);
  const skillsChanged = draft.skills.trim() !== "" && draft.skills !== original.skills;
  const skills = skillsChanged ? parse(draft.skills, z.array(object)) : undefined;
  if (skillsChanged && !skills) return { invalid: "skills" };
  const descriptionChanged = draft.description !== original.description;
  const metadataChanged = descriptionChanged || skillsChanged;
  const needsCard = metadataChanged || draft.url !== "" || draft.streaming === "true";
  if (!needsCard) return { fields: {} };
  if (creating && !draft.url.trim()) return { invalid: "url" };
  const agent_card_params = {
    ...(creating && {
      version: "1.0.0",
      description: draft.description,
      defaultInputModes: ["text"],
      defaultOutputModes: ["text"],
      skills: [],
      ...card,
      capabilities: {
        ...record(card.capabilities),
        ...(draft.streaming === "true" || "streaming" in record(card.capabilities)
          ? { streaming: draft.streaming === "true" }
          : {}),
      },
      ...(!draft.skills.trim() && { skills: [] }),
      name: draft.name,
    }),
    ...(descriptionChanged && { description: draft.description }),
    ...(draft.url && { url: draft.url }),
    ...(skillsChanged && { skills }),
  };
  return { fields: { agent_card_params } };
}

function parameterChanges(draft: Draft, original: Draft): Section {
  const options = draft.options.trim() ? parse(draft.options, object) : {};
  if (!options || ["identity", "make_public", "is_public", "cost_per_query", "model"].some((key) => key in options)) {
    return { invalid: "options" };
  }
  const cost = draft.cost === "" ? null : parse(draft.cost, z.number().min(0));
  if (cost === undefined) return { invalid: "cost" };
  const litellm_params = {
    ...options,
    ...(draft.model !== original.model && { model: draft.model || null }),
    ...(draft.cost !== original.cost && { cost_per_query: cost }),
  };
  return { fields: Object.keys(litellm_params).length ? { litellm_params } : {} };
}

function headerChanges(draft: Draft): Section {
  const headers = draft.headers.trim() ? parse(draft.headers, z.record(z.string(), z.string().nullable())) : undefined;
  if (draft.headers.trim() && !headers) return { invalid: "headers" };
  const forward = draft.forward.trim() ? parse(draft.forward, z.array(z.string()).nullable()) : undefined;
  if (draft.forward.trim() && forward === undefined) return { invalid: "forward" };
  const fields = {
    ...(headers && { static_headers: headers }),
    ...(forward !== undefined && { extra_headers: forward }),
  };
  return { fields };
}

export function buildProposal(
  draft: Draft,
  team: string,
  agent?: ManagedAgent,
  earlier?: ChangeDetail,
): { body: Proposal } | Invalid {
  if (!agent && !draft.name.trim()) return { invalid: "name" };
  const original = proposalDraft(agent);
  const suggestion = earlier?.suggested_change;
  const card = cardChanges(draft, original, !agent, suggestion?.agent_card_params);
  if ("invalid" in card) return card;
  const params = parameterChanges(draft, original);
  if ("invalid" in params) return params;
  const headers = headerChanges(draft);
  if ("invalid" in headers) return headers;
  const change = {
    ...(!agent && { agent_name: draft.name }),
    ...card.fields,
    ...params.fields,
    ...headers.fields,
  };
  if (
    !agent &&
    !("agent_card_params" in change) &&
    !text(record(params.fields.litellm_params).custom_llm_provider).trim()
  )
    return { invalid: "url" };
  if (!Object.keys(change).length) return { invalid: "empty" };
  return {
    body: {
      resource_type: "agent",
      team_id: team,
      ...(agent && { resource_id: agent.agent_id, made_from: agent.version }),
      change,
    },
  };
}
