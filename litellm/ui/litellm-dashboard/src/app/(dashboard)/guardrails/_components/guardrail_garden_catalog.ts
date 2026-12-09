import { getGuardrailLogo, providerIdToProviderKey } from "./guardrail_info_helpers";
import {
  ALL_CARDS,
  DECISION_MODEL_CARDS,
  LITELLM_CONTENT_FILTER_CARDS,
  PARTNER_GUARDRAIL_CARDS,
  type GuardrailCardInfo,
} from "./guardrail_garden_data";

export interface GuardrailUICatalogEntry {
  provider_id: string;
  display_name: string;
  description: string;
  category: "litellm" | "decision_model" | "partner";
  show_in_garden: boolean;
  show_in_dropdown: boolean;
  default_mode: string | string[];
  default_on: boolean;
  supported_modes: string[];
  logo_key?: string | null;
  tags: string[];
  exclusion_reason?: string | null;
}

const LEGACY_CARD_ID_BY_PROVIDER_ID: Readonly<Record<string, string>> = {
  lakera_v2: "lakera",
  model_armor: "google_model_armor",
  zscaler_ai_guard: "zscaler",
  panw_prisma_airs: "panw",
};

const MULTI_CARD_TEMPLATE_PROVIDERS = new Set(["litellm_content_filter", "decision_model"]);

const CARD_OVERRIDES_BY_ID: Readonly<Record<string, GuardrailCardInfo>> = Object.fromEntries(
  [...LITELLM_CONTENT_FILTER_CARDS, ...PARTNER_GUARDRAIL_CARDS].map((card) => [card.id, card]),
);

const PARTNER_OVERRIDE_ORDER: Readonly<Record<string, number>> = Object.fromEntries(
  PARTNER_GUARDRAIL_CARDS.map((card, index) => [card.id, index]),
);

export const buildGardenCardsFromCatalog = (
  catalog: GuardrailUICatalogEntry[] | null | undefined,
): GuardrailCardInfo[] => {
  if (!catalog || catalog.length === 0) {
    return ALL_CARDS;
  }

  const catalogById = new Map(catalog.map((entry) => [entry.provider_id, entry]));
  const litellmEntry = catalogById.get("litellm_content_filter");
  const decisionModelEntry = catalogById.get("decision_model");

  const litellmCards = litellmEntry && !litellmEntry.show_in_garden ? [] : [...LITELLM_CONTENT_FILTER_CARDS];
  const decisionModelCards =
    decisionModelEntry && !decisionModelEntry.show_in_garden ? [] : [...DECISION_MODEL_CARDS];

  const curatedPartnerCards: { order: number; card: GuardrailCardInfo }[] = [];
  const generatedPartnerCards: GuardrailCardInfo[] = [];

  for (const entry of catalog) {
    if (!entry.show_in_garden || MULTI_CARD_TEMPLATE_PROVIDERS.has(entry.provider_id)) {
      continue;
    }

    const overrideId = LEGACY_CARD_ID_BY_PROVIDER_ID[entry.provider_id] ?? entry.provider_id;
    const override = CARD_OVERRIDES_BY_ID[overrideId];

    if (override) {
      if (override.category === "litellm") {
        continue;
      }
      const order = PARTNER_OVERRIDE_ORDER[override.id] ?? Number.MAX_SAFE_INTEGER;
      const mergedCard: GuardrailCardInfo = {
        ...override,
        providerId: entry.provider_id,
        providerKey: override.providerKey ?? providerIdToProviderKey(entry.provider_id),
        defaultMode: entry.default_mode,
        defaultOn: entry.default_on,
      };
      curatedPartnerCards.push({ order, card: mergedCard });
      continue;
    }

    const logo =
      (entry.logo_key ? getGuardrailLogo(entry.logo_key) : undefined) ??
      getGuardrailLogo(entry.display_name) ??
      "";

    const generatedCard: GuardrailCardInfo = {
      id: entry.provider_id,
      providerId: entry.provider_id,
      providerKey: providerIdToProviderKey(entry.provider_id),
      name: entry.display_name,
      description: entry.description,
      category: entry.category,
      logo,
      tags: entry.tags.length > 0 ? entry.tags : ["Guardrail"],
      defaultMode: entry.default_mode,
      defaultOn: entry.default_on,
    };
    generatedPartnerCards.push(generatedCard);
  }

  curatedPartnerCards.sort((a, b) => a.order - b.order);
  generatedPartnerCards.sort((a, b) => a.name.localeCompare(b.name));

  return [
    ...litellmCards,
    ...decisionModelCards,
    ...curatedPartnerCards.map((item) => item.card),
    ...generatedPartnerCards,
  ];
};
