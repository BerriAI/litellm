import { useTranslation } from "react-i18next";
import { Badge } from "@/components/ui/badge";
import { Card } from "@/components/ui/card";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import {
  useModelRuntimePricing,
  type RuntimePrice,
  type RuntimePricing,
} from "@/app/(dashboard)/hooks/models/useModelRuntimePricing";
import { formatPtuUtcDisplay } from "@/utils/ptuDatetime";
import { ModelPricingSummary } from "./ModelPricingSummary";

const TIER_SUFFIX = /_above_\d+k_tokens/;
const PER_TOKEN_FIELD = /cost_per_(\w+_)?token|token_cost/;

const perMillionUnit = (field: string): string | null => {
  const rate = field.replace(TIER_SUFFIX, "");
  if (rate.includes("cost_per_character")) return "1M characters";
  if (rate.includes("per_1k_tokens")) return null;
  return PER_TOKEN_FIELD.test(rate) ? "1M tokens" : null;
};

export function formatRuntimePrice({ field, value }: Pick<RuntimePrice, "field" | "value">): string {
  if (typeof value !== "number") return JSON.stringify(value);
  const unit = perMillionUnit(field);
  return unit ? `$${Number((value * 1_000_000).toPrecision(12))} / ${unit}` : `$${value}`;
}

const HEADLINE_FIELDS = ["input_cost_per_token", "output_cost_per_token"];

const headlineRank = (field: string): number => {
  const rank = HEADLINE_FIELDS.findIndex((headline) => field.startsWith(headline));
  return rank === -1 ? HEADLINE_FIELDS.length : rank;
};

export const headlineFirst = (prices: RuntimePrice[]): RuntimePrice[] =>
  prices.toSorted((a, b) => headlineRank(a.field) - headlineRank(b.field) || a.field.localeCompare(b.field));

const perMillion = (pricing: RuntimePricing, field: string): string | null => {
  const value = pricing.prices.find((price) => price.field === field)?.value;
  return typeof value === "number" ? `${Number((value * 1_000_000).toPrecision(12))}` : null;
};

export function runtimePricingSummary(pricing: RuntimePricing) {
  if (billsFlatCost(pricing)) return { input_cost: null, output_cost: null, output_cost_per_second: null };
  const perSecond = pricing.prices.find((price) => price.field === "output_cost_per_second")?.value;
  return {
    input_cost: perMillion(pricing, "input_cost_per_token"),
    output_cost: perMillion(pricing, "output_cost_per_token"),
    output_cost_per_second: typeof perSecond === "number" ? perSecond : null,
  };
}

function SourceCell({ price, pricing }: { price: RuntimePrice; pricing: RuntimePricing }) {
  const { t } = useTranslation();
  if (price.source === "cost_map") {
    const row = pricing.cost_map_key ?? pricing.inherits_from;
    return <span>{t("modelRuntimePricing.sourceCostMap", { row })}</span>;
  }
  return (
    <span>
      <Badge variant="outline" className="mr-1">
        {t("modelPricingSummary.customPricing")}
      </Badge>
      <code>{price.source}</code>
    </span>
  );
}

type RuntimePtu = NonNullable<RuntimePricing["ptu"]>;

export const ptuRows = (ptu: RuntimePtu, hourlyRate: (cost: string) => string): { field: string; value: string }[] =>
  [
    { field: "ptu_count", value: ptu.ptu_count == null ? null : String(ptu.ptu_count) },
    {
      field: "cost_per_ptu_per_hour",
      value: ptu.cost_per_ptu_per_hour == null ? null : hourlyRate(String(ptu.cost_per_ptu_per_hour)),
    },
    { field: "ptu_effective_from", value: formatPtuUtcDisplay(ptu.ptu_effective_from) ?? null },
    { field: "ptu_effective_to", value: formatPtuUtcDisplay(ptu.ptu_effective_to) ?? null },
  ].flatMap(({ field, value }) => (value ? [{ field, value }] : []));

const billsFlatCost = (pricing: RuntimePricing): boolean => pricing.ptu?.bills_flat_cost === true;

function BilledFrom({ pricing }: { pricing: RuntimePricing }) {
  const { t } = useTranslation();
  if (billsFlatCost(pricing)) return <p>{t("modelRuntimePricing.billedFromPtu")}</p>;
  if (pricing.billed_from === "unpriced") return <p>{t("modelRuntimePricing.unpriced")}</p>;
  if (pricing.billed_from === "deployment") {
    return <p>{t("modelRuntimePricing.billedFromDeployment", { row: pricing.inherits_from })}</p>;
  }
  return (
    <p>
      {t("modelRuntimePricing.billedFromCostMap", { row: pricing.cost_map_key })}
      {pricing.request_dependent && ` ${t("modelRuntimePricing.requestDependent")}`}
    </p>
  );
}

export function ModelRuntimePricing({ pricing }: { pricing: RuntimePricing }) {
  const { t } = useTranslation();
  const ptu = pricing.ptu ? ptuRows(pricing.ptu, (cost) => t("modelRuntimePricing.ptuHourlyRate", { cost })) : [];
  const prices = billsFlatCost(pricing) ? [] : headlineFirst(pricing.prices);
  return (
    <Card className="block p-6 mb-6">
      <p className="text-sm font-medium">{t("modelRuntimePricing.title")}</p>
      <div className="mt-1 text-xs text-muted-foreground">
        <p>{t("modelRuntimePricing.description")}</p>
        <BilledFrom pricing={pricing} />
        {pricing.provider_cost_beats_custom_price && !billsFlatCost(pricing) && (
          <p>{t("modelRuntimePricing.providerCostBeatsCustomPrice")}</p>
        )}
        {pricing.ptu && !pricing.ptu.bills_flat_cost && <p>{t("modelRuntimePricing.ptuNotBilled")}</p>}
        {pricing.base_model && <p>{t("modelRuntimePricing.baseModel", { value: pricing.base_model })}</p>}
        {pricing.pricing_provider && (
          <p>{t("modelRuntimePricing.pricingProvider", { value: pricing.pricing_provider })}</p>
        )}
      </div>
      {ptu.length + prices.length > 0 && (
        <Table className="mt-3">
          <TableHeader>
            <TableRow>
              <TableHead>{t("modelRuntimePricing.field")}</TableHead>
              <TableHead>{t("modelRuntimePricing.price")}</TableHead>
              <TableHead>{t("modelRuntimePricing.source")}</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {ptu.map((row) => (
              <TableRow key={row.field}>
                <TableCell>
                  <code>{row.field}</code>
                </TableCell>
                <TableCell>{row.value}</TableCell>
                <TableCell>
                  <code>model_info</code>
                </TableCell>
              </TableRow>
            ))}
            {prices.map((price) => (
              <TableRow key={price.field}>
                <TableCell>
                  <code>{price.field}</code>
                </TableCell>
                <TableCell>{formatRuntimePrice(price)}</TableCell>
                <TableCell>
                  <SourceCell price={price} pricing={pricing} />
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      )}
      <Collapsible className="mt-3">
        <CollapsibleTrigger className="text-xs underline">{t("modelRuntimePricing.showEntry")}</CollapsibleTrigger>
        <CollapsibleContent>
          <pre className="mt-2 max-h-96 overflow-auto rounded bg-muted p-3 text-xs">
            {JSON.stringify({ entry: pricing.entry, cost_map_source: pricing.cost_map_source }, null, 2)}
          </pre>
        </CollapsibleContent>
      </Collapsible>
    </Card>
  );
}

type SummaryModel = Parameters<typeof ModelPricingSummary>[0]["model"];

/** The card's headline prices and source line come from what bills; per-resolution tiers stay as the model lists them. */
export const pricingCardModel = (pricing: RuntimePricing, model: SummaryModel): SummaryModel => {
  if (billsFlatCost(pricing)) return runtimePricingSummary(pricing);
  return {
    ...runtimePricingSummary(pricing),
    output_cost_per_second_tiers: model.output_cost_per_second_tiers,
    model_info: {
      pricing_overrides: pricing.prices
        .filter((price) => price.source === "litellm_params" || price.source === "model_info")
        .map((price) => price.field),
    },
  };
};

export function ModelPricingCard({ modelId, model }: { modelId: string; model: SummaryModel }) {
  const { t } = useTranslation();
  const { data } = useModelRuntimePricing(modelId);
  return (
    <Card className="block p-6">
      <p className="text-sm">{t("modelInfoView.overview.pricing")}</p>
      <ModelPricingSummary model={data ? pricingCardModel(data, model) : model} />
    </Card>
  );
}

export function ModelRuntimePricingSection({ modelId }: { modelId: string }) {
  const { data } = useModelRuntimePricing(modelId);
  return data ? <ModelRuntimePricing pricing={data} /> : null;
}
