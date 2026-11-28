import { useTranslation } from "react-i18next";

import { ModelData, ModelInfo } from "@/components/model_dashboard/types";
import { Badge } from "@/components/ui/badge";
import { formatPerSecondCost } from "@/utils/dataUtils";
import { enteredPrice, formatEnteredPerMillion, parsePricingSource } from "@/utils/pricingCurrency";

type PricingFields = Pick<
  ModelData,
  "input_cost" | "output_cost" | "output_cost_per_second" | "output_cost_per_second_tiers"
> & { model_info?: Pick<ModelInfo, "pricing_overrides" | "pricing_source"> };

function EnteredCurrency({ pricingSource }: { pricingSource: unknown }) {
  const { t } = useTranslation();
  const source = parsePricingSource(pricingSource);
  if (source === null) return null;
  const input = formatEnteredPerMillion(enteredPrice(source, "input_cost_per_token"));
  const output = formatEnteredPerMillion(enteredPrice(source, "output_cost_per_token"));
  const prices = [
    input === null ? null : t("modelPricingSummary.enteredInputPerMillion", { cost: input }),
    output === null ? null : t("modelPricingSummary.enteredOutputPerMillion", { cost: output }),
  ].filter((price): price is string => price !== null);
  const rate = { currency: source.currency, rate: source.usd_per_currency_unit };
  return (
    <p className="mt-1 text-xs text-muted-foreground">
      {prices.length > 0
        ? t("modelPricingSummary.enteredAs", { ...rate, prices: prices.join(", ") })
        : t("modelPricingSummary.enteredIn", rate)}
    </p>
  );
}

function PricingSource({ overrides }: { overrides: string[] | undefined }) {
  const { t } = useTranslation();
  if (overrides === undefined) return null;
  if (overrides.length === 0) {
    return <p className="mt-2 text-xs text-muted-foreground">{t("modelPricingSummary.followsCostMap")}</p>;
  }
  return (
    <p className="mt-2 text-xs text-muted-foreground">
      <Badge variant="outline" className="mr-1">
        {t("modelPricingSummary.customPricing")}
      </Badge>
      {t("modelPricingSummary.overridesCostMap", { fields: overrides.join(", ") })}
    </p>
  );
}

export function ModelPricingSummary({ model }: { model: PricingFields }) {
  const { t } = useTranslation();
  const perSecond = model.output_cost_per_second;
  const hasPerSecond = perSecond != null;
  const showInput = model.input_cost != null && (!hasPerSecond || Number(model.input_cost) > 0);
  const showOutput = model.output_cost != null && (!hasPerSecond || Number(model.output_cost) > 0);

  if (!showInput && !showOutput && !hasPerSecond) {
    return <p className="mt-2 text-sm text-muted-foreground">-</p>;
  }

  return (
    <div className="mt-2">
      {showInput && <p className="text-sm">{t("modelPricingSummary.inputPerMillion", { cost: model.input_cost })}</p>}
      {showOutput && (
        <p className="text-sm">{t("modelPricingSummary.outputPerMillion", { cost: model.output_cost })}</p>
      )}
      {hasPerSecond && (
        <p className="text-sm">{t("modelPricingSummary.outputPerSecond", { cost: formatPerSecondCost(perSecond) })}</p>
      )}
      {(model.output_cost_per_second_tiers ?? []).map(({ resolution, cost }) => (
        <p key={resolution} className="text-sm">
          {t("modelPricingSummary.outputPerSecondTier", { resolution, cost: formatPerSecondCost(cost) })}
        </p>
      ))}
      <EnteredCurrency pricingSource={model.model_info?.pricing_source} />
      <PricingSource overrides={model.model_info?.pricing_overrides} />
    </div>
  );
}
