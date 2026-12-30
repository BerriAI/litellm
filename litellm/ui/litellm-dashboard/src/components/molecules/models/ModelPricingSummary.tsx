import { useTranslation } from "react-i18next";

import { ModelData, ModelInfo } from "@/components/model_dashboard/types";
import { Badge } from "@/components/ui/badge";
import { formatInputPerSecondCost, formatPerSecondCost, shownCosts } from "@/utils/dataUtils";

type PricingFields = Pick<
  ModelData,
  "input_cost" | "output_cost" | "input_cost_per_second" | "output_cost_per_second" | "output_cost_per_second_tiers"
> & {
  model_info?: Pick<
    ModelInfo,
    "mode" | "pricing_overrides" | "cache_read_input_token_cost" | "cache_creation_input_token_cost"
  >;
};

function PricingSource({ overrides }: { overrides: string[] | undefined }) {
  const { t } = useTranslation();
  if (overrides === undefined) return null;
  if (overrides.length === 0) {
    return <p className="mt-2 text-xs opacity-80">{t("modelPricingSummary.followsCostMap")}</p>;
  }
  return (
    <p className="mt-2 break-words text-xs opacity-80">
      <Badge variant="outline" className="mr-1 text-inherit">
        {t("modelPricingSummary.customPricing")}
      </Badge>
      {t("modelPricingSummary.overridesCostMap", { fields: overrides.join(", ") })}
    </p>
  );
}

export function ModelPricingSummary({ model }: { model: PricingFields }) {
  const { t } = useTranslation();
  const { inputCost, outputCost, inputPerSecond, outputPerSecond: perSecond } = shownCosts(model);

  const cacheRead = model.model_info?.cache_read_input_token_cost;
  const cacheWrite = model.model_info?.cache_creation_input_token_cost;
  const hasPrice = [inputCost, outputCost, inputPerSecond, perSecond].some((cost) => cost != null);

  if (!hasPrice && !model.output_cost_per_second_tiers?.length) {
    return <p className="mt-2 text-sm text-muted-foreground">-</p>;
  }

  return (
    <div className="mt-2">
      {inputCost != null && (
        <p className="text-sm">{t("modelPricingSummary.inputPerMillion", { cost: model.input_cost })}</p>
      )}
      {outputCost != null && (
        <p className="text-sm">{t("modelPricingSummary.outputPerMillion", { cost: model.output_cost })}</p>
      )}
      {cacheRead != null && (
        <p>{t("modelPricingSummary.cacheRead", { cost: Number((cacheRead * 1e6).toPrecision(9)) })}</p>
      )}
      {cacheWrite != null && (
        <p>{t("modelPricingSummary.cacheWrite", { cost: Number((cacheWrite * 1e6).toPrecision(9)) })}</p>
      )}
      {inputPerSecond != null && (
        <p className="text-sm">
          {t("modelPricingSummary.inputPerSecond", { cost: formatInputPerSecondCost(inputPerSecond) })}
        </p>
      )}
      {perSecond != null && (
        <p className="text-sm">{t("modelPricingSummary.outputPerSecond", { cost: formatPerSecondCost(perSecond) })}</p>
      )}
      {(model.output_cost_per_second_tiers ?? []).map(({ resolution, cost }) => (
        <p key={resolution} className="text-sm">
          {t("modelPricingSummary.outputPerSecondTier", {
            resolution: resolution.replace(/_with_video_input$/, ` ${t("modelPricingSummary.withVideo")}`),
            cost: formatPerSecondCost(cost),
          })}
        </p>
      ))}
      <PricingSource overrides={model.model_info?.pricing_overrides} />
    </div>
  );
}
