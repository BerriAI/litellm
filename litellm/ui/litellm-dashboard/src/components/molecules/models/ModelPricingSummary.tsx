import { useTranslation } from "react-i18next";

import { ModelData, ModelInfo } from "@/components/model_dashboard/types";
import { Badge } from "@/components/ui/badge";
import { formatInputPerSecondCost, formatPerSecondCost, shownCosts } from "@/utils/dataUtils";

type PricingFields = Pick<
  ModelData,
  "input_cost" | "output_cost" | "input_cost_per_second" | "output_cost_per_second" | "output_cost_per_second_tiers"
> & { model_info?: Pick<ModelInfo, "mode" | "pricing_overrides"> };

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
  const { inputCost, outputCost, inputPerSecond, outputPerSecond: perSecond } = shownCosts(model);

  const hasPrice = [inputCost, outputCost, inputPerSecond, perSecond].some((cost) => cost != null);

  if (!hasPrice) {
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
          {t("modelPricingSummary.outputPerSecondTier", { resolution, cost: formatPerSecondCost(cost) })}
        </p>
      ))}
      <PricingSource overrides={model.model_info?.pricing_overrides} />
    </div>
  );
}
