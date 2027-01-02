import { useTranslation } from "react-i18next";
import type { ModelInfo } from "@/components/model_dashboard/types";
import { CellTooltip } from "@/components/shared/table_cells/cell_tooltip";

type Rate = { label: string; cost: number };

function tiers(source: object, prefix: string, overrides: string[] | undefined): Rate[] {
  return Object.entries(source).flatMap(([key, cost]) => {
    const suffix = key.slice(prefix.length);
    if (!key.startsWith(prefix) || !/^\d+(?:\.\d+)?K?$/i.test(suffix) || typeof cost !== "number") return [];
    if (overrides?.includes("output_cost_per_image") && !overrides.includes(key)) return [];
    return [{ label: suffix, cost }];
  });
}

function dollars(cost: number, digits = 9) {
  return `$${Number(cost.toPrecision(digits))}`;
}

function rate(label: string, cost: number | undefined | null): Rate[] {
  return cost == null ? [] : [{ label, cost }];
}

function tokenRate(label: string, cost: number | undefined | null): Rate[] {
  return cost == null ? [] : rate(label, cost * 1e6);
}

function priceRange(prices: Rate[]) {
  const costs = prices.map(({ cost }) => cost);
  return [...new Set([Math.min(...costs), Math.max(...costs)].map((cost) => dollars(cost, 3)))].join(" – ");
}

function isPerImage(info: ModelInfo, sizes: Rate[]) {
  if (sizes.length || info.output_cost_per_image != null) return true;
  return info.input_cost_per_image != null && info.output_cost_per_image_token == null;
}

export function ImageCostsCell({ info }: { info: ModelInfo }) {
  const { t } = useTranslation();
  const labels = "modelsAndEndpoints.modelsTableColumns.costs";
  const overrides = info.pricing_overrides;
  const ark = info.provider_specific_entry?.volcengine_image;
  const sizes = tiers(info, "output_cost_per_image_", overrides);
  const layers = tiers(ark ?? {}, "layer_output_cost_per_image_", overrides);
  const perImage = isPerImage(info, sizes);
  const unit = perImage ? t(`${labels}.image`) : t(`${labels}.millionTokens`);
  const outputs = sizes.length ? sizes : rate(t(`${labels}.imageOutput`), info.output_cost_per_image);
  const imageOutput = tokenRate(t(`${labels}.imageOutput`), info.output_cost_per_image_token);
  const textOutput = tokenRate(t(`${labels}.textOutput`), info.output_cost_per_token || null);
  const tokenOutput = imageOutput.length ? imageOutput : textOutput;
  const primary = perImage ? outputs : tokenOutput;
  const input = info.input_cost_per_image;
  const freeInputs = perImage && input != null ? ark?.free_input_images : undefined;
  const rows = perImage
    ? [
        ...rate(t(`${labels}.imageInput`), input),
        ...outputs,
        ...layers.map(({ label, cost }) => ({ label: `${t(`${labels}.layer`)} ${label}`, cost })),
      ]
    : [
        ...tokenRate(t(`${labels}.textInput`), info.input_cost_per_token || null),
        ...tokenRate(t(`${labels}.imageInput`), info.input_cost_per_image_token),
        ...textOutput,
        ...imageOutput,
      ];
  const missing = t(`${labels}.missing`);
  if (!rows.length) return <span className="text-xs text-muted-foreground">{missing}</span>;
  return (
    <CellTooltip
      trigger={
        <span tabIndex={0} className="inline-flex cursor-help flex-col text-xs tabular-nums">
          <span className="font-medium">{primary.length ? priceRange(primary) : missing}</span>
          <span className="text-muted-foreground">{unit}</span>
        </span>
      }
      content={
        <div className="flex flex-col gap-1 py-1 tabular-nums">
          <strong>{unit}</strong>
          {rows.map(({ label, cost }) => (
            <div key={label} className="flex justify-between gap-5">
              <span>{label}</span>
              <span>{dollars(cost)}</span>
            </div>
          ))}
          {!!freeInputs && <span>{t(`${labels}.freeInputs`, { count: freeInputs })}</span>}
          {overrides && (
            <span>
              {overrides.length ? t("modelPricingSummary.customPricing") : t("modelPricingSummary.followsCostMap")}
            </span>
          )}
        </div>
      }
    />
  );
}
