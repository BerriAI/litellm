import { useTranslation } from "react-i18next";

import { Badge } from "@/components/ui/badge";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";

import { effectivePrices, formatRate } from "./effectivePricing";

export function ModelEffectivePricing({ modelInfo }: { modelInfo: object | undefined }) {
  const { t } = useTranslation();
  const prices = effectivePrices(modelInfo);

  return (
    <div>
      <h3 className="text-base font-semibold">{t("modelEffectivePricing.title")}</h3>
      <p className="mt-1 text-sm text-muted-foreground">{t("modelEffectivePricing.description")}</p>
      {prices.length === 0 ? (
        <p className="mt-4 text-sm text-muted-foreground">{t("modelEffectivePricing.empty")}</p>
      ) : (
        <Table className="mt-4">
          <TableHeader>
            <TableRow>
              <TableHead>{t("modelEffectivePricing.columns.field")}</TableHead>
              <TableHead>{t("modelEffectivePricing.columns.price")}</TableHead>
              <TableHead>{t("modelEffectivePricing.columns.source")}</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {prices.map((price) => (
              <TableRow key={price.field}>
                <TableCell className="font-mono text-xs">{price.field}</TableCell>
                <TableCell>
                  {price.perMillionTokens
                    ? t("modelEffectivePricing.perMillionTokens", { cost: formatRate(price) })
                    : t("modelEffectivePricing.perUnit", { cost: formatRate(price) })}
                </TableCell>
                <TableCell>
                  {price.source === "custom" ? (
                    <Badge>{t("modelEffectivePricing.source.custom")}</Badge>
                  ) : (
                    <Badge variant="outline">{t("modelEffectivePricing.source.costMap")}</Badge>
                  )}
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      )}
    </div>
  );
}
