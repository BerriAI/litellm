import type { ComponentProps } from "react";
import { useTranslation } from "react-i18next";

import { Badge } from "@/components/ui/badge";
import { Checkbox } from "@/components/ui/checkbox";
import type { PermissionOption } from "@/app/(dashboard)/hooks/roles/types";

import type { PermissionName } from "@/utils/permissions";

import { areaOf, groupByArea } from "./permissionAreas";

interface PermissionPickerProps extends Pick<ComponentProps<"div">, "ref" | "aria-invalid" | "aria-describedby"> {
  readonly id: string;
  readonly options: readonly PermissionOption[];
  readonly value: readonly PermissionName[];
  readonly onChange: (next: PermissionName[]) => void;
}

export const PermissionPicker = ({ id, options, value, onChange, ...group }: PermissionPickerProps) => {
  const { t } = useTranslation();
  const toggle = (name: PermissionName, checked: boolean) =>
    onChange(checked ? [...value, name] : value.filter((held) => held !== name));
  return (
    <div
      {...group}
      id={id}
      role="group"
      tabIndex={-1}
      aria-label={t("users.roles.editor.permissions")}
      className="max-h-[40dvh] overflow-y-auto rounded-lg border border-border text-foreground"
    >
      <p className="border-b border-border px-3 py-2 text-xs text-muted-foreground">{t("users.roles.sensitiveHint")}</p>
      {groupByArea(options, ({ name }) => areaOf(name)).map(({ area, items }) => (
        <div
          key={area}
          role="group"
          aria-labelledby={`${id}-${area}`}
          className="border-b border-border last:border-b-0"
        >
          <div className="flex items-center justify-between bg-muted px-3 py-1.5">
            <span id={`${id}-${area}`} className="text-sm font-medium">
              {t(`users.roles.areas.${area}`)}
            </span>
            <span className="text-xs text-muted-foreground">
              {t("users.roles.editor.selected", {
                selected: items.filter(({ name }) => value.includes(name)).length,
                total: items.length,
              })}
            </span>
          </div>
          {items.map(({ name, description, sensitive }) => (
            <div key={name} className="flex items-start gap-3 px-3 py-2">
              <Checkbox
                id={`${id}-${name}`}
                className="mt-0.5"
                aria-describedby={sensitive ? `${id}-${name}-about ${id}-${name}-sensitive` : `${id}-${name}-about`}
                checked={value.includes(name)}
                onCheckedChange={(checked) => toggle(name, checked)}
              />
              <div className="min-w-0">
                <div>
                  <label htmlFor={`${id}-${name}`} className="cursor-pointer text-sm">
                    {description}
                  </label>
                  {sensitive && (
                    <>
                      {" "}
                      <Badge id={`${id}-${name}-sensitive`} variant="outline" className="align-middle">
                        {t("users.roles.sensitive")}
                      </Badge>
                    </>
                  )}
                </div>
                <code id={`${id}-${name}-about`} className="break-all text-xs text-muted-foreground">
                  {name}
                </code>
              </div>
            </div>
          ))}
        </div>
      ))}
    </div>
  );
};
