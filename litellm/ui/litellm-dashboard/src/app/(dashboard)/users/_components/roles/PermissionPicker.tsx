import type { ComponentProps } from "react";
import { useTranslation } from "react-i18next";

import { Badge } from "@/components/ui/badge";
import { Checkbox } from "@/components/ui/checkbox";
import type { PermissionOption } from "@/app/(dashboard)/hooks/roles/types";

import { areaOf, groupByArea } from "./permissionAreas";

interface PermissionPickerProps extends Pick<ComponentProps<"div">, "ref" | "aria-invalid" | "aria-describedby"> {
  readonly id: string;
  readonly options: readonly PermissionOption[];
  readonly value: readonly string[];
  readonly onChange: (next: string[]) => void;
}

export const PermissionPicker = ({ id, options, value, onChange, ...group }: PermissionPickerProps) => {
  const { t } = useTranslation();
  const toggle = (name: string, checked: boolean) =>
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
      <p className="border-b border-border px-3 py-2 text-xs text-muted-foreground">{t("users.roles.trustedHint")}</p>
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
          {items.map(({ name, description, trusted }) => (
            <div key={name} className="flex items-start gap-3 px-3 py-2">
              <Checkbox
                id={`${id}-${name}`}
                className="mt-0.5"
                aria-describedby={trusted ? `${id}-${name}-about ${id}-${name}-trusted` : `${id}-${name}-about`}
                checked={value.includes(name)}
                onCheckedChange={(checked) => toggle(name, checked)}
              />
              <div className="min-w-0">
                <div>
                  <label htmlFor={`${id}-${name}`} className="cursor-pointer text-sm">
                    {description}
                  </label>
                  {trusted && (
                    <>
                      {" "}
                      <Badge id={`${id}-${name}-trusted`} variant="outline" className="align-middle">
                        {t("users.roles.trusted")}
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
