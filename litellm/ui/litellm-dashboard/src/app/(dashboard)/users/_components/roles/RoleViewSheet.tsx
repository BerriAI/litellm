import { useTranslation } from "react-i18next";

import { Badge } from "@/components/ui/badge";
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from "@/components/ui/sheet";
import type { PermissionOption, Role } from "@/app/(dashboard)/hooks/roles/types";

import type { PermissionName } from "@/utils/permissions";

import { roleAreas } from "./permissionAreas";

interface RoleViewSheetProps {
  readonly role: Role;
  readonly options: readonly PermissionOption[];
  readonly onClose: () => void;
}

export const RoleViewSheet = ({ role, options, onClose }: RoleViewSheetProps) => {
  const { t } = useTranslation();
  const described = new Map(options.map((option) => [option.name, option]));
  const position = new Map(options.map((option, index) => [option.name, index]));
  const place = (name: PermissionName) => position.get(name) ?? options.length;
  const sensitive = role.permissions.some((name) => described.get(name)?.sensitive);
  return (
    <Sheet open onOpenChange={(open) => !open && onClose()}>
      <SheetContent className="data-[side=right]:sm:max-w-lg">
        <SheetHeader className="pr-12">
          <SheetTitle className="break-words">{role.name}</SheetTitle>
          <SheetDescription className="break-words">{role.description}</SheetDescription>
        </SheetHeader>
        <div className="flex-1 space-y-4 overflow-y-auto px-4 pb-4">
          {sensitive && <p className="text-muted-foreground">{t("users.roles.sensitiveHint")}</p>}
          {roleAreas(role).map(({ area, items }) => (
            <section key={area}>
              <h4 className="mb-2 font-medium">{t(`users.roles.areas.${area}`)}</h4>
              <ul className="space-y-2">
                {[...items]
                  .sort((a, b) => place(a.name) - place(b.name))
                  .map(({ name }) => (
                    <li key={name}>
                      <div>
                        {described.get(name)?.description}
                        {described.get(name)?.sensitive && (
                          <>
                            {" "}
                            <Badge variant="outline" className="align-middle">
                              {t("users.roles.sensitive")}
                            </Badge>
                          </>
                        )}
                      </div>
                      <code className="break-all text-xs text-muted-foreground">{name}</code>
                    </li>
                  ))}
              </ul>
            </section>
          ))}
        </div>
      </SheetContent>
    </Sheet>
  );
};
