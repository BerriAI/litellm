import { useTranslation } from "react-i18next";
import type { ParseKeys } from "i18next";
import { useDisableShowNewBadge } from "@/app/(dashboard)/hooks/useDisableShowNewBadge";

export default function NewFeatureDot({ hint }: { hint: ParseKeys }) {
  const { t } = useTranslation();
  const disableShowNewBadge = useDisableShowNewBadge();

  if (disableShowNewBadge) {
    return null;
  }

  const text = t(hint);
  return (
    <span title={text} className="inline-flex items-center">
      <span aria-hidden="true" className="size-1.5 rounded-full bg-primary" />
      <span className="sr-only">{text}</span>
    </span>
  );
}
