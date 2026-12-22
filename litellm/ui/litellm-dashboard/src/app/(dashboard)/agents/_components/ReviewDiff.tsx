import { useTranslation } from "react-i18next";
import { z } from "zod";
import { ChangeValue } from "./ChangeFeedback";

const pair = z.object({ old: z.unknown(), proposed: z.unknown() });
const names = z.array(z.string());
const diffFields = {
  changed_public_fields: z.record(
    z.string(),
    z.object({ old_json: z.string().nullable(), proposed_json: z.string().nullable() }),
  ),
  destinations: z.record(z.string(), pair.extend({ changed: z.boolean() })),
  header_names: z.record(z.string(), z.object({ added: names, removed: names, changed: names.optional() })),
  protected_changes: z.array(z.object({ path: z.string(), change: z.enum(["added", "removed", "modified"]) })),
};
export const reviewDiff = z.object(diffFields);

export function ReviewDiff({ diff }: { diff: z.infer<typeof reviewDiff> }) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const headers = Object.entries(diff.header_names).filter(([, names]) => Object.values(names).some((n) => n?.length));
  return (
    <section className="grid min-w-0 gap-3">
      <h3 className="font-semibold">{t("differences")}</h3>
      {Object.entries(diff.changed_public_fields).map(([path, values]) => (
        <div key={path} className="min-w-0">
          <code className="break-all">{path}</code>
          <div className="mt-1 grid gap-2 sm:grid-cols-2">
            <div className="min-w-0">
              <span className="text-muted-foreground">{t("previous")}</span>
              <ChangeValue json={values.old_json ?? t("notSet")} />
            </div>
            <div className="min-w-0">
              <span className="text-muted-foreground">{t("proposedValue")}</span>
              <ChangeValue json={values.proposed_json ?? t("notSet")} />
            </div>
          </div>
        </div>
      ))}
      {Object.entries(diff.destinations).map(([key, destination]) => (
        <div key={key}>
          <h4 className="font-medium">
            {t("destination")} · {key}
          </h4>
          <ChangeValue value={destination} />
        </div>
      ))}
      {headers.map(([key, value]) => (
        <div key={key}>
          <h4 className="font-medium">
            {t("headers")} · {key}
          </h4>
          <ChangeValue value={value} />
        </div>
      ))}
      <h4 className="font-medium">{t("protected")}</h4>
      {!diff.protected_changes.length && <p>{t("unchanged")}</p>}
      {diff.protected_changes.map(({ path, change }) => (
        <p key={path} className="break-all">
          <code>{path}</code> · {t(`protection.${change}`)}
        </p>
      ))}
    </section>
  );
}
